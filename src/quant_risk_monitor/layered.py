"""Joint, long-only target review at a single valuation time. No orders are sent."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from decimal import Decimal
from math import isclose

import pandas as pd

from quant_risk_monitor.analytics import factor_exposures, stress_test
from quant_risk_monitor.decision import (
    DecisionPortfolioLimits,
    _decimal,
    _weights,
    check_decision_portfolio,
)
from quant_risk_monitor.factor_model import _timestamp
from quant_risk_monitor.models import Alert, CheckResult, Severity


@dataclass(frozen=True)
class _Account:
    nav_weights: dict
    limits: dict
    scenarios: dict
    max_stress_loss: float
    budget_shares: dict


@dataclass(frozen=True)
class _Strategy:
    current_weights: dict
    target_weights: dict
    limits: dict
    factor_bounds: dict
    benchmark_weights: dict | None = None
    estimated_cost_rate: float | None = None


def _shares(values, strategies, name):
    shares = _weights(values, name)
    if set(shares) != set(strategies) or sum(shares.values()) != 1:
        raise ValueError(f"{name} must cover every strategy and sum to one")
    return shares


def _matrix(rows, name):
    if not isinstance(rows, dict) or not all(isinstance(row, dict) for row in rows.values()):
        raise ValueError(f"{name} must contain named rows of values")
    return pd.DataFrame.from_dict(rows, orient="index")


def _project(current, target, trading, strategy, alerts):
    """Keep the current weight on the blocked side, including attempted full exits."""
    projected = {}
    for symbol in sorted(current.keys() | target.keys()):
        before, after = current.get(symbol, 0), target.get(symbol, 0)
        if before != after:
            side = "buy" if after > before else "sell"
            mode = trading.get(symbol)
            if mode not in ("both", "buy", "sell", "halted"):
                raise ValueError(f"missing or invalid trading rule for {symbol}")
            if mode not in ("both", side):
                alerts.append(
                    Alert(
                        "market.blocked",
                        Severity.CRITICAL,
                        f"{strategy}: cannot {side} {symbol}",
                        {
                            "layer": "L2",
                            "strategy": strategy,
                            "symbol": symbol,
                            "side": side,
                            "mode": mode,
                            "current": float(before),
                            "target": float(after),
                        },
                    )
                )
                after = before
        if after:
            projected[symbol] = after
    return projected


def _measure(weights, scenarios, exposures):
    vector = pd.Series(weights, dtype=float)
    returns = stress_test(vector, scenarios)["portfolio_return"].to_dict()
    factors = factor_exposures(vector, exposures).to_dict() if len(exposures.columns) else {}
    return returns, factors


def _review(weights, current, limits, classifications, cost, alerts, strategy=None):
    rules = DecisionPortfolioLimits.from_mapping(limits)
    if rules.max_gross_weight is None:
        rules = replace(rules, max_gross_weight=1)
    result = check_decision_portfolio(
        target_weights=weights,
        current_weights=current,
        classifications=classifications,
        estimated_cost_rate=cost,
        limits=rules,
    )
    scope = {"layer": "L3", "strategy": strategy} if strategy else {"layer": "L4"}
    for alert in result.alerts:
        alert.details.update(scope)
        alerts.append(alert)
    return result.metrics


def _check_factors(name, bounds, factors, alerts):
    for factor, interval in bounds.items():
        if factor not in factors or not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise ValueError(f"invalid factor or interval: {factor}")
        low, high = (float(_decimal(x, factor)) for x in interval)
        if low > high:
            raise ValueError(f"reversed bounds for {factor}")
        value = factors[factor]
        if value < low - 1e-12 or value > high + 1e-12:
            alerts.append(
                Alert(
                    "strategy.factor_bound",
                    Severity.CRITICAL,
                    f"{name}: {factor} outside strategy bounds",
                    {
                        "layer": "L3",
                        "strategy": name,
                        "factor": factor,
                        "actual": value,
                        "lower": low,
                        "upper": high,
                    },
                )
            )


def _check_budget(returns, limit, alerts, strategy=None):
    for scenario, pnl in returns.items():
        loss = max(-pnl, 0.0)
        if loss > limit and not isclose(loss, limit, rel_tol=0, abs_tol=1e-12):
            alerts.append(
                Alert(
                    "account.strategy_budget" if strategy else "account.stress_loss",
                    Severity.CRITICAL,
                    f"{strategy or 'account'}: loss exceeds budget in {scenario}",
                    {
                        "layer": "L4",
                        "strategy": strategy,
                        "scenario": scenario,
                        "actual": loss,
                        "limit": limit,
                    },
                )
            )


def check_layered_portfolio(*, policy: dict, snapshot: dict) -> CheckResult:
    """Review all strategies together. Local weights use strategy NAV, budgets use account NAV."""
    account = _Account(**policy)
    as_of = _timestamp(snapshot["as_of"], "as_of")
    for key in ("effective_at", "available_at"):
        if _timestamp(snapshot[key], key) > as_of:
            raise ValueError(f"{key} is after the decision time")
    strategies = snapshot["strategies"]
    if not isinstance(strategies, dict) or not isinstance(snapshot["trading"], dict):
        raise TypeError("strategies and trading must be mappings")
    nav = _shares(account.nav_weights, strategies, "nav_weights")
    shares = _shares(account.budget_shares, strategies, "budget_shares")
    cap = _decimal(account.max_stress_loss, "max_stress_loss")
    if not 0 <= cap <= 1 or min(nav.values()) <= 0:
        raise ValueError("require positive NAV allocations and a stress limit in [0, 1]")
    scenarios = _matrix(account.scenarios, "scenarios")
    if scenarios.empty or set(scenarios.index) != set(account.scenarios):
        raise ValueError("all stress scenarios must provide asset shocks")
    exposures = _matrix(snapshot.get("exposures", {}), "exposures")
    classifications = snapshot.get("classifications", {})
    result = CheckResult()
    alerts = result.alerts
    current_total = defaultdict(Decimal)
    projected_total = defaultdict(Decimal)
    costs = []
    reports = {}
    for name in sorted(strategies):
        strategy = _Strategy(**strategies[name])
        if not isinstance(strategy.factor_bounds, dict):
            raise TypeError("factor_bounds must map factors to intervals")
        current = _weights(strategy.current_weights, "current_weights")
        target = _weights(strategy.target_weights, "target_weights")
        projected = _project(current, target, snapshot["trading"], name, alerts)
        metrics = _review(
            projected,
            current,
            strategy.limits,
            classifications,
            strategy.estimated_cost_rate,
            alerts,
            name,
        )
        returns, factors = _measure(projected, scenarios, exposures)
        relative = strategy.benchmark_weights is not None
        if relative:
            benchmark = _weights(strategy.benchmark_weights, "benchmark_weights")
            base = factor_exposures(pd.Series(benchmark, dtype=float), exposures)
            factors = {k: v - float(base[k]) for k, v in factors.items()}
        _check_factors(name, strategy.factor_bounds, factors, alerts)

        # Scale once. Per-strategy losses cannot borrow another strategy's gains.
        for symbol, weight in current.items():
            current_total[symbol] += nav[name] * weight
        contribution = {k: nav[name] * v for k, v in projected.items()}
        for symbol, weight in contribution.items():
            projected_total[symbol] += weight
        if strategy.estimated_cost_rate is not None:
            costs.append(nav[name] * _decimal(strategy.estimated_cost_rate, "estimated_cost_rate"))
        pnl = {s: float(nav[name]) * r for s, r in returns.items()}
        budget = float(cap * shares[name])
        _check_budget(pnl, budget, alerts, name)
        reports[name] = {
            **metrics,
            "nav_weight": float(nav[name]),
            "projected_weights": {k: float(v) for k, v in projected.items()},
            "account_weights": {k: float(v) for k, v in contribution.items()},
            "factor_basis": "active" if relative else "absolute",
            "factor_exposures": factors,
            "stress_budget": budget,
            "account_scenario_contribution": pnl,
        }

    cost = sum(costs) if len(costs) == len(strategies) else None
    combined = _review(
        projected_total, current_total, account.limits, classifications, cost, alerts
    )
    returns, factors = _measure(projected_total, scenarios, exposures)
    _check_budget(returns, float(cap), alerts)
    result.metrics = {
        "as_of": as_of.isoformat(),
        "strategies": reports,
        "account": {
            **combined,
            "projected_weights": {k: float(v) for k, v in projected_total.items()},
            "factor_exposures": factors,
            "scenario_returns": returns,
            "stress_limit": float(cap),
        },
    }
    return result
