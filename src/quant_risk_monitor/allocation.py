"""Account loss budgets and point-in-time fund constituents for layered reviews."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from itertools import pairwise
from statistics import stdev

import numpy as np
import pandas as pd
from quant_data_kit.financial.holdings import COLUMNS, look_through

from quant_risk_monitor.decision import _decimal
from quant_risk_monitor.factor_model import _timestamp


def allocate_budget(
    base,
    history,
    as_of,
    *,
    window,
    volatility_floor,
    method="inverse_volatility",
    nav_weights=None,
    shrinkage=0.2,
):
    """Tilt loss budgets by inverse standalone or marginal volatility at the close."""
    floor = _decimal(volatility_floor, "volatility_floor")
    if method not in {"inverse_volatility", "covariance"} or not 0 <= shrinkage <= 1:
        raise ValueError("unknown allocation method or invalid shrinkage")
    if type(window) is not int or window < 2 or floor <= 0:
        raise ValueError("window >= 2 and positive volatility_floor required")
    rows = []
    for row in history:
        date = _timestamp(row["as_of"], "NAV date")
        available = _timestamp(row.get("available_at", date), "NAV availability")
        if max(date, available) <= as_of:
            rows.append((date, row["nav"]))
    rows.sort(key=lambda pair: pair[0])
    if len({date for date, _ in rows}) != len(rows):
        raise ValueError("duplicate NAV dates")
    rows = rows[-(window + 1) :]
    info = {"method": "fixed_warmup", "observations": max(0, len(rows) - 1)}
    if len(rows) < window + 1:
        return base, info
    vols = {}
    returns = {}
    scores = {}
    for name, share in base.items():
        nav = [_decimal(values[name], name) for _, values in rows]
        if min(nav) <= 0:
            raise ValueError("positive NAV required")
        changes = [b / a - 1 for a, b in pairwise(nav)]
        returns[name] = list(map(float, changes))
        sigma = stdev(changes)
        vols[name] = float(sigma)
        scores[name] = share / max(sigma, floor)
    if method == "covariance":
        # Shrink the sample covariance toward its diagonal, then floor individual variances.
        frame = pd.DataFrame(returns)
        cov = frame.cov().to_numpy(copy=True)
        cov *= 1 - shrinkage
        np.fill_diagonal(cov, [max(s, float(floor)) ** 2 for s in vols.values()])
        capital = np.array([float(nav_weights[k]) for k in base])
        marginal = cov @ capital
        sigma = float(np.sqrt(max(capital @ marginal, 0)))
        marginal = marginal / sigma if sigma else np.zeros_like(capital)
        contribution = capital * marginal
        # Inverse marginal volatility tilt. Never create negative loss limits for hedges.
        scores = {
            name: share / max(floor, Decimal(str(float(m))))
            for (name, share), m in zip(base.items(), marginal, strict=True)
        }
        info.update(
            portfolio_volatility=sigma,
            shrinkage=shrinkage,
            marginal_volatility=dict(zip(base, marginal.tolist(), strict=True)),
            risk_contribution=dict(zip(base, contribution.tolist(), strict=True)),
            correlation=frame.corr().fillna(0).to_dict(),
        )
    total = sum(scores.values())
    info.update(method=method, volatility=vols, through=rows[-1][0].isoformat())
    return {name: score / total for name, score in scores.items()}, info


class FundExposure:
    """Expand each held fund once at the snapshot cutoff, retaining the source positions."""

    def __init__(self, disclosures, as_of, *, funds, max_age_days, base_currency, max_depth=8):
        self.frame = pd.DataFrame(disclosures, columns=COLUMNS)
        self.as_of = as_of
        self.funds = set(funds)
        self.base_currency = base_currency
        self.depth = max_depth
        self.age = max_age_days
        self.units = {}

    def _unit(self, fund):
        leaves = look_through(
            self.frame, {fund: Decimal(1)}, self.as_of, max_depth=self.depth, max_age_days=self.age
        )
        weights = defaultdict(Decimal)
        for leaf in leaves.itertuples():
            if not leaf.known:
                raise ValueError(f"{fund}: incomplete look-through ({leaf.reason}, {leaf.path})")
            if leaf.currency != self.base_currency:
                raise ValueError(f"{fund}: currency mismatch for {leaf.instrument_id}")
            weights[leaf.instrument_id] += leaf.weight
        return dict(weights)

    def expand(self, weights):
        out = defaultdict(Decimal)
        for symbol, weight in weights.items():
            if not weight:
                continue
            if symbol not in self.funds:
                out[symbol] += weight
                continue
            if symbol not in self.units:
                self.units[symbol] = self._unit(symbol)
            for leaf, fraction in self.units[symbol].items():
                if not leaf.startswith("CASH:"):
                    out[leaf] += weight * fraction
        return dict(out)
