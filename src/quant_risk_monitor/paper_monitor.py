"""Read synchronized quant-paper-sim projections without changing the simulator's ledger."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from decimal import Decimal
from pathlib import Path

from quant_risk_monitor.decision import _decimal
from quant_risk_monitor.factor_model import _timestamp
from quant_risk_monitor.layered import check_layered_portfolio
from quant_risk_monitor.models import Alert, CheckResult, Severity


def _read_projection(root):
    manifest = json.loads((root / "projection_manifest.json").read_bytes())

    def rows(name):
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["files"][name]:
            raise ValueError(f"inconsistent paper projection: {name}")
        return csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))

    nav = {}
    for row in rows("nav.csv"):
        at = _timestamp(row["date"], "paper date")
        value = _decimal(row["nav"], "nav")
        if value <= 0 or (nav and at <= next(reversed(nav))):
            raise ValueError("paper NAV must be positive and time ordered")
        nav[at] = value
    if not nav:
        raise ValueError("no completed paper step")
    holdings = {}
    for row in rows("holdings.csv"):
        symbol = row["symbol"]
        if symbol in holdings:
            raise ValueError(f"duplicate holding: {symbol}")
        holdings[symbol] = _decimal(row["market_value"], symbol) / nav[at]
    if (root / ".paper_commit_pending.json").exists():
        raise ValueError("paper step is still committing")
    return nav, holdings, manifest["authoritative_sha256"]


def _drawdown(history, halt, resume):
    halt, resume = _decimal(halt, "halt"), _decimal(resume, "resume")
    if not 0 <= resume < halt <= 1:
        raise ValueError("require 0 <= resume < halt <= 1")
    peak = Decimal(0)
    paused = False
    events = []
    for row in history:
        total = sum(row["nav"].values())
        peak = max(peak, total)
        drawdown = (peak - total) / peak
        hold = drawdown > resume if paused else drawdown >= halt
        if hold != paused:
            events.append(
                {
                    "as_of": row["as_of"],
                    "state": "paused" if hold else "recovered",
                    "drawdown": float(drawdown),
                }
            )
        paused = hold
    return {
        "nav": float(total),
        "peak": float(peak),
        "drawdown": float(drawdown),
        "paused": paused,
        "transitions": events,
    }


def monitor_paper_account(*, policy: dict, snapshot: dict, root: Path) -> CheckResult:
    """Recheck actual holdings after a paper step. Replay drawdown state from persisted NAVs."""
    rules = policy.copy()
    settings = rules.pop("paper")
    paths = {name: (root / folder).resolve() for name, folder in settings["accounts"].items()}
    if (
        not paths
        or len(set(paths.values())) != len(paths)
        or paths.keys() != snapshot["strategies"].keys()
    ):
        raise ValueError("one distinct paper account is required for each strategy")
    histories, strategies, sources = {}, {}, {}
    for name, path in paths.items():
        nav, weights, sources[name] = _read_projection(path)
        histories[name] = nav
        strategies[name] = dict(
            snapshot["strategies"][name],
            current_weights=weights,
            target_weights=weights,
            estimated_cost_rate=0,
        )
    dates = list(next(iter(histories.values())))
    if any(list(series) != dates for series in histories.values()):
        raise ValueError("paper account calendars are not synchronized")
    history = [
        {"as_of": date.isoformat(), "nav": {name: v[date] for name, v in histories.items()}}
        for date in dates
    ]
    latest = history[-1]
    total = sum(latest["nav"].values())
    fractions = {name: nav / total for name, nav in latest["nav"].items()}
    # Close the last Decimal rounding unit so allocations conserve NAV exactly.
    fractions[max(fractions, key=fractions.get)] += 1 - sum(fractions.values())
    rules["nav_weights"] = fractions
    actual = dict(
        snapshot,
        as_of=latest["as_of"],
        strategies=strategies,
        trading=snapshot.get("trading", {}),
        account_nav=float(total),
        nav_history=history,
    )
    result = check_layered_portfolio(policy=rules, snapshot=actual)
    status = _drawdown(history, settings["halt_drawdown"], settings["resume_drawdown"])
    if status["paused"]:
        result.alerts.append(
            Alert(
                "paper.drawdown",
                Severity.CRITICAL,
                "Account drawdown pause is active",
                {
                    "layer": "L4",
                    "drawdown": status["drawdown"],
                    "halt": settings["halt_drawdown"],
                    "resume": settings["resume_drawdown"],
                },
            )
        )
    result.metrics["paper"] = {
        **status,
        "steps": len(history),
        "source_logs": sources,
        "action": "pause" if result.has_critical else "continue",
        "sleeves": {
            name: {
                "nav": float(latest["nav"][name]),
                "capital_share": float(fractions[name]),
                "budget_share": metrics["budget_share"],
                "budget_change": metrics["budget_share"] - float(rules["budget_shares"][name]),
                "budget_amount": metrics["stress_budget"] * float(total),
                "worst_loss": max(0, -min(metrics["account_scenario_contribution"].values()))
                * float(total),
            }
            for name, metrics in result.metrics["strategies"].items()
        },
    }
    return result
