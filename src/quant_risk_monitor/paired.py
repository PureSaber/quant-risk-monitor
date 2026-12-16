"""Paired attribution on a common execution calendar, without refitting on the holdout."""

from __future__ import annotations

from math import sqrt

import numpy as np
import pandas as pd


def _period(frame, start, end, opening):
    window = frame.iloc[start:end]
    initial = float(frame.nav.iloc[start - 1]) if start else opening
    equity = np.r_[initial, window.nav.to_numpy(float)]
    returns = np.diff(equity) / equity[:-1]
    sigma = returns.std(ddof=1)
    net = float(equity[-1] / initial - 1)
    fees = float(window.fees.sum())
    drawdown = 1 - equity / np.maximum.accumulate(equity)
    unfilled = window.submitted.sum() - window.filled.sum()
    stats = {
        "return": net,
        "annualized": float((1 + net) ** (252 / len(window)) - 1),
        "sharpe": float(sqrt(252) * returns.mean() / sigma) if sigma > 1e-12 else None,
        "drawdown": float(drawdown.max()),
        "fees": fees,
        "fee_rate": fees / initial,
        "turnover": float((window.notional.to_numpy() / equity[:-1]).sum()),
        "unfilled_fraction": float(unfilled / window.submitted.sum())
        if window.submitted.sum()
        else None,
        "sessions": len(window),
        "ending_nav": float(equity[-1]),
    }
    if "benchmark" in frame:
        excess = returns - window.benchmark.to_numpy()
        stats["benchmark_excess"] = float(net - (np.prod(1 + window.benchmark.to_numpy()) - 1))
        stats["tracking_error"] = float(excess.std(ddof=1) * sqrt(252))
    return stats


def paired_study(paths: dict[str, pd.DataFrame], *, initial_nav, holdout_start):
    """Input rows contain daily closing NAV, absolute turnover, fees and order/fill quantities."""
    calendar = paths["baseline"].index
    split = calendar.searchsorted(holdout_start)
    if (
        not calendar.is_monotonic_increasing
        or not calendar.is_unique
        or not 2 <= split <= len(calendar) - 2
    ):
        raise ValueError("two or more ordered sessions required on each side of the split")
    results = {}
    for name, frame in paths.items():
        if (
            not frame.index.equals(calendar)
            or not np.isfinite(frame.to_numpy()).all()
            or (frame.nav <= 0).any()
        ):
            raise ValueError("paired study requires identical complete positive NAV calendars")
        results[name] = {
            key: _period(frame, a, b, initial_nav)
            for key, a, b in (
                ("train", 0, split),
                ("holdout", split, len(frame)),
                ("full", 0, len(frame)),
            )
        }
    for row in results.values():
        for key, stats in row.items():
            base = results["baseline"][key]
            stats["net_effect"] = stats["return"] - base["return"]
            stats["fee_effect"] = base["fee_rate"] - stats["fee_rate"]
            stats["before_fee_effect"] = stats["net_effect"] - stats["fee_effect"]
            stats["drawdown_saved"] = base["drawdown"] - stats["drawdown"]
    return {"holdout_start": str(calendar[split])[:10], "cases": results}
