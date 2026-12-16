"""Account loss budgets and point-in-time fund constituents for layered reviews."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from itertools import pairwise
from statistics import stdev

import pandas as pd
from quant_data_kit.financial.holdings import COLUMNS, look_through

from quant_risk_monitor.decision import _decimal
from quant_risk_monitor.factor_model import _timestamp


def allocate_budget(base, history, as_of, *, window, volatility_floor):
    """Tilt base shares by inverse trailing volatility on a common valuation calendar."""
    floor = _decimal(volatility_floor, "volatility_floor")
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
    scores = {}
    for name, share in base.items():
        nav = [_decimal(values[name], name) for _, values in rows]
        if min(nav) <= 0:
            raise ValueError("positive NAV required")
        sigma = stdev(b / a - 1 for a, b in pairwise(nav))
        vols[name] = float(sigma)
        scores[name] = share / max(sigma, floor)
    total = sum(scores.values())
    info.update(method="inverse_volatility", volatility=vols, through=rows[-1][0].isoformat())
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
