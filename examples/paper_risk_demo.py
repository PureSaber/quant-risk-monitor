"""Build synthetic read-only monitor inputs. Never point the simulator at these fixtures."""

import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path


def projection(directory, symbol, value, navs):
    directory.mkdir(exist_ok=True)
    nav = "date,nav,cash\n" + "".join(
        f"2025-02-{day:02d}T07:00:00Z,{nav},{Decimal(str(nav)) - value}\n"
        for day, nav in enumerate(navs, 1)
    )
    holdings = "symbol,shares,price,market_value,weight\n" + (
        f"{symbol},1,{value},{value},{value / Decimal(str(navs[-1]))}\n"
    )
    hashes = {}
    for name, data in (("nav.csv", nav), ("holdings.csv", holdings)):
        raw = data.encode()
        (directory / name).write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    manifest = {
        "schema": "quant-paper-projections/1.0.0",
        "authoritative_sha256": "synthetic-" + symbol,
        "files": hashes,
    }
    (directory / "projection_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def build(root):
    root.mkdir(parents=True)
    projection(root / "index", "ETF", Decimal(16), [100, 101, 99.99])
    projection(root / "small", "A", Decimal(6), [100, 104, 99.84])
    study = json.loads(Path(__file__).with_name("portfolio_overlap_study.json").read_bytes())
    policy = {
        "paper": {
            "accounts": {"index": "index", "small": "small"},
            "halt_drawdown": 0.10,
            "resume_drawdown": 0.04,
        },
        "limits": {"max_single_weight": 0.05},
        "budget_shares": {"index": 0.5, "small": 0.5},
        "dynamic_budget": {"window": 2, "volatility_floor": 0.001},
        "lookthrough": {"funds": ["ETF"], "base_currency": "CNY", "max_age_days": 60},
        "scenarios": {"selloff": {"A": -0.2, "B": -0.1}},
        "max_stress_loss": 0.12,
    }
    snapshot = {
        "effective_at": "2025-01-31T07:00:00Z",
        "available_at": "2025-01-31T08:00:00Z",
        "strategies": {name: {"limits": {}, "factor_bounds": {}} for name in ["index", "small"]},
        "classifications": {"A": "bank", "B": "tech"},
        "exposures": {"A": {"size": -1}, "B": {"size": 1}},
        "disclosures": study["disclosures"],
    }
    for name, obj in (("policy", policy), ("snapshot", snapshot)):
        (root / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return policy, snapshot


if __name__ == "__main__":
    build(Path(sys.argv[1]))
