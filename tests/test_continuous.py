import json
from decimal import Decimal
from pathlib import Path
from runpy import run_path

import pytest

from quant_risk_monitor import check_layered_portfolio, monitor_paper_account
from quant_risk_monitor.cli import main

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples/paper_risk_demo.py"))


@pytest.fixture
def paper(tmp_path):
    root = tmp_path / "monitor"
    policy, snapshot = DEMO["build"](root)
    return {"policy": policy, "snapshot": snapshot, "root": root}


@pytest.fixture
def case(paper):
    policy, snap = paper["policy"], paper["snapshot"]
    del policy["paper"]
    policy["nav_weights"] = {"index": 0.5, "small": 0.5}
    snap.update(
        as_of="2025-02-03T07:00:00Z",
        trading={"ETF": "both", "A": "both"},
        nav_history=[
            {"as_of": f"2025-02-0{i}T07:00:00Z", "nav": {"index": a, "small": b}}
            for i, (a, b) in enumerate([(100, 100), (101, 104), (99.99, 99.84)], 1)
        ],
    )
    snap["strategies"]["index"].update(
        current_weights={"ETF": 0.1},
        target_weights={"ETF": 0.16},
        benchmark_weights={"ETF": 0.1},
        limits={"max_turnover": 0.06, "max_positions": 1},
    )
    snap["strategies"]["small"].update(current_weights={}, target_weights={"A": 0.06})
    return {"policy": policy, "snapshot": snap}


def test_lookthrough_and_dynamic_allocation(case):
    check = check_layered_portfolio(**case)
    assert [a.rule_id for a in check.alerts] == ["portfolio.max_single_weight"]
    assert check.alerts[0].details["actual"] == 0.07
    account = check.metrics["account"]
    assert account["underlying_weights"] == {"A": 0.07, "B": 0.032}
    assert account["industry_weights"] == {"bank": 0.07, "tech": 0.032}
    assert account["projected_weights"] == {"ETF": 0.08, "A": 0.03}
    assert account["cash_weight"] == 0.89
    assert account["scenario_returns"]["selloff"] == pytest.approx(-0.0172)
    assert check.metrics["fund_constituents"]["ETF"]["CASH:CNY"] == 0.1
    index = check.metrics["strategies"]["index"]
    assert index["factor_exposures"]["size"] == pytest.approx(-0.006)
    assert index["budget_share"] == 0.8
    assert index["turnover"] == 0.06
    assert index["positions"] == 1
    assert sum(s["stress_budget"] for s in check.metrics["strategies"].values()) == pytest.approx(
        0.12
    )


def test_no_future_nav_or_late_data_and_warmup(case):
    history = case["snapshot"]["nav_history"]
    history[-1]["available_at"] = "2025-02-04T07:00:00Z"
    history.append({"as_of": "2025-02-05T07:00:00Z", "nav": {"index": 1, "small": 1000}})
    check = check_layered_portfolio(**case)
    assert check.metrics["allocation"] == {"method": "fixed_warmup", "observations": 1}
    assert check.metrics["strategies"]["small"]["budget_share"] == 0.5
    case["snapshot"]["as_of"] = "2025-02-04T07:00:00Z"
    assert check_layered_portfolio(**case).metrics["strategies"]["small"]["budget_share"] == 0.2


def test_rolling_budget_changes_with_market_and_floor(case):
    snap = case["snapshot"]
    snap["as_of"] = "2025-02-04T07:00:00Z"
    snap["nav_history"].append({"as_of": snap["as_of"], "nav": {"index": 120, "small": 95.8464}})
    check = check_layered_portfolio(**case)
    assert check.metrics["strategies"]["small"]["budget_share"] > 0.9
    assert "account.strategy_budget" in [a.rule_id for a in check.alerts]
    case["policy"]["dynamic_budget"]["volatility_floor"] = 0.5
    assert check_layered_portfolio(**case).metrics["strategies"]["small"]["budget_share"] == 0.5


@pytest.mark.parametrize("issue", ["duplicate", "zero_nav", "floor"])
def test_bad_nav_inputs(case, issue):
    history = case["snapshot"]["nav_history"]
    if issue == "duplicate":
        history.append(history[0])
    elif issue == "zero_nav":
        history[1]["nav"]["small"] = 0
    else:
        case["policy"]["dynamic_budget"]["volatility_floor"] = 0
    with pytest.raises(ValueError):
        check_layered_portfolio(**case)


@pytest.mark.parametrize(
    "issue", ["stale", "missing_disclosure", "undisclosed", "cycle", "currency"]
)
def test_no_silent_partial_etf(case, issue):
    rows = case["snapshot"]["disclosures"]
    if issue == "stale":
        case["policy"]["lookthrough"]["max_age_days"] = 5
    elif issue == "missing_disclosure":
        for row in rows:
            row["available_at"] = "2025-02-04T07:00:00Z"
    elif issue == "undisclosed":
        rows.pop()
    elif issue == "cycle":
        rows[0].update(asset_type="fund", instrument_id="ETF")
    else:
        rows[0]["currency"] = "USD"
    with pytest.raises(ValueError, match=issue):
        check_layered_portfolio(**case)


def test_nested_and_blocked_fund_exit(case):
    snap = case["snapshot"]
    rows = snap["disclosures"]
    rows.append(
        dict(
            rows[0],
            fund_id="TOP",
            disclosure_id="TOP-1",
            asset_type="fund",
            instrument_id="ETF",
            weight=1,
        )
    )
    case["policy"]["lookthrough"]["funds"] = ["TOP", "ETF"]
    snap["strategies"]["index"].update(current_weights={"TOP": 0.1}, target_weights={})
    snap["trading"]["TOP"] = "halted"
    check = check_layered_portfolio(**case)
    assert check.alerts[0].rule_id == "market.blocked"
    assert check.metrics["account"]["underlying_weights"] == {"A": 0.055, "B": 0.02}
    assert check.metrics["strategies"]["index"]["turnover"] == 0


def test_paper_revalues_actual_holdings_and_replays_without_writes(paper):
    root = paper["root"]
    files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    paper["snapshot"]["strategies"]["index"]["target_weights"] = {"ETF": 0}
    check = monitor_paper_account(**paper)
    assert check.metrics["paper"]["action"] == "pause"
    assert check.metrics["paper"]["nav"] == 199.83
    assert check.metrics["account"]["underlying_weights"]["A"] == pytest.approx(14 / 199.83)
    assert check.metrics["strategies"]["index"]["nav_weight"] == pytest.approx(99.99 / 199.83)
    assert check.metrics["strategies"]["index"]["budget_share"] == 0.8
    assert monitor_paper_account(**paper) == check
    assert all(p.read_bytes() == content for p, content in files.items())


def test_account_covariance_and_capacity(paper):
    policy = paper["policy"]
    policy["dynamic_budget"]["method"] = "covariance"
    policy["liquidity"] = {"participation": 0.1, "max_days": 2, "spread_bps": 10}
    paper["snapshot"].update(adv={"ETF": 40, "A": 60}, trading={"ETF": "both", "A": "both"})
    check = monitor_paper_account(**paper)
    info = check.metrics["allocation"]
    assert sum(info["risk_contribution"].values()) == pytest.approx(info["portfolio_volatility"])
    assert info["correlation"]["small"]["index"] == pytest.approx(1)
    sleeves = check.metrics["paper"]["sleeves"]
    assert sum(s["budget_amount"] for s in sleeves.values()) == pytest.approx(0.12 * 199.83)
    assert sleeves["index"]["budget_change"] > 0
    capacity = check.metrics["account"]["exit_capacity"]
    assert capacity["ETF"]["days"] == pytest.approx(4)
    assert capacity["A"]["days"] == pytest.approx(1)
    assert capacity["ETF"]["estimated_cost"] == pytest.approx(0.016)
    assert "account.exit_capacity" in [a.rule_id for a in check.alerts]
    paper["snapshot"]["trading"]["A"] = "buy"
    assert monitor_paper_account(**paper).metrics["account"]["exit_capacity"]["A"]["days"] is None


def test_paper_drawdown_persists_until_recovery(paper):
    root = paper["root"]
    paper["policy"]["limits"] = {}
    for history, paused in [([100, 90], True), ([100, 90, 95], True), ([100, 90, 95, 96], False)]:
        for name in ("index", "small"):
            DEMO["projection"](root / name, "A", Decimal(1), history)
        result = monitor_paper_account(**paper)
        monitor = result.metrics["paper"]
        assert result.has_critical is paused
        assert monitor["paused"] is paused
        assert monitor["action"] == ("pause" if paused else "continue")
    assert [x["state"] for x in monitor["transitions"]] == ["paused", "recovered"]


@pytest.mark.parametrize("issue", ["mismatch", "pending", "hash", "duplicate", "thresholds"])
def test_paper_inconsistent_steps(paper, issue):
    root = paper["root"]
    if issue == "mismatch":
        DEMO["projection"](root / "index", "A", Decimal(2), [100, 99])
    elif issue == "pending":
        (root / "index" / ".paper_commit_pending.json").touch()
    elif issue == "hash":
        (root / "index" / "holdings.csv").write_bytes(b"")
    elif issue == "duplicate":
        paper["policy"]["paper"]["accounts"]["small"] = "index"
    else:
        paper["policy"]["paper"]["resume_drawdown"] = 0.11
    with pytest.raises(ValueError):
        monitor_paper_account(**paper)


def test_follow_reports_incomplete_step_then_recovers(paper, monkeypatch):
    root = paper["root"]
    output = root / "latest.json"
    args = [
        "monitor-paper",
        "--policy",
        str(root / "policy.json"),
        "--input",
        str(root / "snapshot.json"),
        "--out",
        str(output),
    ]
    marker = root / "index" / ".paper_commit_pending.json"
    marker.touch()
    with pytest.raises(SystemExit) as invalid:
        main(args)
    assert invalid.value.code == 2
    states = []

    def tick(seconds):
        assert seconds == 1
        states.append(json.loads(output.read_bytes()))
        if len(states) == 1:
            marker.unlink()
        elif len(states) == 2:
            DEMO["projection"](root / "index", "ETF", Decimal(2), [100, 101, 99.99])
        else:
            raise KeyboardInterrupt

    monkeypatch.setattr("quant_risk_monitor.cli.time.sleep", tick)
    with pytest.raises(KeyboardInterrupt):
        main([*args, "--follow", "1"])
    assert states[0]["metrics"]["evaluation_status"] == "unavailable"
    assert states[0]["metrics"]["paper"]["action"] == "pause"
    assert [s["metrics"]["paper"]["action"] for s in states[1:]] == ["pause", "continue"]
    assert not (root / "latest.json.tmp").exists()
