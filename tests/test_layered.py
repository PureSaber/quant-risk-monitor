import hashlib
import json
from pathlib import Path

import pytest
from quant_data_kit.exceptions import ValidationError

from quant_risk_monitor import check_layered_portfolio
from quant_risk_monitor.cli import main

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "configs/layered_account.json"
SNAPSHOT = ROOT / "examples/layered_snapshot.json"


@pytest.fixture
def case():
    return {
        "policy": json.loads(POLICY.read_text(encoding="utf-8")),
        "snapshot": json.loads(SNAPSHOT.read_text(encoding="utf-8")),
    }


def test_shared_name_breaches_only_account_limit(case):
    result = check_layered_portfolio(**case)
    assert [a.rule_id for a in result.alerts] == ["portfolio.max_single_weight"]
    assert result.alerts[0].details == {"symbol": "A", "actual": 0.07, "limit": 0.05, "layer": "L4"}
    account = result.metrics["account"]
    strategies = result.metrics["strategies"]
    assert account["projected_weights"] == {"A": 0.07, "B": 0.04, "C": 0.04}
    assert account["scenario_returns"]["selloff"] == pytest.approx(-0.03)
    assert account["factor_exposures"]["size"] == pytest.approx(-0.11)
    assert strategies["index"]["account_weights"]["A"] == 0.04
    assert strategies["small"]["account_weights"]["A"] == 0.03
    for scenario, pnl in account["scenario_returns"].items():
        assert sum(
            s["account_scenario_contribution"][scenario] for s in strategies.values()
        ) == pytest.approx(pnl)
    case["snapshot"]["strategies"]["index"]["limits"]["max_single_weight"] = 0.99
    assert check_layered_portfolio(**case).alerts == result.alerts


def test_local_active_vs_absolute_and_industry_limits(case):
    index = case["snapshot"]["strategies"]["index"]
    index["benchmark_weights"] = {"B": 0.15}
    index["limits"]["max_single_weight"] = 0.07
    case["policy"]["limits"] = {"max_industry_weight": 0.06}
    result = check_layered_portfolio(**case)
    assert [(a.rule_id, a.details["layer"]) for a in result.alerts] == [
        ("portfolio.max_single_weight", "L3"),
        ("portfolio.max_single_weight", "L3"),
        ("strategy.factor_bound", "L3"),
        ("portfolio.max_industry_weight", "L4"),
    ]
    assert result.alerts[2].details["actual"] == -0.15
    assert result.alerts[2].details["strategy"] == "index"
    assert result.metrics["strategies"]["small"]["factor_exposures"]["size"] == pytest.approx(-0.22)


@pytest.mark.parametrize("mode", ["halted", "buy"])
def test_unavailable_exit_retains_current_exposure(case, mode):
    snap = case["snapshot"]
    del snap["strategies"]["small"]["target_weights"]["C"]
    snap["trading"]["C"] = mode
    result = check_layered_portfolio(**case)
    blocked = next(a for a in result.alerts if a.rule_id == "market.blocked")
    assert blocked.details["side"] == "sell"
    assert blocked.details["layer"] == "L2"
    assert result.metrics["account"]["projected_weights"]["C"] == 0.04
    assert result.metrics["account"]["scenario_returns"]["selloff"] == pytest.approx(-0.03)


def test_sell_only_blocks_increase_but_allows_exit_and_nets_rebalance(case):
    snap = case["snapshot"]
    snap["trading"]["A"] = "sell"
    del snap["strategies"]["small"]["target_weights"]["A"]
    result = check_layered_portfolio(**case)
    assert result.alerts[0].details["side"] == "buy"
    assert result.metrics["account"]["projected_weights"]["A"] == 0.02
    assert result.metrics["account"]["turnover"] == 0.01
    snap["trading"]["A"] = "both"
    snap["strategies"]["index"]["target_weights"]["A"] = 0.06
    assert check_layered_portfolio(**case).metrics["account"]["turnover"] == 0


def test_shared_scenario_gain_cannot_cover_another_strategys_budget(case):
    case["policy"].update(limits={}, scenarios={"rotation": {"A": 0, "B": -0.5, "C": 0.5}})
    result = check_layered_portfolio(**case)
    assert result.metrics["account"]["scenario_returns"]["rotation"] == 0
    assert [a.rule_id for a in result.alerts] == ["account.strategy_budget"]
    assert result.alerts[0].details == {
        "layer": "L4",
        "strategy": "index",
        "scenario": "rotation",
        "actual": 0.02,
        "limit": 0.016,
    }


def test_exact_budget_boundary_and_global_stress(case):
    case["policy"].update(limits={}, max_stress_loss=0.03)
    assert not check_layered_portfolio(**case).has_critical
    case["policy"]["max_stress_loss"] = 0.02
    result = check_layered_portfolio(**case)
    assert [a.rule_id for a in result.alerts] == [
        "account.strategy_budget",
        "account.strategy_budget",
        "account.stress_loss",
    ]


def test_weighted_cost_and_missing_cost(case):
    case["policy"].update(
        nav_weights={"small": 0.4, "index": 0.6}, limits={"max_estimated_cost_rate": 0.002}
    )
    case["snapshot"]["strategies"]["index"]["estimated_cost_rate"] = 0.001
    assert (
        check_layered_portfolio(**case).alerts[0].rule_id == "portfolio.missing_estimated_cost_rate"
    )
    case["snapshot"]["strategies"]["small"]["estimated_cost_rate"] = 0.003
    result = check_layered_portfolio(**case)
    assert not result.has_critical
    assert result.metrics["account"]["estimated_cost_rate"] == 0.0018


def test_uninvested_cash_without_factor_model(case):
    snap = case["snapshot"]
    del snap["exposures"]
    for strategy in snap["strategies"].values():
        strategy.update(target_weights={}, current_weights={}, factor_bounds={})
        strategy.pop("benchmark_weights", None)
    result = check_layered_portfolio(**case)
    assert not result.has_critical
    assert result.metrics["account"]["cash_weight"] == 1
    assert result.metrics["account"]["scenario_returns"] == {"selloff": 0, "rotation": 0}


@pytest.mark.parametrize("key", ["effective_at", "available_at"])
def test_future_snapshot(case, key):
    case["snapshot"][key] = "2026-01-06T07:00:01Z"
    with pytest.raises(ValueError, match=key):
        check_layered_portfolio(**case)


@pytest.mark.parametrize(
    "key,value",
    [
        ("nav_weights", {"index": 1}),
        ("nav_weights", {"small": 0.6, "index": 0.5}),
        ("budget_shares", {"index": 0.5, "other": 0.5}),
        ("max_stress_loss", 1.1),
        ("scenarios", {}),
        ("scenarios", {"down": None}),
        ("scenarios", {"down": {"A": -0.2}}),
        ("limits", {"max_single_weigth": 0.05}),
    ],
)
def test_invalid_account_inputs(case, key, value):
    case["policy"][key] = value
    with pytest.raises((ValueError, ValidationError)):
        check_layered_portfolio(**case)


@pytest.mark.parametrize(
    "key,value", [("trading", {"B": "both"}), ("exposures", {"A": {"size": 1}})]
)
def test_missing_market_coverage(case, key, value):
    case["snapshot"][key] = value
    with pytest.raises(ValueError):
        check_layered_portfolio(**case)


@pytest.mark.parametrize("bounds", [{"unknown": [0, 1]}, {"size": [1, -1]}])
def test_invalid_strategy_factor(case, bounds):
    case["snapshot"]["strategies"]["index"]["factor_bounds"] = bounds
    with pytest.raises(ValueError):
        check_layered_portfolio(**case)


def test_cli_three_outcomes_and_duplicate_strategy_key(tmp_path, case):
    output = tmp_path / "report.json"
    source = tmp_path / "snapshot.json"
    args = ["check-layered", "--policy", str(POLICY), "--input", str(source), "--out", str(output)]
    source.write_bytes(SNAPSHOT.read_bytes())
    with pytest.raises(SystemExit) as blocked:
        main(args)
    assert blocked.value.code == 1
    report = json.loads(output.read_text())
    assert report["alerts"][0]["details"]["layer"] == "L4"
    assert (
        report["metrics"]["input_sha256"]["policy"]
        == hashlib.sha256(POLICY.read_bytes()).hexdigest()
    )
    case["snapshot"]["strategies"]["index"]["target_weights"]["A"] = 0.04
    source.write_text(json.dumps(case["snapshot"]))
    main(args)
    assert not json.loads(output.read_text())["has_critical"]
    source.write_text('{"strategies":{"index":{}, "index":{}}}')
    with pytest.raises(SystemExit) as invalid:
        main(args)
    assert invalid.value.code == 2
    report = json.loads(output.read_text())
    assert "duplicate JSON key" in report["alerts"][0]["message"]
    assert report["metrics"]["evaluation_status"] == "unavailable"
