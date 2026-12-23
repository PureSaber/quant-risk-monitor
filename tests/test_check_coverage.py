import json

import pytest
import yaml

from quant_risk_monitor.cli import main, run_check


@pytest.mark.parametrize(
    "text",
    [
        "rules: [",
        "rules: {max_drawdown: 0.1}",
        "rules: {}",
        "[]",
        "nav: {path: nav.csv}\nrules: {max_drawdon: 0.1}",
        "advanced: {scenarios: {path: shocks.csv}, positions: {path: empty.csv}}",
        "holdings: {path: positions.csv}\nrules: {stress_loss_limit: .1}",
    ],
)
def test_failed_evaluation_replaces_stale_report(tmp_path, text):
    cfg, output = tmp_path / "a.yaml", tmp_path / "alerts.json"
    cfg.write_text(text)
    (tmp_path / "empty.csv").write_text("symbol,weight\n")
    (tmp_path / "nav.csv").write_text("date,ols\n2026-01-01,100\n2026-01-02,60\n")
    output.write_text('{"has_critical":false}')
    with pytest.raises(SystemExit) as failure:
        main(["check", "--config", str(cfg), "--out", str(output)])
    assert failure.value.code == 2
    data = json.loads(output.read_text(encoding="utf8"))
    assert data["has_critical"] and data["metrics"]["evaluation_status"] == "unavailable"


def test_partial_coverage_is_visible(tmp_path):
    cfg = tmp_path / "risk.yaml"
    (tmp_path / "holdings.csv").write_text("symbol,weight\nA,0\n")
    cfg.write_text(
        yaml.safe_dump({"rules": {"daily_loss": 0.1}, "holdings": {"path": "holdings.csv"}})
    )
    metrics = run_check(cfg).metrics
    assert metrics["evaluation_status"] == "partial"
    assert "daily_loss" in metrics["skipped"]
    assert metrics["attempted"] == ["single_name_weight"]

    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as failure:
        main(["check", "--config", str(cfg), "--out", str(out), "--require-complete"])
    assert failure.value.code == 2
    assert json.loads(out.read_text(encoding="utf8"))["has_critical"]
