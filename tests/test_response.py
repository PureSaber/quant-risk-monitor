import pandas as pd
import pytest

from quant_risk_monitor import advance_risk
from quant_risk_monitor.paired import paired_study


def test_pause_cooldown_ramp_and_relapse():
    state = None
    states = []
    for i, (loss, breach) in enumerate(
        [
            (0, False),
            (0, True),
            (0.12, False),
            (0.08, False),
            (0.04, False),
            (0.04, False),
            (0.03, False),
            (0, False),
            (0, True),
        ]
    ):
        state = advance_risk(
            state, session=i, breach=breach, drawdown=loss, utilization=0.97 if i == 0 else 0
        )
        states.append(state)
    assert [s["state"] for s in states] == [
        "restricted",
        "reduce_only",
        "paused",
        "paused",
        "cooldown",
        "recovering",
        "recovering",
        "normal",
        "reduce_only",
    ]
    assert states[5]["buy_fraction"] == 0.5
    with pytest.raises(ValueError, match="advance"):
        advance_risk(state, session=i, drawdown=0, breach=False)


def test_exact_holdout_attribution():
    df = pd.DataFrame(
        {
            "nav": [100, 110, 90, 100],
            "fees": [0, 1, 1, 1],
            "notional": [0, 50, 10, 20],
            "submitted": [0, 10, 10, 10],
            "filled": [0, 10, 5, 10],
        }
    )
    other = df.assign(nav=[100, 110, 100, 105], fees=[0, 1, 1, 0])
    result = paired_study({"baseline": df, "managed": other}, initial_nav=100, holdout_start=2)
    test = result["cases"]["managed"]["holdout"]
    assert test["fee_effect"] == pytest.approx(1 / 110)
    assert test["before_fee_effect"] == pytest.approx(4 / 110)
    assert test["drawdown_saved"] == pytest.approx(10 / 110)
    assert test["unfilled_fraction"] == 0.25
    with pytest.raises(ValueError):
        paired_study({"baseline": df, "bad": other.iloc[:-1]}, initial_nav=100, holdout_start=2)
