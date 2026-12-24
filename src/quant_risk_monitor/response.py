"""Pure close-to-close risk transitions and cash-equity liquidation capacity."""

from math import isfinite

from quant_risk_monitor.models import Alert, Severity


def advance_risk(
    previous,
    *,
    session,
    breach,
    drawdown,
    utilization=0,
    halt_drawdown=0.12,
    resume_drawdown=0.06,
    warning=0.95,
    clear_sessions=2,
    ramp_sessions=2,
):
    """One observation per completed close. Targets must never advance this clock."""
    if not (
        0 <= resume_drawdown < halt_drawdown <= 1
        and 0 < warning <= 1
        and clear_sessions >= 1
        and ramp_sessions >= 1
    ):
        raise ValueError("invalid risk thresholds or recovery periods")
    old = previous or {}
    prior = old.get("state", "normal")
    if previous and session <= previous["session"]:
        raise ValueError("risk observations must advance by session")
    clear = step = 0
    if drawdown >= halt_drawdown or (prior == "paused" and drawdown > resume_drawdown):
        state = "paused"
    elif breach:
        state = "reduce_only"
    elif prior in {"reduce_only", "paused", "cooldown"}:
        clear = old.get("clear", 0) + 1
        state = "cooldown" if clear < clear_sessions else "recovering"
        step = int(state == "recovering")
    elif prior == "recovering" and old["step"] < ramp_sessions:
        state, step = "recovering", old["step"] + 1
    else:
        state = "restricted" if utilization >= warning else "normal"
    fraction = step / ramp_sessions if state == "recovering" else float(state == "normal")
    return {
        "session": session,
        "state": state,
        "previous": prior,
        "clear": clear,
        "step": step,
        "buy_fraction": fraction,
        "drawdown": drawdown,
        "utilization": utilization,
    }


def exit_capacity(
    weights, trading, quotes, *, nav, participation, max_days, spread_bps=0, impact_bps=0
):
    """Capacity of traded instruments, before ETF expansion. ADV and NAV share a currency."""
    if not (
        0 < participation <= 1 and max_days > 0 and nav > 0 and spread_bps >= 0 and impact_bps >= 0
    ):
        raise ValueError("invalid liquidation assumptions")
    rows, alerts = {}, []
    for symbol, weight in weights.items():
        if not weight:
            continue
        amount = float(weight) * float(nav)
        adv = float(quotes[symbol])
        if not isfinite(adv) or adv < 0:
            raise ValueError("ADV must be finite and nonnegative")
        capacity = adv * participation if trading.get(symbol) in {"both", "sell"} else 0
        days = amount / capacity if capacity else None
        cost = (
            None
            if not capacity
            else amount
            * (spread_bps + impact_bps * min(participation, amount / adv) ** 0.5)
            / 10000
        )
        rows[symbol] = {
            "days": days,
            "daily_capacity": capacity,
            "estimated_cost": cost,
            "position_value": amount,
            "adv": adv,
        }
        if days is None or days > max_days:
            alerts.append(
                Alert(
                    "account.exit_capacity",
                    Severity.CRITICAL,
                    "Position cannot exit within the allowed horizon",
                    {"layer": "L4", "symbol": symbol, "days": days, "max_days": max_days},
                )
            )
    return rows, alerts
