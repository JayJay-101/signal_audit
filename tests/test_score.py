"""Hand-made bars. Call at 10:00:20; bar i starts at 10:00 + i minutes."""
from datetime import date, datetime, timedelta

import pytest

import config
from score import simulate

DAY = date(2026, 12, 28)
T0 = datetime(2026, 12, 28, 10, 0, tzinfo=config.IST)
SESSION = (T0.replace(hour=9, minute=15), T0.replace(hour=15, minute=45))
CFG = config.Config(reaction_delay_s=3, slippage_points=0, breakeven_pct=0.5, max_hold_min=30)


def bars(*ohlc):
    return [(T0 + timedelta(minutes=i), *row) for i, row in enumerate(ohlc)]


def pos(**kw):
    base = {"call_time": T0 + timedelta(seconds=20), "side": "BUY", "option_type": "CE", "quoted_entry": None,
            "condition": None, "sl": None, "target": None, "updates": [], "exit_time": None}
    return {**base, **kw}


def run(p, b, index=None, cfg=CFG, view="executable", session=SESSION):
    return simulate(p, b, index or {}, session, cfg, view)


FLAT = (100, 101, 99, 100)


def test_entry_is_next_bar_open_not_the_call_bar():
    r = run(pos(), bars((50, 51, 49, 50), (100, 101, 99, 100), FLAT))
    assert r["entry_price"] == 100 and r["entry_time"] == T0 + timedelta(minutes=1)


def test_delay_can_push_entry_a_bar_later():
    r = run(pos(call_time=T0 + timedelta(seconds=58)), bars(FLAT, (100, 101, 99, 100), (110, 111, 109, 110)))
    assert r["entry_price"] == 110


def test_target_hit_and_metrics():
    r = run(pos(sl={"price": 90}, target={"price": 120}),
            bars(FLAT, (100, 104, 96, 102), (102, 125, 101, 122), FLAT))
    assert (r["outcome"], r["exit_price"], r["pnl_points"]) == ("HIT", 120, 20)
    assert r["mfe_points"] == 20 and r["mae_points"] == 4 and r["secs_to_mfe"] == 60


def test_stop_loss_is_a_miss_and_later_high_is_ignored():
    r = run(pos(sl={"price": 90}, target={"price": 120}), bars(FLAT, (100, 101, 88, 95), (95, 200, 90, 190)))
    assert (r["outcome"], r["pnl_points"], r["sl_hit"]) == ("MISS", -10, True)
    assert r["mfe_points"] == 0 and r["mae_points"] == 10


def test_gap_through_stop_fills_at_open():
    r = run(pos(sl={"price": 90}), bars(FLAT, FLAT, (80, 82, 79, 81)))
    assert r["exit_price"] == 80 and r["outcome"] == "MISS"


def test_both_levels_in_one_bar_is_ambiguous_with_sl_first():
    r = run(pos(sl={"price": 90}, target={"price": 110}), bars(FLAT, (100, 115, 85, 100)))
    assert r["outcome"] == "AMBIGUOUS" and r["pnl_points"] is None and r["sl_first_pnl_points"] == -10


def test_short_side_signs():
    r = run(pos(side="SELL", sl={"price": 110}, target={"price": 80}), bars(FLAT, (100, 101, 78, 79)))
    assert r["outcome"] == "HIT" and r["pnl_points"] == 20


def test_his_exit_uses_next_open():
    r = run(pos(exit_time=T0 + timedelta(minutes=2, seconds=30)),
            bars(FLAT, FLAT, (100, 130, 99, 125), (112, 140, 111, 139)))
    assert (r["exit_reason"], r["exit_price"], r["outcome"]) == ("HIS_EXIT", 112, "EXIT_PROFIT")
    assert r["mfe_points"] == 30  # the 140 after he left does not count


def test_max_hold_without_levels_does_not_invent_hit_or_miss():
    cfg = config.Config(reaction_delay_s=3, slippage_points=0, max_hold_min=2)
    r = run(pos(), bars(FLAT, FLAT, (100, 100, 95, 95), (95, 300, 95, 300)), cfg=cfg)
    assert (r["outcome"], r["exit_reason"], r["exit_price"]) == ("EXIT_LOSS", "MAX_HOLD", 95)


def test_session_close_stops_tracking():
    session = (SESSION[0], T0 + timedelta(minutes=2))
    r = run(pos(), bars(FLAT, (100, 101, 99, 101), (101, 300, 101, 300)), session=session)
    assert (r["exit_reason"], r["exit_price"]) == ("SESSION_CLOSE", 101)


def test_conditional_activates_only_when_level_trades():
    p = pos(condition={"level": 120, "direction": "above", "basis": "premium"})
    assert run(p, bars(FLAT, FLAT, FLAT))["outcome"] == "NOT_TRIGGERED"
    r = run(p, bars(FLAT, FLAT, (100, 121, 100, 119), (118, 119, 117, 118)))
    assert r["entry_price"] == 118 and r["entry_time"] == T0 + timedelta(minutes=3)
    called = run(p, bars(FLAT, (100, 121, 100, 119)), view="as_called")
    assert called["entry_price"] == 120


def test_trailing_stop_applies_only_after_it_is_spoken():
    update = {"time": T0 + timedelta(minutes=2, seconds=10), "kind": "sl", "price": 105}
    r = run(pos(sl={"price": 90}, updates=[update]),
            bars(FLAT, FLAT, (100, 112, 100, 110), (110, 111, 104, 106)))
    assert (r["exit_price"], r["outcome"]) == (105, "EXIT_PROFIT")


def test_index_level_stop_on_a_put_fills_at_next_option_open():
    index = {T0 + timedelta(minutes=1): (25000, 25060, 24990, 25050), T0 + timedelta(minutes=2): (25050,) * 4}
    r = run(pos(option_type="PE", sl={"price": 25040, "basis": "index"}), bars(FLAT, FLAT, (85, 86, 84, 85)),
            index=index)
    assert r["exit_reason"] == "SL" and r["exit_price"] == 85


def test_slippage_is_adverse_both_ways():
    cfg = config.Config(reaction_delay_s=3, slippage_points=1)
    r = run(pos(target={"price": 120}), bars(FLAT, (100, 125, 99, 124)), cfg=cfg)
    assert r["entry_price"] == 101 and r["exit_price"] == 119 and r["pnl_points"] == 18


def test_missing_data_is_no_data():
    assert run(pos(), [])["outcome"] == "NO_DATA"
    assert run(pos(), [(T0 + timedelta(minutes=20), *FLAT)])["outcome"] == "NO_DATA"


@pytest.mark.parametrize("day,exchange,expiry,close", [
    ("2026-07-31", "NSE", None, "15:30"), ("2026-08-03", "NSE", None, "15:40"),
    ("2026-12-07", "NSE", None, "15:45"), ("2026-12-29", "NSE", "2026-12-29", "15:30"),
])
def test_session_close_by_date(day, exchange, expiry, close):
    got = config.session(date.fromisoformat(day), exchange, date.fromisoformat(expiry) if expiry else None)
    assert got[1].strftime("%H:%M") == close


def test_no_session_on_holiday_or_weekend():
    assert config.session(date(2026, 12, 25), "NSE") is None
    assert config.session(date(2026, 12, 27), "BSE") is None
    assert config.session(date(2026, 2, 1), "NSE") is not None


def test_target_already_passed_is_not_a_hit():
    p = pos(quoted_entry=56, sl={"price": 42}, target={"price": 64})
    late = bars(FLAT, (67.2, 68, 66, 67), FLAT)
    r = run(p, late)
    assert (r["outcome"], r["exit_reason"], r["pnl_points"]) == ("NOT_TRIGGERED", "TARGET_PASSED_BEFORE_ENTRY", None)


def test_second_bars_enter_right_after_the_call_and_ignore_earlier_touches():
    sec = lambda s, price: (T0 + timedelta(seconds=s), price, price, price, price)
    ticks = [sec(0, 56.0)] + [sec(s, 67.0) for s in range(1, 21)] + [sec(24, 56.5)] + [sec(s, 60.0) for s in range(25, 40)] \
        + [sec(50, 64.9)]
    cfg = config.Config(reaction_delay_s=3, slippage_points=0)
    p = pos(quoted_entry=56, sl={"price": 42}, target={"price": 64})
    r = simulate(p, ticks, {}, SESSION, cfg, "executable", timedelta(seconds=1))
    assert (r["entry_price"], r["exit_price"], r["outcome"]) == (56.5, 64.9, "HIT")
    called = simulate(p, ticks, {}, SESSION, cfg, "as_called", timedelta(seconds=1))
    assert called["outcome"] == "NOT_TRIGGERED"  # 56.0 traded before the call ended; 56.0 never traded after
