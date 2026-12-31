"""Pure scoring on price bars (1-minute from data APIs, 1-second from the screen). No I/O, no lookahead.

A bar is stamped with its START time. "As executable": a decision at time T is acted on at the OPEN of
the first bar that starts strictly after T + reaction delay. "As called": no delay or slippage, his
quoted prices; without a quoted entry, the open of the minute in which he spoke.

position = {call_time, side 'BUY'|'SELL', option_type 'CE'|'PE'|'', quoted_entry,
            condition {level, direction, basis}|None,
            sl {price|points, basis}|None, target {price|points, basis}|None,
            updates [{time, kind 'sl'|'target', price|points|to_cost, basis}], exit_time|None}
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from config import Config

MINUTE = timedelta(minutes=1)
HORIZONS = (1, 3, 5, 15, 30)


def _blank(view: str) -> dict:
    keys = ["entry_time", "entry_price", "exit_time", "exit_price", "exit_reason", "pnl_points", "pnl_pct",
            "mfe_points", "mfe_pct", "secs_to_mfe", "mae_points", "mae_pct", "secs_to_mae", "max_drawdown_pct",
            "sl_hit", "sl_hit_time", "target_hit", "sl_first_exit_price", "sl_first_pnl_points",
            "sl_first_pnl_pct"]
    keys += [f"move_{n}m" for n in HORIZONS] + [f"index_move_{n}m" for n in HORIZONS]
    return {"view": view, "outcome": "NO_DATA", "flags": "", **{k: None for k in keys}}


def _level(spec: dict | None, entry: float, toward: int) -> tuple[float | None, str]:
    """Resolve price/points/to_cost into (absolute level, basis). toward: -1 = adverse, +1 = favourable."""
    if not spec:
        return None, "premium"
    if spec.get("to_cost"):
        return entry, "premium"
    if spec.get("price"):
        return float(spec["price"]), spec.get("basis") or "premium"
    if spec.get("points"):
        return entry + toward * float(spec["points"]), "premium"
    return None, "premium"


def simulate(pos: dict, bars: list, index: dict, session: tuple, cfg: Config, view: str = "executable",
             step: timedelta = MINUTE) -> dict:
    """bars: [(start, o, h, l, c)] for the traded instrument. index: {start: (o,h,l,c)}."""
    out = _blank(view)
    flags: list[str] = []
    executable = view == "executable"
    delay = timedelta(seconds=cfg.reaction_delay_s) if executable else timedelta(0)
    opened, closed = session
    bars = [b for b in bars if opened <= b[0] < closed]
    if not bars:
        return out
    d = 1 if pos["side"] == "BUY" else -1
    market = d * (-1 if pos.get("option_type") == "PE" else 1)  # direction needed in the index

    def due(t: datetime, bar_start: datetime) -> bool:
        # executable: strictly before the bar opens. as-called: the minute he spoke counts.
        return t + delay < bar_start if executable else t < bar_start + step

    def slip(price: float) -> float:
        return max(cfg.slippage_points, price * cfg.slippage_pct / 100) if executable else 0.0

    def finish(outcome: str, **kw) -> dict:
        out.update(outcome=outcome, flags=";".join(flags), **kw)
        return out

    start = next((i for i, b in enumerate(bars) if due(pos["call_time"], b[0])), None)
    if start is None:
        return finish("NOT_TRIGGERED", exit_reason="NO_BAR_AFTER_CALL")
    if bars[start][0] - pos["call_time"] > timedelta(minutes=cfg.max_gap_min):
        return finish("NO_DATA", exit_reason="DATA_GAP_AT_ENTRY")
    trigger_deadline = pos["call_time"] + timedelta(minutes=cfg.max_hold_min)
    exit_time = pos.get("exit_time")

    # ---- entry ----
    cond = pos.get("condition")
    mid_bar_fill = False
    if cond or (not executable and pos.get("quoted_entry")):
        level = cond["level"] if cond else pos["quoted_entry"]
        hit = None
        for i in range(start, len(bars)):
            t, o, h, l, c = bars[i]
            if t >= trigger_deadline or (exit_time and due(exit_time, t)):
                break
            if t < pos["call_time"]:
                continue  # a price that traded before he finished speaking cannot fill his order
            if cond and cond.get("basis") == "index":
                if t not in index:
                    continue
                o, h, l, c = index[t]
            if cond:
                touched = h >= level if cond["direction"] == "above" else l <= level
            else:
                touched = l <= level <= h
            if touched:
                hit = i
                break
        if hit is None:
            return finish("NOT_TRIGGERED", exit_reason="LEVEL_NOT_REACHED")
        if executable:
            if hit + 1 >= len(bars):
                return finish("NOT_TRIGGERED", exit_reason="NO_BAR_AFTER_TRIGGER")
            entry_i, entry = hit + 1, bars[hit + 1][1]
        else:
            entry_i = hit
            premium_level = not (cond and cond.get("basis") == "index")
            entry = level if premium_level else bars[hit][1]
            mid_bar_fill = entry != bars[hit][1]
    else:
        entry_i, entry = start, bars[start][1]
    entry += d * slip(entry)
    entry_time = bars[entry_i][0]
    deadline = min(entry_time + timedelta(minutes=cfg.max_hold_min), closed)

    sl, sl_basis = _level(pos.get("sl"), entry, -d)
    target, target_basis = _level(pos.get("target"), entry, d)
    if pos.get("sl") and pos["sl"].get("basis") == "index" and pos["sl"].get("points"):
        flags.append("index_points_read_as_premium")
    updates = sorted(pos.get("updates", []), key=lambda u: u["time"])

    exit_price = reason = sl_first = None
    exit_i, exit_at_open, intrabar = entry_i, False, False
    pending_index_exit = None
    prev_t = None
    for i in range(entry_i, len(bars)):
        t, o, h, l, c = bars[i]
        if t >= deadline:
            break
        if prev_t and t - prev_t > timedelta(minutes=cfg.max_gap_min):
            flags.append("data_gap")
        prev_t, exit_i = t, i
        if pending_index_exit:
            reason, exit_price, exit_at_open = pending_index_exit, o - d * slip(o), True
            break
        while updates and due(updates[0]["time"], t):
            u = updates.pop(0)
            value, basis = _level(u, entry, -d if u["kind"] == "sl" else d)
            if value is None:
                continue
            if u["kind"] == "sl":
                sl, sl_basis = value, basis
            else:
                target, target_basis = value, basis
        if exit_time and due(exit_time, t):
            reason, exit_price, exit_at_open = "HIS_EXIT", o - d * slip(o), True
            break
        first = i == entry_i and not mid_bar_fill
        sl_now = tg_now = False
        if sl is not None and sl_basis == "premium":
            if d * (o - sl) <= 0 and not (mid_bar_fill and i == entry_i):
                reason, exit_price, exit_at_open = "SL", o - d * slip(o), True
                if first:
                    flags.append("sl_already_breached_at_entry")
                break
            sl_now = l <= sl if d > 0 else h >= sl
        if target is not None and target_basis == "premium":
            if d * (o - target) >= 0 and not (mid_bar_fill and i == entry_i):
                if first and executable:  # the move was over before a viewer could get in: no trade, no "hit"
                    return finish("NOT_TRIGGERED", exit_reason="TARGET_PASSED_BEFORE_ENTRY")
                reason, exit_price, exit_at_open = "TARGET", o - d * slip(o), True
                break
            tg_now = h >= target if d > 0 else l <= target
        index_sl = index_tg = False
        if t in index:
            _, ih, il, _ = index[t]
            if sl is not None and sl_basis == "index":
                index_sl = il <= sl if market > 0 else ih >= sl
            if target is not None and target_basis == "index":
                index_tg = ih >= target if market > 0 else il <= target
        if mid_bar_fill and i == entry_i and (sl_now or tg_now):
            reason, intrabar = "AMBIGUOUS", True
            sl_first = (sl if sl is not None else entry) - d * slip(entry)
            break
        if (sl_now or index_sl) and (tg_now or index_tg):
            reason, intrabar = "AMBIGUOUS", True
            sl_first = (sl - d * slip(sl)) if sl_now else (c - d * slip(c))
            break
        if sl_now:
            reason, exit_price, intrabar = "SL", sl - d * slip(sl), True
            break
        if tg_now:
            reason, exit_price, intrabar = "TARGET", target - d * slip(target), True
            break
        if index_sl or index_tg:
            pending_index_exit = "SL" if index_sl else "TARGET"  # option fill: next bar open

    if reason is None:
        c = bars[exit_i][4]
        exit_price = c - d * slip(c)
        reason = "SESSION_CLOSE" if deadline == closed else "MAX_HOLD"
        if bars[exit_i][0] < deadline - timedelta(minutes=cfg.max_gap_min):
            reason = "DATA_END"
            flags.append("data_gap")
    exit_bar_time = bars[exit_i][0]
    measured_exit = sl_first if reason == "AMBIGUOUS" else exit_price

    # ---- path metrics. Extremes of the exit bar after an intrabar/open exit are unknowable. ----
    mfe = mae = drawdown = 0.0
    t_mfe = t_mae = 0.0
    peak = entry
    for i in range(entry_i, exit_i + 1):
        t, o, h, l, c = bars[i]
        if i == exit_i and (exit_at_open or intrabar):
            prices = [measured_exit] if exit_at_open else [o, measured_exit]
        else:
            prices = [h, l]
        secs = (t - entry_time).total_seconds()
        for p in prices:
            fav = d * (p - entry)
            if fav > mfe:
                mfe, t_mfe = fav, secs
            if -fav > mae:
                mae, t_mae = -fav, secs
            drawdown = max(drawdown, d * (peak - p))
        for p in prices:
            peak = max(peak, p) if d > 0 else min(peak, p)

    pct = lambda x: round(100 * x / entry, 3) if entry else None
    out.update(entry_time=entry_time, entry_price=round(entry, 2),
               exit_time=exit_bar_time if (exit_at_open or intrabar) else exit_bar_time + step,
               exit_reason=reason, mfe_points=round(mfe, 2), mfe_pct=pct(mfe), secs_to_mfe=t_mfe,
               mae_points=round(mae, 2), mae_pct=pct(mae), secs_to_mae=t_mae, max_drawdown_pct=pct(drawdown),
               sl_hit=reason == "SL", sl_hit_time=exit_bar_time if reason == "SL" else None,
               target_hit=reason == "TARGET")

    by_time = {b[0]: b for b in bars}
    for n in HORIZONS:
        t = entry_time + n * MINUTE - step  # last bar inside the first n minutes
        if t not in by_time:  # tolerate a few unseen seconds
            t = next((t - i * step for i in range(1, 6) if step < MINUTE and t - i * step in by_time), t)
        if t in by_time:
            out[f"move_{n}m"] = round(d * (by_time[t][4] - entry), 2)
        if t in index and entry_time in index:
            out[f"index_move_{n}m"] = round(index[t][3] - index[entry_time][0], 2)

    if reason == "AMBIGUOUS":
        pnl = d * (sl_first - entry)
        return finish("AMBIGUOUS", sl_first_exit_price=round(sl_first, 2), sl_first_pnl_points=round(pnl, 2),
                      sl_first_pnl_pct=pct(pnl))
    pnl = d * (exit_price - entry)
    if reason == "TARGET":
        outcome = "HIT"
    elif abs(100 * pnl / entry) <= cfg.breakeven_pct:
        outcome = "BREAKEVEN"
    elif reason == "SL":
        outcome = "MISS" if pnl < 0 else "EXIT_PROFIT"
    else:
        outcome = "EXIT_PROFIT" if pnl > 0 else "EXIT_LOSS"
    return finish(outcome, exit_price=round(exit_price, 2), pnl_points=round(pnl, 2), pnl_pct=pct(pnl))


def score_call(pos: dict, bars: pd.DataFrame, index_bars: pd.DataFrame, session: tuple, cfg: Config,
               step: timedelta = MINUTE) -> list[dict]:
    """Both views, plus default SL/target columns when he gave neither."""
    rows = [tuple([r.ts.to_pydatetime(), r.open, r.high, r.low, r.close]) for r in bars.itertuples()]
    index = {r.ts.to_pydatetime(): (r.open, r.high, r.low, r.close) for r in index_bars.itertuples()}
    results = []
    for view in ("as_called", "executable"):
        res = simulate(pos, rows, index, session, cfg, view, step)
        no_levels = not pos.get("sl") and not pos.get("target") and not pos.get("updates")
        if no_levels and res["entry_price"]:
            d = 1 if pos["side"] == "BUY" else -1
            entry = res["entry_price"]
            sl = round(entry * (1 - d * cfg.default_sl_pct / 100), 2)
            tg = round(entry * (1 + d * cfg.default_target_pct / 100), 2)
            alt = simulate({**pos, "sl": {"price": sl}, "target": {"price": tg}}, rows, index, session, cfg, view, step)
            res.update(default_sl=sl, default_target=tg, default_outcome=alt["outcome"],
                       default_pnl_points=alt["pnl_points"], default_pnl_pct=alt["pnl_pct"])
        results.append(res)
    return results
