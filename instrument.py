"""Chart-header parsing, the header timeline, and per-call instrument resolution."""
from __future__ import annotations

import re
import time
from datetime import date

import pandas as pd

import ocr_clock
from config import STRIKE_STEP

MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
OUT_OF_SCOPE = re.compile(r"FIN\s*NIFTY|MIDCP|NIFTY\s*NEXT|GOLD|SILVER|CRUDE|BTC|BITCOIN|XAU|USD|EUR")
EXPIRY_RE = re.compile(r"(?<![\d.,])(0?[1-9]|[12]\d|3[01])\s*(" + "|".join(MONTHS) + r")[A-Z]*")
STRIKE_RE = re.compile(r"(\d[\d,]{4,})\s*(PUT|CALL|PE|CE)(?![A-Z])")
NUM = r"([\d,]+(?:\.\d+)?)"
OHLC_RE = re.compile(rf"[O0]\s*{NUM}\s*H\s*{NUM}\s*L\s*{NUM}\s*C\s*{NUM}")
CLOSE_RE = re.compile(r"(?<![A-Z])C\s*(\d[\d,]*\.\d\d)")


def is_chart_header(row: str) -> bool:
    """A chart's own header: an index name followed by OHLC values or an option. A price ticker has neither."""
    t = " ".join(row.upper().split())
    if not t.startswith(("NIFTY", "BANKNIFTY", "BANK NIFTY", "SENSEX")):
        return False
    return bool(re.search(r"[O0]\s*\d[\d,]*\.\d+\s*H\s*\d", t) or STRIKE_RE.search(t))


def underlying_of(text: str) -> str:
    t = text.upper()
    if OUT_OF_SCOPE.search(t):
        return ""
    if re.search(r"BANK\s*NIFTY|NIFTY\s*BANK", t):
        return "BANKNIFTY"
    if "SENSEX" in t:
        return "SENSEX"
    return "NIFTY" if "NIFTY" in t else ""


def parse_header(text: str) -> dict:
    """'NIFTY 29 Dec ₹25350 Put · NSE O.. H.. L.. C..' -> fields. OCR may mangle the rupee sign."""
    t = " ".join(text.upper().split())
    out = {"underlying": underlying_of(t), "expiry_day": None, "expiry_month": None,
           "strike": None, "option_type": "", "chart_price": None}
    head = OHLC_RE.split(t)[0]
    ex = EXPIRY_RE.search(head)
    if ex:
        out["expiry_day"], out["expiry_month"] = int(ex[1]), MONTHS.index(ex[2]) + 1
    st = STRIKE_RE.search(head)
    if st and out["underlying"]:
        # all three indices have 5-digit strikes; a misread rupee sign adds a leading digit
        strike = int(st[1].replace(",", "")[-5:])
        if strike % STRIKE_STEP[out["underlying"]] == 0:
            out["strike"], out["option_type"] = strike, "PE" if st[2] in ("PUT", "PE") else "CE"
    ohlc = OHLC_RE.search(t)
    close = CLOSE_RE.search(t)
    if close:
        out["chart_price"] = float(close[1].replace(",", ""))
    return out


def quote_price(column) -> float | None:
    """Number printed directly above a SELL/BUY label (position matters: axis labels are numbers too)."""
    prices = []
    for label, (x0, y0, x1, y1) in column:
        if label.strip().upper() in ("SELL", "BUY"):
            for text, (a0, b0, a1, b1) in column:
                above = 0 <= y0 - (b0 + b1) / 2 <= 2 * (y1 - y0) and a0 < x1 and a1 > x0
                if above and re.fullmatch(NUM, text.strip()):
                    prices.append(float(text.replace(",", "")))
    return max(prices) if prices else None


def parse_panes(items, width: int) -> list[dict]:
    """One result per chart pane. items = OCR boxes of the header strip. A header is a box naming an index
    with NSE/BSE, an option word or OHLC on its line; a price ticker has none. Only text from that line
    down, up to the next header to the right, belongs to the pane, so the strip can be generous."""
    anchors = []
    for text, (x0, y0, x1, y1) in sorted(items, key=lambda it: it[1][0]):
        option = STRIKE_RE.search(text.upper())  # an overlay can hide the index name
        if not underlying_of(text) and not option:
            continue
        line = " ".join(t for t, b in items
                        if x0 - 2 <= b[0] <= x0 + 0.25 * width and abs((b[1] + b[3]) - (y0 + y1)) <= y1 - y0)
        if option or re.search(r"NSE|BSE|PUT|CALL|\bCE\b|\bPE\b", line.upper()) or OHLC_RE.search(line.upper()):
            if not anchors or x0 - anchors[-1][0] > 0.15 * width:
                anchors.append((x0, y0, y1 - y0))
    edges = [0] + [a[0] - int(0.03 * width) for a in anchors[1:]] + [width + 1]
    panes = []
    for (_, top, height), left, right in zip(anchors, edges, edges[1:]):
        column = [it for it in items if left <= it[1][0] < right
                  and top - 0.6 * height <= (it[1][1] + it[1][3]) / 2 <= top + 4.5 * height]
        column.sort(key=lambda it: (round((it[1][1] - top) / max(height, 1)), it[1][0]))
        text = " ".join(t for t, _ in column)
        pane = {"header_text": text, **parse_header(text), "left": round(left / width, 4)}
        pane["quote_price"] = quote_price(column)  # always live; the OHLC line can show a hovered candle
        if pane["chart_price"] is None:
            pane["chart_price"] = pane["quote_price"]
        panes.append(pane)
    return _borrow(panes) or [{"header_text": "", **parse_header("")}]


def _borrow(panes: list[dict]) -> list[dict]:
    """Fill a partly hidden header from its neighbours: the only index on screen, and the expiry of the
    chart with the same strike."""
    names = {p["underlying"] for p in panes if p["underlying"]}
    for p in panes:
        if not p["underlying"] and len(names) == 1 and STRIKE_RE.search(p["header_text"].upper()):
            fixed = parse_header(f"{next(iter(names))} {p['header_text']}")
            p.update({k: v for k, v in fixed.items() if v not in (None, "")})
    for p in panes:
        twin = next((q for q in panes if q is not p and q["expiry_day"] and q["underlying"] == p["underlying"]
                     and q["strike"] == p["strike"]), None)
        if p["strike"] and not p["expiry_day"] and twin:
            p.update(expiry_day=twin["expiry_day"], expiry_month=twin["expiry_month"])
    return panes


def screen_timeline(frames, box, save=None) -> pd.DataFrame:
    """OCR the header strip of every sampled frame: one row per (time, pane)."""
    rows, read, done = [], ocr_clock.CachedReader(), 0
    started = time.time()
    for t, img in frames:
        part = ocr_clock.crop(img, box)
        panes = parse_panes(read(part), part.shape[1])
        rows += [{"media_ms": t, "pane": i, **pane} for i, pane in enumerate(panes)]
        done += 1
        if done % 300 == 0:
            if save:
                save(pd.DataFrame(rows))
            print(f"  screen: {done} frames, {(time.time() - started) / done:.2f}s each, "
                  f"{read.reused / max(read.reused + read.reads, 1):.0%} of boxes reused", flush=True)
    return pd.DataFrame(rows)


def expiry_from_master(day: int, month: int, trade_date: date, expiries: list[date]) -> date | None:
    hits = [e for e in expiries if e.day == day and e.month == month and e >= trade_date]
    return min(hits) if hits else None


def _value(row, key):
    v = getattr(row, key)
    return None if v is None or (not isinstance(v, str) and pd.isna(v)) else v


def recent_instruments(screen: pd.DataFrame, media_end_ms: int) -> list:
    """Distinct instruments on screen up to the end of the phrase (no lookahead), newest sighting of each.
    Looks back 10 s so one unreadable frame cannot hide a pane; if nothing, the last one within 60 s."""
    if screen.empty:
        return []
    seen = screen[screen.underlying.fillna("") != ""]
    past = seen[(seen.media_ms <= media_end_ms) & (seen.media_ms >= media_end_ms - 60_000)]
    window = past[past.media_ms >= media_end_ms - 10_000]
    if window.empty and not past.empty:
        window = past[past.media_ms == past.media_ms.max()]
    if window.empty:
        window = seen[(seen.media_ms > media_end_ms) & (seen.media_ms <= media_end_ms + 6_000)]
    latest = {}
    for row in window.sort_values("media_ms").itertuples():
        latest[(row.underlying, _value(row, "strike"), _value(row, "option_type") or "")] = row
    return sorted(latest.values(), key=lambda r: r.media_ms)


def resolve(call: dict, screen: pd.DataFrame) -> dict:
    """Screen gives the instrument; speech picks among several charts and fills gaps.
    Anything that cannot be decided is flagged and left unscored, never guessed."""
    said = {"underlying": call.get("spoken_underlying") or "", "strike": int(call.get("spoken_strike") or 0),
            "option_type": call.get("spoken_option_type") or ""}
    out = {"underlying": "", "expiry_day": None, "expiry_month": None, "strike": None,
           "option_type": "", "chart_price": None, "chart_price_ms": None, "instrument_source": "none"}
    flags = []
    rows = recent_instruments(screen, call["media_end_ms"])
    if not rows:
        if said["underlying"]:
            out.update(underlying=said["underlying"], strike=said["strike"] or None,
                       option_type=said["option_type"], instrument_source="speech")
            flags.append("no_screen_instrument")
        out["instrument_flags"] = ";".join(flags)
        return out

    matches = rows
    for key, label in (("underlying", "underlying"), ("option_type", "type"), ("strike", "strike")):
        if not said[key]:
            continue
        kept = [r for r in matches if (_value(r, key) or "") == said[key]]
        if kept:
            matches = kept
        elif any(_value(r, key) for r in matches):
            flags.append(f"speech_screen_{label}_mismatch")
    # option charts win over an index chart shown beside them
    matches = [r for r in matches if _value(r, "option_type")] or matches
    best = matches[-1]
    types = {_value(r, "option_type") for r in matches if _value(r, "option_type")}
    if len({(r.underlying, _value(r, "strike"), _value(r, "option_type")) for r in matches}) > 1:
        flags.append("several_charts_on_screen")

    out.update(underlying=best.underlying, instrument_source="screen", chart_price_ms=int(best.media_ms))
    if _value(best, "strike") is not None:
        out["strike"] = int(best.strike)
    # expiry by majority of recent sightings: an overlay can make one frame misread a digit
    same = screen[(screen.media_ms <= max(call["media_end_ms"], best.media_ms))
                  & (screen.media_ms >= call["media_end_ms"] - 120_000) & (screen.underlying == best.underlying)
                  & (screen.strike == best.strike if out["strike"] else True)]
    dates = same.dropna(subset=["expiry_day", "expiry_month"])
    if len(dates):
        day, month = dates[["expiry_day", "expiry_month"]].value_counts().index[0]
        out.update(expiry_day=int(day), expiry_month=int(month))
    out.update(option_type=_value(best, "option_type") or "", chart_price=_value(best, "chart_price"))
    if len(types) > 1:  # call and put both showing and he did not say which
        out.update(option_type="", chart_price=None)
        flags.append("option_type_ambiguous")
    elif not out["option_type"] and said["option_type"] and said["strike"]:
        # index chart on screen while he names an option: expiry stays unknown
        out.update(strike=said["strike"], option_type=said["option_type"], instrument_source="screen+speech",
                   chart_price=None)
        flags.append("option_from_speech_only")
    out["instrument_flags"] = ";".join(flags)
    return out
