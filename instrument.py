"""Chart-header parsing, the header timeline, and per-call instrument resolution."""
from __future__ import annotations

import re
from datetime import date

import pandas as pd

import ocr_clock
from config import STRIKE_STEP

MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
OUT_OF_SCOPE = re.compile(r"FIN\s*NIFTY|MIDCP|NIFTY\s*NEXT|GOLD|SILVER|CRUDE|BTC|BITCOIN|XAU|USD|EUR")
EXPIRY_RE = re.compile(r"(?<!\d)([0-3]?\d)\s*(" + "|".join(MONTHS) + r")[A-Z]*")
STRIKE_RE = re.compile(r"(\d[\d,]{4,})\s*(PUT|CALL|PE|CE)(?![A-Z])")
NUM = r"([\d,]+(?:\.\d+)?)"
OHLC_RE = re.compile(rf"[O0]\s*{NUM}\s*H\s*{NUM}\s*L\s*{NUM}\s*C\s*{NUM}")
QUOTE_RE = re.compile(rf"{NUM}\s*(?:SELL|BUY)")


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
    quote = QUOTE_RE.search(t)
    price = quote[1] if quote else ohlc[4] if ohlc else None
    if price:
        out["chart_price"] = float(price.replace(",", ""))
    return out


def parse_panes(items, width: int) -> list[dict]:
    """One result per chart pane. items = OCR boxes of the header strip. Charts sit side by side, so each
    header starts a column and everything to its right (up to the next header) belongs to it."""
    anchors = []
    for text, (x0, *_) in sorted(items, key=lambda it: it[1][0]):
        t = text.upper()
        if underlying_of(t) and re.search(r"NSE|BSE|PUT|CALL|\bCE\b|\bPE\b|\d{5}", t):
            if not anchors or x0 - anchors[-1] > 0.15 * width:
                anchors.append(x0)
    if not anchors:
        anchors = [0]
    edges = [0] + [x - int(0.03 * width) for x in anchors[1:]] + [width + 1]
    panes = []
    for left, right in zip(edges, edges[1:]):
        column = [it for it in items if left <= it[1][0] < right]
        column.sort(key=lambda it: ((it[1][1] + it[1][3]) // 30, it[1][0]))
        text = " ".join(t for t, _ in column)
        panes.append({"header_text": text, **parse_header(text)})
    return panes


def screen_timeline(frames, box) -> pd.DataFrame:
    """OCR the header strip of every sampled frame: one row per (time, pane)."""
    rows = []
    for t, img in frames:
        part = ocr_clock.crop(img, box)
        panes = parse_panes(ocr_clock.ocr(part, side=1920), part.shape[1])
        rows += [{"media_ms": t, "pane": i, **pane} for i, pane in enumerate(panes)]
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
    for key in ("expiry_day", "expiry_month", "strike"):
        if _value(best, key) is not None:
            out[key] = int(_value(best, key))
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
