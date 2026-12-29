"""Chart-header parsing, the header timeline, and per-call instrument resolution."""
from __future__ import annotations

import re
from datetime import date

import cv2
import numpy as np
import pandas as pd

import intent
import ocr_clock
from config import STRIKE_STEP

MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
OUT_OF_SCOPE = re.compile(r"FIN\s*NIFTY|MIDCP|NIFTY\s*NEXT|GOLD|SILVER|CRUDE|BTC|BITCOIN|XAU|USD|EUR")
EXPIRY_RE = re.compile(r"(?<!\d)([0-3]?\d)\s*(" + "|".join(MONTHS) + r")[A-Z]*")
STRIKE_RE = re.compile(r"(\d[\d,]{4,})\s*(PUT|CALL|PE|CE)(?![A-Z])")
NUM = r"([\d,]+(?:\.\d+)?)"
OHLC_RE = re.compile(rf"O\s*{NUM}\s*H\s*{NUM}\s*L\s*{NUM}\s*C\s*{NUM}")
QUOTE_RE = re.compile(rf"{NUM}\s*(?:SELL|BUY)")


def is_header(text: str) -> bool:
    t = text.upper()
    return ("NIFTY" in t or "SENSEX" in t) and bool(re.search(r"NSE|BSE|PUT|CALL|\bCE\b|\bPE\b|·", t))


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


def wanted_times(words: pd.DataFrame, background_s: float = 30.0):
    """Predicate on media_ms: around any trade keyword (independent of the LLM), plus a sparse background."""
    windows = [(u["start_ms"] - 12_000, u["end_ms"] + 6_000) for u in intent.utterances(words)
               if intent.KEYWORDS.search(u["text"])]
    step = int(background_s * 1000)
    last = {"slot": None}

    def wanted(t: int) -> bool:
        if t // step != last["slot"]:
            last["slot"] = t // step
            return True
        return any(a <= t <= b for a, b in windows)

    return wanted


def screen_timeline(frames, box, wanted=lambda t: True) -> pd.DataFrame:
    """frames = iterable of (media_ms, image). OCR is skipped while the header crop barely changes."""
    rows, previous, last = [], None, None
    for t, img in frames:
        if not wanted(t):
            continue
        part = ocr_clock.crop(img, box)
        small = cv2.resize(cv2.cvtColor(part, cv2.COLOR_BGR2GRAY), (320, 48))
        if previous is None or np.mean(cv2.absdiff(small, previous)) > 0.8:
            text = " ".join(x for x, _ in ocr_clock.ocr(part))
            last, previous = {"header_text": text, **parse_header(text)}, small
        rows.append({"media_ms": t, **last})
    return pd.DataFrame(rows)


def expiry_from_master(day: int, month: int, trade_date: date, expiries: list[date]) -> date | None:
    hits = [e for e in expiries if e.day == day and e.month == month and e >= trade_date]
    return min(hits) if hits else None


def pick_screen_row(screen: pd.DataFrame, media_end_ms: int):
    """Last header seen at or before the end of the phrase (no lookahead); short forward fallback."""
    if screen.empty:
        return None, False
    before = screen[(screen.media_ms <= media_end_ms) & (screen.media_ms >= media_end_ms - 60_000)]
    usable = before[before.underlying.fillna("") != ""]
    if usable.empty:
        after = screen[(screen.media_ms > media_end_ms) & (screen.media_ms <= media_end_ms + 6_000)]
        usable = after[after.underlying.fillna("") != ""]
    if usable.empty:
        return None, False
    recent = before[before.media_ms >= media_end_ms - 15_000]
    keys = {(r.underlying, r.strike, r.option_type) for r in recent.itertuples() if r.underlying}
    return usable.iloc[-1], len({str(k) for k in keys}) > 1


def resolve(call: dict, screen: pd.DataFrame) -> dict:
    """Screen is primary, speech fills gaps; disagreements are flagged, never silently resolved."""
    row, changed = pick_screen_row(screen, call["media_end_ms"])
    said_u = call.get("spoken_underlying") or ""
    said_k = int(call.get("spoken_strike") or 0)
    said_t = call.get("spoken_option_type") or ""
    flags = ["header_changed"] if changed else []
    out = {"underlying": "", "expiry_day": None, "expiry_month": None, "strike": None,
           "option_type": "", "chart_price": None, "chart_price_ms": None, "instrument_source": "none"}
    if row is not None:
        out.update(underlying=row.underlying, instrument_source="screen", chart_price_ms=int(row.media_ms))
        for key in ("expiry_day", "expiry_month", "strike", "chart_price"):
            if not pd.isna(row[key]):
                out[key] = row[key] if key == "chart_price" else int(row[key])
        out["option_type"] = row.option_type if isinstance(row.option_type, str) else ""
        for name, said, seen in (("underlying", said_u, out["underlying"]), ("strike", said_k, out["strike"]),
                                 ("type", said_t, out["option_type"])):
            if said and seen and said != seen:
                flags.append(f"speech_screen_{name}_mismatch")
        if not out["option_type"] and said_t and said_k:
            # index chart on screen while he names an option: expiry stays unknown
            out.update(strike=said_k, option_type=said_t, instrument_source="screen+speech", chart_price=None)
            flags.append("option_from_speech_only")
    elif said_u:
        out.update(underlying=said_u, strike=said_k or None, option_type=said_t, instrument_source="speech")
        flags.append("no_screen_instrument")
    out["instrument_flags"] = ";".join(flags)
    return out
