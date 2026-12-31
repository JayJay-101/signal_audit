"""All settings. Override any field with a JSON file: run.py --config my.json"""
from __future__ import annotations

import dataclasses as dc
import json
import os
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
UNDERLYINGS = ("NIFTY", "BANKNIFTY", "SENSEX")
EXCHANGE = {"NIFTY": "NSE", "BANKNIFTY": "NSE", "SENSEX": "BSE"}
STRIKE_STEP = {"NIFTY": 50, "BANKNIFTY": 100, "SENSEX": 100}

# Index F&O session (open, close, close for a contract on its own expiry day), by effective date.
# Status on 2026-12-29: taken from web-search summaries of NSE circulars 74/2026, 109/2026, FAOP/77356
# and BSE contract specs/FAQs. The official pages were NOT readable when this was written. VERIFY.
SESSIONS = {
    "NSE": [("2000-01-01", "09:15", "15:30", "15:30"),
            ("2026-08-03", "09:15", "15:40", "15:40"),
            ("2026-12-07", "09:15", "15:45", "15:30")],
    "BSE": [("2000-01-01", "09:15", "15:30", "15:30"),
            ("2026-08-03", "09:15", "15:40", "15:40"),
            ("2026-12-07", "09:15", "15:45", "15:30")],
}
# 2026 weekday holidays from secondary sites (broker/blog lists), not the exchange circular. VERIFY.
HOLIDAYS = {d for d in (
    "2026-01-15 2026-01-26 2026-03-03 2026-03-26 2026-03-31 2026-04-03 2026-04-14 2026-05-01 "
    "2026-05-28 2026-06-26 2026-09-14 2026-10-02 2026-10-20 2026-11-10 2026-11-24 2026-12-25").split()}
SPECIAL_TRADING_DAYS = {"2026-02-01"}  # Budget Sunday, normal hours


@dc.dataclass
class Config:
    # paths (put output/work/cache on Drive; media on local disk)
    output_dir: str = "/content/drive/MyDrive/yt_calls/output"
    work_dir: str = "/content/drive/MyDrive/yt_calls/work"
    cache_dir: str = "/content/drive/MyDrive/yt_calls/cache"
    media_dir: str = "/content/media"
    delete_media: bool = True
    # fetch
    video_height: int = 480
    cookies_file: str = ""
    batch_count: int = 100          # Phase 3
    # speech
    whisper_model: str = "large-v3"
    whisper_device: str = "cuda"
    whisper_compute: str = "float16"
    whisper_beam: int = 5
    vad_min_silence_ms: int = 700
    # screen OCR. Crops are [x, y, w, h] as fractions of the frame; empty = auto-detect.
    crops: dict = dc.field(default_factory=dict)  # {"clock": [...], "header": [...]}
    header_step_s: float = 1.0    # whole video; frames are never written to disk
    clock_dense_s: float = 60.0
    clock_dense_step_s: float = 1.13
    clock_periodic_s: float = 150.0
    # intent
    llm_provider: str = "anthropic"  # anthropic | openai | ollama (local GPU) | colab (Gemini in Colab) | keyword
    llm_model: str = "claude-opus-5-6"  # for ollama e.g. "qwen3:14b"
    llm_base_url: str = ""           # openai-compatible or ollama server
    llm_num_ctx: int = 16384         # ollama context window; its small default would cut prompts
    llm_parallel: int = 4             # simultaneous requests to a cloud model
    llm_prefilter: bool = False      # large models read every line; small local ones are always prefiltered
    llm_think: bool = False          # ollama reasoning mode: slower, may judge better (untested)
    channel_notes: str = ""          # how this speaker trades, added to the model's instructions
    # how this channel trades
    one_position: bool = True        # a new buy closes whatever was open
    writes_options: bool = False     # False: "sell" never opens a short
    review_confidence: float = 0.7
    merge_window_s: int = 180
    # market data
    data_provider: str = "csv"       # upstox | dhan | csv | screen (prices read from the video)
    csv_data_dir: str = "/content/drive/MyDrive/yt_calls/market_csv"
    # scoring
    reaction_delay_s: float = 3.0
    slippage_points: float = 0.5
    slippage_pct: float = 0.0        # larger of points and pct is applied per fill
    max_hold_min: float = 30.0
    max_gap_min: float = 3.0         # missing minutes beyond this = data gap
    breakeven_pct: float = 0.5
    default_sl_pct: float = 10.0     # only for the separate default_* columns
    default_target_pct: float = 20.0
    price_check_tol_pct: float = 2.0


def load(path: str | None = None, **overrides) -> Config:
    data = {}
    if path:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    data.update({k: v for k, v in overrides.items() if v is not None})
    known = {f.name for f in dc.fields(Config)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return Config(**data)


def get_secret(name: str) -> str:
    """Environment first, then Colab Secrets. Never read secrets from files in the repo."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        from google.colab import userdata  # type: ignore
        return userdata.get(name)
    except Exception as exc:
        raise RuntimeError(f"secret {name!r} is not set (env var or Colab Secrets)") from exc


def is_trading_day(d: date) -> bool:
    iso = d.isoformat()
    if iso in SPECIAL_TRADING_DAYS:
        return True
    return d.weekday() < 5 and iso not in HOLIDAYS


def session(d: date, exchange: str, expiry: date | None = None) -> tuple[datetime, datetime] | None:
    """(open, close) in IST for index F&O on date d, or None if the market was shut."""
    if not is_trading_day(d):
        return None
    row = [r for r in SESSIONS[exchange] if r[0] <= d.isoformat()][-1]
    close = row[3] if expiry == d else row[2]
    at = lambda s: datetime.combine(d, time.fromisoformat(s), IST)
    return at(row[1]), at(close)
