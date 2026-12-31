"""1-minute bars from Upstox, Dhan or local CSVs, cached on disk.

Missing data returns an empty frame (-> NO_DATA). Nothing is ever synthesised or substituted.
Auth/plan errors raise, so they fail the stage instead of quietly becoming NO_DATA.

API shapes were taken from the official SDKs (upstox-python-sdk 2.33.0, dhanhq 2.3.0). The vendors'
documentation sites could not be opened while writing this: limits and response fields are
UNVERIFIED until run with your account (`run.py check-data`).
"""
from __future__ import annotations

import io
import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

from config import EXCHANGE, IST, STRIKE_STEP, Config, get_secret
from manifest import write_csv

COLUMNS = ["ts", "open", "high", "low", "close"]


def empty() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def normalise(df: pd.DataFrame, day: date) -> pd.DataFrame:
    if df.empty:
        return empty()
    ts = pd.to_datetime(df["ts"])
    df = df.assign(ts=ts.dt.tz_localize(IST) if ts.dt.tz is None else ts.dt.tz_convert(IST))
    df = df[df.ts.dt.date == day]
    return df[COLUMNS].drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


class Provider:
    name = "base"
    master_backed = True
    step = timedelta(minutes=1)  # bar length

    def __init__(self, cfg: Config):
        self.cfg, self.note = cfg, ""

    def expiries(self, underlying: str, trade_date: date) -> list[date]:
        raise NotImplementedError

    def fetch(self, inst: dict, day: date, probe=None) -> pd.DataFrame:
        raise NotImplementedError

    def bars(self, inst: dict, day: date, probe=None) -> pd.DataFrame:
        """inst = {underlying, expiry|None, strike|None, option_type}. No option_type = the index."""
        tag = f"{inst['expiry']}_{inst['strike']}{inst['option_type']}" if inst.get("option_type") else "INDEX"
        path = Path(self.cfg.cache_dir) / self.name / inst["underlying"] / day.isoformat() / f"{tag}.csv"
        if path.exists():
            return normalise(pd.read_csv(path), day)
        df = normalise(self.fetch(inst, day, probe), day)
        # never cache an empty or a still-forming day
        if not df.empty and day < datetime.now(IST).date():
            write_csv(path, df)
        return df


class CsvProvider(Provider):
    """<dir>/<UNDERLYING>/<YYYY-MM-DD>/INDEX.csv and <expiry>_<strike><CE|PE>.csv
    with columns timestamp|ts,open,high,low,close (IST bar-start times)."""
    name = "csv"

    def bars(self, inst, day, probe=None):
        tag = f"{inst['expiry']}_{inst['strike']}{inst['option_type']}" if inst.get("option_type") else "INDEX"
        path = Path(self.cfg.csv_data_dir) / inst["underlying"] / day.isoformat() / f"{tag}.csv"
        if not path.exists():
            return empty()
        return normalise(pd.read_csv(path).rename(columns={"timestamp": "ts"}), day)

    def expiries(self, underlying, trade_date):
        root = Path(self.cfg.csv_data_dir) / underlying
        out = set()
        for f in root.glob("*/*_*.csv"):
            out.add(date.fromisoformat(f.name.split("_")[0]))
        return sorted(out)


class ScreenProvider(Provider):
    """Prices read off his own charts, for when there is no data API. Real observed prices, but only while
    that chart was on screen, and sampled (default 1 s) so a brief wick can be missed. One bar per sample:
    seconds when the chart was not visible simply have no bar."""
    name = "screen"
    master_backed = False

    def __init__(self, cfg):
        super().__init__(cfg)
        self.step = timedelta(seconds=max(cfg.header_step_s, 1))
        self.samples = pd.DataFrame(columns=["ts", "underlying", "strike", "option_type", "price"])

    def load(self, screen: pd.DataFrame, times: list) -> None:
        price = screen.get("quote_price", screen.chart_price).fillna(screen.chart_price)
        self.samples = pd.DataFrame({"ts": times, "underlying": screen.underlying,
                                     "strike": screen.strike.fillna(0), "price": price,
                                     "option_type": screen.option_type.fillna("")}).dropna(subset=["price"])

    def expiries(self, underlying, trade_date):
        return []

    def bars(self, inst, day, probe=None):
        s = self.samples
        kind = inst.get("option_type") or ""
        s = s[(s.underlying == inst["underlying"]) & (s.option_type == kind)]
        if kind:
            s = s[s.strike == inst["strike"]]
        if s.empty:
            self.note = "that chart was never on screen"
            return empty()
        s = s.groupby("ts", as_index=False).price.median().sort_values("ts")  # same chart in two panes
        typical = s.price.rolling(11, center=True, min_periods=1).median()
        s = s[(s.price - typical).abs() <= 0.15 * typical]  # single-frame digit misreads
        price = s.groupby("ts").price.median()  # exact sample times: rounding would shift entries
        df = pd.DataFrame({"ts": price.index, "open": price.values, "high": price.values,
                           "low": price.values, "close": price.values})
        return normalise(df, day)


def _request(method: str, url: str, **kw):
    for attempt in range(5):
        resp = requests.request(method, url, timeout=30, **kw)
        if resp.status_code != 429 and resp.status_code < 500:
            return resp
        time.sleep(2 ** attempt)
    resp.raise_for_status()
    return resp


class UpstoxProvider(Provider):
    name = "upstox"
    BASE = "https://api.upstox.com"
    INDEX_KEY = {"NIFTY": "NSE_INDEX|Nifty 50", "BANKNIFTY": "NSE_INDEX|Nifty Bank", "SENSEX": "BSE_INDEX|SENSEX"}

    def __init__(self, cfg):
        super().__init__(cfg)
        self.headers = {"Accept": "application/json",
                        "Authorization": f"Bearer {get_secret('UPSTOX_ACCESS_TOKEN')}"}
        self._memo = {}

    def _get(self, path: str, **params):
        key = (path, tuple(sorted(params.items())))
        if key not in self._memo:
            time.sleep(0.1)
            resp = _request("GET", self.BASE + path, headers=self.headers, params=params)
            if resp.status_code in (401, 403) or "UDAPI1149" in resp.text:
                raise RuntimeError(f"Upstox auth/plan error {resp.status_code}: {resp.text[:300]}")
            if resp.status_code >= 400:
                self.note = f"upstox {resp.status_code}: {resp.text[:150]}"
                return None
            self._memo[key] = resp.json().get("data")
        return self._memo[key]

    def expiries(self, underlying, trade_date):
        key = self.INDEX_KEY[underlying]
        live = self._get("/v2/option/contract", instrument_key=key) or []
        dates = {str(c["expiry"])[:10] for c in live}
        dates |= {str(d)[:10] for d in (self._get("/v2/expired-instruments/expiries", instrument_key=key) or [])}
        return sorted(date.fromisoformat(d) for d in dates)

    def _contract(self, inst):
        key = self.INDEX_KEY[inst["underlying"]]
        match = lambda c: (float(c["strike_price"]) == inst["strike"] and c["instrument_type"] == inst["option_type"]
                           and str(c["expiry"])[:10] == inst["expiry"].isoformat())
        for path, expired in (("/v2/expired-instruments/option/contract", True), ("/v2/option/contract", False)):
            if expired and inst["expiry"] > datetime.now(IST).date():
                continue
            rows = self._get(path, instrument_key=key, expiry_date=inst["expiry"].isoformat()) or []
            found = next((c for c in rows if match(c)), None)
            if found:
                return found["instrument_key"], expired
        return None, False

    def fetch(self, inst, day, probe=None):
        if inst.get("option_type"):
            key, expired = self._contract(inst)
        else:
            key, expired = self.INDEX_KEY[inst["underlying"]], False
        if not key:
            self.note = "contract not found in instrument master"
            return empty()
        d, k = day.isoformat(), quote(key, safe="")
        if expired:
            data = self._get(f"/v2/expired-instruments/historical-candle/{k}/1minute/{d}/{d}")
        elif day == datetime.now(IST).date():
            data = self._get(f"/v3/historical-candle/intraday/{k}/minutes/1")
        else:
            data = self._get(f"/v3/historical-candle/{k}/minutes/1/{d}/{d}")
        candles = (data or {}).get("candles") or []
        return pd.DataFrame([c[:5] for c in candles], columns=COLUMNS)


class DhanProvider(Provider):
    """Expired options come from /charts/rollingoption, indexed by strike RELATIVE to ATM. We pull every
    offset that could hold the wanted strike and keep only rows whose returned `strike` equals it.
    The response carries no expiry date, so a series is accepted only if it matches the price seen on
    screen (probe); otherwise NO_DATA."""
    name = "dhan"
    master_backed = False
    BASE = "https://api.dhan.co/v2"
    MASTER = "https://images.dhan.co/api-data/api-scrip-master.csv"
    INDEX_ID = {"NIFTY": "13", "BANKNIFTY": "25", "SENSEX": "51"}
    FLAG = {"NIFTY": "WEEK", "BANKNIFTY": "MONTH", "SENSEX": "WEEK"}

    def __init__(self, cfg):
        super().__init__(cfg)
        self.headers = {"access-token": get_secret("DHAN_ACCESS_TOKEN"), "client-id": get_secret("DHAN_CLIENT_ID"),
                        "Content-Type": "application/json", "Accept": "application/json"}
        self._master = None

    def _post(self, path, payload):
        time.sleep(0.25)
        resp = _request("POST", self.BASE + path, headers=self.headers, data=json.dumps(payload))
        if resp.status_code in (401, 403):
            raise RuntimeError(f"Dhan auth/plan error {resp.status_code}: {resp.text[:300]}")
        if resp.status_code >= 400:
            self.note = f"dhan {resp.status_code}: {resp.text[:200]}"
            return None
        return resp.json()

    @staticmethod
    def _frame(data) -> pd.DataFrame:
        if not data or not data.get("timestamp"):
            return empty()
        cols = {k: data[k] for k in ("open", "high", "low", "close", "strike") if data.get(k)}
        ts = pd.to_datetime(data["timestamp"], unit="s", utc=True).tz_convert(IST)
        return pd.DataFrame({"ts": ts, **cols})

    def master(self):
        if self._master is None:
            path = Path(self.cfg.cache_dir) / "dhan" / f"master_{datetime.now(IST).date()}.csv"
            if not path.exists():
                resp = _request("GET", self.MASTER)
                resp.raise_for_status()
                write_csv(path, pd.read_csv(io.BytesIO(resp.content), low_memory=False))
            df = pd.read_csv(path, low_memory=False)
            df = df[df.SEM_INSTRUMENT_NAME == "OPTIDX"].copy()
            df["underlying"] = df.SEM_TRADING_SYMBOL.str.split("-").str[0]
            df["expiry"] = pd.to_datetime(df.SEM_EXPIRY_DATE).dt.date
            self._master = df
        return self._master

    def expiries(self, underlying, trade_date):
        m = self.master()
        return sorted(set(m[m.underlying == underlying].expiry))

    def _intraday(self, security_id, segment, instrument, day):
        return self._frame(self._post("/charts/intraday", {
            "securityId": str(security_id), "exchangeSegment": segment, "instrument": instrument,
            "interval": "1", "oi": False, "fromDate": day.isoformat(),
            "toDate": (day + timedelta(days=1)).isoformat()}))

    def fetch(self, inst, day, probe=None):
        underlying = inst["underlying"]
        if not inst.get("option_type"):
            return self._intraday(self.INDEX_ID[underlying], "IDX_I", "INDEX", day)
        segment = f"{EXCHANGE[underlying]}_FNO"
        if inst["expiry"] >= datetime.now(IST).date():
            m = self.master()
            hit = m[(m.underlying == underlying) & (m.expiry == inst["expiry"])
                    & (m.SEM_STRIKE_PRICE == inst["strike"]) & (m.SEM_OPTION_TYPE == inst["option_type"])]
            if hit.empty:
                self.note = "contract not found in instrument master"
                return empty()
            return self._intraday(hit.SEM_SMST_SECURITY_ID.iloc[0], segment, "OPTIDX", day)
        return self._expired(inst, day, segment, probe)

    def _expired(self, inst, day, segment, probe):
        if probe is None:
            self.note = "dhan expired series cannot be verified: no on-screen price"
            return empty()
        index = self.bars({"underlying": inst["underlying"], "option_type": ""}, day)
        if index.empty:
            return empty()
        step = STRIKE_STEP[inst["underlying"]]
        offsets = (inst["strike"] - (index.close / step).round() * step) / step
        lo, hi = max(int(offsets.min()) - 1, -10), min(int(offsets.max()) + 1, 10)
        side = "CALL" if inst["option_type"] == "CE" else "PUT"
        for code in (1, 2):
            parts = []
            for off in range(lo, hi + 1):
                body = self._post("/charts/rollingoption", {
                    "securityId": int(self.INDEX_ID[inst["underlying"]]), "exchangeSegment": segment,
                    "instrument": "OPTIDX", "expiryFlag": self.FLAG[inst["underlying"]], "expiryCode": code,
                    "strike": "ATM" if off == 0 else f"ATM{off:+d}", "drvOptionType": side,
                    "requiredData": ["open", "high", "low", "close", "strike"], "interval": 1,
                    "fromDate": day.isoformat(), "toDate": (day + timedelta(days=1)).isoformat()})
                df = self._frame(((body or {}).get("data") or {}).get(side[0].lower() + "e"))
                if not df.empty and "strike" in df:
                    parts.append(df[df.strike.round() == inst["strike"]])
            if parts:
                df = normalise(pd.concat(parts), day)
                if price_matches(df, probe[0], probe[1], self.cfg.price_check_tol_pct) == "OK":
                    return df
        self.note = "no dhan expired series matches the on-screen price"
        return empty()


def price_matches(bars: pd.DataFrame, at: datetime, price: float, tol_pct: float) -> str:
    """Is the price read off the chart inside the data bar for that minute? OK | MISMATCH | UNVERIFIED"""
    if bars.empty or price is None or pd.isna(price):
        return "UNVERIFIED"
    minute = pd.Timestamp(at).floor("min")
    near = bars[(bars.ts >= minute - pd.Timedelta(minutes=1)) & (bars.ts <= minute + pd.Timedelta(minutes=1))]
    if near.empty:
        return "UNVERIFIED"
    tol = price * tol_pct / 100
    return "OK" if near.low.min() - tol <= price <= near.high.max() + tol else "MISMATCH"


def make_provider(cfg: Config) -> Provider:
    return {"csv": CsvProvider, "upstox": UpstoxProvider, "dhan": DhanProvider,
            "screen": ScreenProvider}[cfg.data_provider](cfg)
