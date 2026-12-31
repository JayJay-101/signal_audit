"""Adapter logic against faked HTTP. This checks OUR stitching/selection, not the vendors' real responses."""
import json
from datetime import date, datetime

import pandas as pd

import config
import marketdata

DAY = date(2026, 12, 1)
EPOCH = int(datetime(2026, 12, 1, 10, 0, tzinfo=config.IST).timestamp())


class Resp:
    status_code, text = 200, ""

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


def test_dhan_stitches_one_actual_strike_and_needs_price_match(monkeypatch, tmp_path):
    spots = [25360, 25410]  # ATM moves from 25350 to 25400, so strike 25350 goes ATM -> ATM-1

    def fake(method, url, data=None, **kw):
        body = json.loads(data)
        ts = [EPOCH, EPOCH + 60]
        if url.endswith("/charts/intraday"):
            return Resp({"timestamp": ts, "open": spots, "high": spots, "low": spots, "close": spots})
        off = 0 if body["strike"] == "ATM" else int(body["strike"][3:])
        strikes = [round(s / 50) * 50 + off * 50 for s in spots]
        base = 100 if body["expiryCode"] == 2 else 500  # only the second expiry matches the chart
        prices = [base + (25350 - k) / 10 for k in strikes]
        series = {"timestamp": ts, "open": prices, "high": prices, "low": prices, "close": prices, "strike": strikes}
        return Resp({"data": {"ce": series}})

    monkeypatch.setattr(marketdata, "_request", fake)
    monkeypatch.setattr(marketdata.time, "sleep", lambda s: None)
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", "x")
    monkeypatch.setenv("DHAN_CLIENT_ID", "y")
    provider = marketdata.DhanProvider(config.Config(cache_dir=str(tmp_path)))
    inst = {"underlying": "NIFTY", "expiry": DAY, "strike": 25350, "option_type": "CE"}
    assert provider.bars(inst, DAY, None).empty  # nothing to verify against
    bars = provider.bars(inst, DAY, (datetime(2026, 12, 1, 10, 0, tzinfo=config.IST), 100.0))
    assert list(bars.close) == [100.0, 100.0] and len(bars) == 2


def test_upstox_resolves_expired_contract(monkeypatch, tmp_path):
    def fake(method, url, params=None, **kw):
        if url.endswith("/expired-instruments/option/contract"):
            return Resp({"data": [{"strike_price": 25350, "instrument_type": "PE", "expiry": "2026-12-01",
                                   "instrument_key": "NSE_FO|1|01-12-2026"}]})
        assert "expired-instruments/historical-candle/NSE_FO%7C1%7C01-12-2026/1minute/2026-12-01" in url
        return Resp({"data": {"candles": [["2026-12-01T10:01:00+05:30", 2, 3, 1, 2, 0, 0],
                                          ["2026-12-01T10:00:00+05:30", 1, 2, 1, 2, 0, 0]]}})

    monkeypatch.setattr(marketdata, "_request", fake)
    monkeypatch.setattr(marketdata.time, "sleep", lambda s: None)
    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", "x")
    provider = marketdata.UpstoxProvider(config.Config(cache_dir=str(tmp_path)))
    bars = provider.bars({"underlying": "NIFTY", "expiry": DAY, "strike": 25350, "option_type": "PE"}, DAY)
    assert list(bars.open) == [1, 2] and bars.ts.iloc[0] == pd.Timestamp("2026-12-01 10:00+05:30")


def test_price_cross_check():
    bars = pd.DataFrame({"ts": [pd.Timestamp("2026-12-01 10:00+05:30")], "open": [100], "high": [104],
                         "low": [99], "close": [101]})
    at = datetime(2026, 12, 1, 10, 0, 30, tzinfo=config.IST)
    assert marketdata.price_matches(bars, at, 102, 2) == "OK"
    assert marketdata.price_matches(bars, at, 150, 2) == "MISMATCH"
    assert marketdata.price_matches(bars.iloc[:0], at, 102, 2) == "UNVERIFIED"


def test_screen_prices_become_bars_and_unseen_minutes_stay_missing():
    ts = list(pd.date_range("2026-12-01 10:00", periods=180, freq="s", tz="Asia/Kolkata"))
    price = [100.0 + (i % 60) / 10 for i in range(180)]
    price[30] = 900.0  # one misread digit
    kind = ["CE"] * 60 + ["CE"] * 10 + ["PE"] * 50 + ["CE"] * 60  # call chart mostly gone in minute 2
    screen = pd.DataFrame({"underlying": "NIFTY", "strike": 25350, "option_type": kind, "chart_price": price})
    provider = marketdata.make_provider(config.Config(data_provider="screen"))
    provider.load(screen, pd.Series(ts))
    bars = provider.bars({"underlying": "NIFTY", "strike": 25350, "option_type": "CE"}, DAY)
    assert len(bars) == 129 and bars.high.max() == 105.9 and bars.open.iloc[0] == 100.0  # 70 CE + 60 - 1 spike
    assert provider.step == pd.Timedelta(seconds=1)
