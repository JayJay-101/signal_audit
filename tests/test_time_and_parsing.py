import math
from datetime import date

import pytest

import instrument
import intent
from ocr_clock import Calibrator, offset_at, parse_clock


@pytest.mark.parametrize("text,expected", [
    ("10:08:01", 36481), ("01:05:00", 13 * 3600 + 300), ("12:00:00", 43200), ("3:30:00 PM", 15 * 3600 + 1800),
    ("IST 09.15.00", 9 * 3600 + 900), ("no clock", None), ("25:00:00", None),
])
def test_parse_clock(text, expected):
    assert parse_clock(text) == expected


def fake_reader(offset_for):
    return lambda t: math.floor((t + offset_for(t)) / 1000)


def test_offset_recovered_within_stated_error():
    true = 36_000_437
    segs = Calibrator(fake_reader(lambda t: true), frame_ms=0).calibrate(0, 600_000)
    assert len(segs) == 1
    assert abs(segs[0]["offset_ms"] - true) <= segs[0]["offset_error_ms"] <= 100


def test_jump_is_split_and_located():
    before, after = 36_000_250, 36_090_250  # stream paused 90 s at t=400s
    segs = Calibrator(fake_reader(lambda t: before if t < 400_000 else after), 0).calibrate(0, 900_000)
    assert [round(s["offset_ms"], -3) for s in segs] == [36_000_000, 36_090_000]
    assert segs[0]["end_ms"] < 400_000 <= segs[1]["start_ms"]
    assert segs[1]["start_ms"] - segs[0]["end_ms"] <= 2000
    assert offset_at(segs, 100_000)[0] == segs[0]["offset_ms"]


def test_single_misread_is_ignored():
    good = fake_reader(lambda t: 36_000_000)
    segs = Calibrator(lambda t: good(t) + 3600 if 210_000 < t < 210_200 else good(t), 0).calibrate(0, 600_000)
    assert len(segs) == 1


@pytest.mark.parametrize("text,strike,kind", [
    ("NIFTY 29 Dec ₹25350 Put · NSE O101.5 H103 L100 C102.25", 25350, "PE"),
    ("NIFTY29Dec725350Put-NSE", 25350, "PE"),  # rupee sign read as 7
    ("BANKNIFTY 29 DEC 59,500 CE NSE", 59500, "CE"),
    ("SENSEX 31 Dec ₹85000 Call · BSE", 85000, "CE"),
    ("NIFTY 50 · NSE O25000 H25010 L24990 C25005", None, ""),
])
def test_parse_header(text, strike, kind):
    got = instrument.parse_header(text)
    assert (got["strike"], got["option_type"]) == (strike, kind)


def test_out_of_scope_header():
    for text in ("GOLD 5 Feb FUT · MCX", "FINNIFTY 27 Jan 26000 Call · NSE", "BTCUSD"):
        assert instrument.parse_header(text)["underlying"] == ""


def test_expiry_comes_from_master_list():
    master = [date(2026, 12, 29), date(2027, 1, 5)]
    assert instrument.expiry_from_master(29, 12, date(2026, 12, 22), master) == date(2026, 12, 29)
    assert instrument.expiry_from_master(5, 1, date(2026, 12, 30), master) == date(2027, 1, 5)
    assert instrument.expiry_from_master(30, 12, date(2026, 12, 22), master) is None


def test_phrase_end_is_the_quoted_words():
    utt = {"start_ms": 0, "end_ms": 5000, "words": [("abhi", 0, 300), ("buy", 400, 700), ("karo,", 800, 1100),
                                                    ("dekhte", 3000, 3500)]}
    assert intent.phrase_times(utt, "buy karo") == (400, 1100, True)
    assert intent.phrase_times(utt, "not said") == (0, 5000, False)


def test_repeat_calls_merge_until_exit():
    def call(ms, kind, **kw):
        return {"call_id": f"v-{ms}", "media_end_ms": ms, "intent": kind, "underlying": "NIFTY", "strike": 25350,
                "option_type": "PE", "side": "BUY", **kw}
    calls = [call(0, "ENTRY_BUY"), call(20_000, "ENTRY_BUY", sl_price=90), call(60_000, "EXIT"),
             call(80_000, "ENTRY_BUY")]
    assert [(c["media_end_ms"], c["intent"]) for c in intent.merge_repeats(calls, 180)] == [
        (0, "ENTRY_BUY"), (20_000, "SL_SET"), (60_000, "EXIT"), (80_000, "ENTRY_BUY")]


def test_llm_reply_is_parsed_timed_and_cached(monkeypatch):
    import json

    import pandas as pd

    import config

    words = pd.DataFrame([{"word": w, "start_ms": i * 300, "end_ms": i * 300 + 250}
                          for i, w in enumerate("yahan put buy karo dosto".split())])
    seen = []

    def fake(cfg, prompt):
        seen.append(prompt)
        item = {"utterance_id": 0, "quote": "buy karo", "intent": "ENTRY_BUY", "strike": 0, "side": "BUY",
                "option_type": "PE", "underlying": "", "confidence": 0.9}
        return json.dumps({"calls": [item, {**item, "intent": "COMMENTARY"}]})

    monkeypatch.setattr(intent, "_anthropic", fake)
    calls, raw = intent.extract(config.Config(), words, pd.DataFrame(), {})
    assert [(c["intent"], c["media_end_ms"]) for c in calls] == [("ENTRY_BUY", 1150)]
    again, _ = intent.extract(config.Config(), words, pd.DataFrame(), raw)
    assert again == calls and len(seen) == 1


@pytest.mark.parametrize("rate", ["30000/1001", "25", "30"])
def test_frame_sampler_does_not_drift(tmp_path, rate):
    """Brightness encodes the frame's own time in tenths of a second (mod 200)."""
    import subprocess

    from ocr_clock import iter_frames

    video = str(tmp_path / "ramp.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=black:s=64x64:r={rate}:d=600",
                    "-vf", "format=yuv420p,geq=lum='16+mod(floor(T*10)\\,200)':cb=128:cr=128",
                    "-qp", "0", "-preset", "ultrafast", video], check=True)
    frames = list(iter_frames(video, 0, 600_000, 1.0, 64, 64))
    assert len(frames) == 600
    for t, img in frames[7::37]:
        tenths = img[..., 0].mean() * 219 / 255
        off = (tenths - t / 100 + 100) % 200 - 100
        assert abs(off) <= 2.5, (t, off)


def test_local_model_request_and_truncation_guard(monkeypatch):
    import config

    sent = {}

    class Resp:
        status_code = 200

        def __init__(self, reason):
            self.reason = reason

        def json(self):
            return {"done_reason": self.reason, "message": {"content": '{"calls": []}'}}

    def fake(url, json=None, **kw):
        sent.update(url=url, **json)
        return Resp(fake.reason)

    monkeypatch.setattr(intent.requests, "post", fake)
    cfg = config.Config(llm_provider="ollama", llm_model="qwen3:14b")
    fake.reason = "stop"
    assert intent._ollama(cfg, "hi") == '{"calls": []}'
    assert sent["url"].endswith("/api/chat") and sent["options"]["num_ctx"] == 16384 and "properties" in sent["format"]
    fake.reason = "length"
    with pytest.raises(RuntimeError):
        intent._ollama(cfg, "hi")


def test_grab_survives_ffmpeg_abort_on_clipped_av1(tmp_path):
    import subprocess

    from ocr_clock import grab

    full, part = str(tmp_path / "full.mp4"), str(tmp_path / "part.mp4")
    made = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=640x360:r=25:d=60",
                           "-c:v", "libsvtav1", "-g", "125", full], capture_output=True)
    if made.returncode:
        pytest.skip("no AV1 encoder")
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "12.3", "-t", "20", "-i", full, "-c", "copy", part], check=True)
    assert grab(part, 0).shape == (360, 640, 3)


@pytest.mark.parametrize("width,height", [(854, 480), (1280, 720)])
def test_header_detection_skips_the_ticker_strip(tmp_path, width, height):
    """Mock of a real layout: banner, big clock, price ticker, then the small chart header."""
    import subprocess

    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    import ocr_clock

    img = Image.new("RGB", (1280, 720), "white")
    d = ImageDraw.Draw(img)
    font = lambda size: ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    d.text((10, 45), "09:17:33", font=font(40), fill="black")
    d.text((60, 140), "NIFTY 50 25,328.25 -2.10    SENSEX 82,468.69 -0.13%    GOLDM 05 Feb 1,24,579.00",
           font=font(14), fill="black")
    d.text((60, 205), "NIFTY 50 · 1 · NSE  O25,338.65 H25,338.65 L25,320.95 C25,329.65 -9.70", font=font(15),
           fill="black")
    d.text((60, 228), "TRENDKHATAR 10  25,344.53", font=font(13), fill="black")
    img.resize((width, height), Image.LANCZOS).save(tmp_path / "f.png")
    video = str(tmp_path / "v.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-loop", "1", "-i", str(tmp_path / "f.png"), "-t", "6", "-r", "5",
                    "-pix_fmt", "yuv420p", video], check=True)

    boxes = ocr_clock.detect_crops(video, 0, 6000, instrument.is_chart_header, 2)
    text = " ".join(t for t, _ in ocr_clock.ocr(ocr_clock.crop(ocr_clock.grab(video, 3000), boxes["header"])))
    got = instrument.parse_header(text)
    assert got["underlying"] == "NIFTY" and got["chart_price"] == 25329.65 and "SENSEX" not in text
    assert ocr_clock.read_clock(video, boxes["clock"], 3000) == 9 * 3600 + 17 * 60 + 33


def _screen(*panes, ms=10_000):
    import pandas as pd

    return pd.DataFrame([{"media_ms": ms, "underlying": "NIFTY", "expiry_day": 29, "expiry_month": 12,
                          "strike": k, "option_type": t, "chart_price": price} for k, t, price in panes])


def test_speech_picks_between_call_and_put_charts():
    screen = _screen((25350, "CE", 80.25), (25350, "CE", 80.25), (25350, "PE", 28.75))
    put = instrument.resolve({"media_end_ms": 12_000, "spoken_option_type": "PE"}, screen)
    assert (put["option_type"], put["chart_price"], put["strike"]) == ("PE", 28.75, 25350)
    unsaid = instrument.resolve({"media_end_ms": 12_000}, screen)
    assert unsaid["option_type"] == "" and "option_type_ambiguous" in unsaid["instrument_flags"]


def test_charts_shown_after_the_phrase_are_not_used():
    got = instrument.resolve({"media_end_ms": 1_000}, _screen((25350, "CE", 80), ms=30_000))
    assert got["instrument_source"] == "none"


def test_three_side_by_side_charts_are_read_separately(tmp_path):
    import subprocess

    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    import ocr_clock

    img = Image.new("RGB", (1280, 720), "white")
    d = ImageDraw.Draw(img)
    font = lambda size: ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    d.text((10, 45), "09:47:33", font=font(40), fill="black")
    for x, kind, price in ((45, "Call", "80.25"), (465, "Call", "80.25"), (850, "Put", "28.75")):
        d.text((x, 140), f"NIFTY 29 Dec ₹25350 {kind} · NSE", font=font(14), fill="black")
        d.text((x, 158), f"O81.00 H82.00 L79.00 C{price}", font=font(12), fill="black")
    img.save(tmp_path / "f.png")
    video = str(tmp_path / "v.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-loop", "1", "-i", str(tmp_path / "f.png"), "-t", "6", "-r", "5",
                    "-pix_fmt", "yuv420p", video], check=True)

    boxes = ocr_clock.detect_crops(video, 0, 6000, instrument.is_chart_header, 2)
    screen = instrument.screen_timeline([(0, ocr_clock.grab(video, 3000))], boxes["header"])
    assert list(screen.option_type) == ["CE", "CE", "PE"] and list(screen.strike) == [25350] * 3
    assert list(screen.chart_price) == [80.25, 80.25, 28.75]


def test_one_tall_strip_serves_both_layouts():
    box = lambda text, x, y: (text, (x, y, x + 200, y + 20))
    ticker = box("NIFTY 50 25,328.25 -2.10", 60, 10)
    gold = box("GOLDM 05 Feb 1,24,579.00", 500, 10)
    header = box("NIFTY 50 · 1 · NSE O25,338.65 H25,338.65 L25,320.95 C25,329.65", 60, 90)
    panes = instrument.parse_panes([ticker, gold, header], 1280)
    assert [(p["underlying"], p["chart_price"]) for p in panes] == [("NIFTY", 25329.65)]
    assert instrument.parse_panes([ticker, gold], 1280)[0]["underlying"] == ""


def test_spread_is_not_a_price_and_one_misread_expiry_is_outvoted():
    assert instrument.parse_header("NIFTY 29 Dec 25350 Put · NSE O1.00 C28.80 +1.70")["chart_price"] == 28.8
    assert instrument.parse_header("NIFTY 29 Dec 25350 Put · NSE C28.75 0.10 BUY")["chart_price"] == 28.75
    quote = [("28.80", (10, 0, 60, 15)), ("0.10", (70, 8, 90, 20)), ("SELL", (15, 18, 55, 30)), ("121", (200, 0, 230, 15))]
    assert instrument.quote_price(quote) == 28.8
    import pandas as pd

    frames = [_screen((25350, "PE", 28.75), ms=ms) for ms in (1000, 2000, 3000)]
    frames[2].loc[0, "expiry_day"] = 20
    got = instrument.resolve({"media_end_ms": 3500}, pd.concat(frames, ignore_index=True))
    assert got["expiry_day"] == 29


def test_whisper_gets_samples_not_a_path(tmp_path, monkeypatch):
    import subprocess

    import numpy as np

    import config
    import fetch
    import speech

    wav = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=3", str(tmp_path / "s.m4a")], check=True)
    fetch.extract_wav(str(tmp_path / "s.m4a"), wav, 1.0, 2.0)

    class Fake:
        def transcribe(self, audio, **kw):
            assert isinstance(audio, np.ndarray) and audio.dtype == np.float32 and abs(len(audio) - 32000) < 800
            info = type("I", (), {"duration_after_vad": 2.0, "duration": 2.0})
            return [], info

    monkeypatch.setattr(speech, "_model", lambda cfg: Fake())
    words, info = speech.transcribe(config.Config(), str(wav), "v", 0)
    assert words.empty and info["speech_s"] == 2.0


def test_repeated_exit_closes_once_and_sell_of_a_held_option_is_an_exit():
    from datetime import datetime, timedelta
    from types import SimpleNamespace

    import config
    import run

    video, positions = SimpleNamespace(cfg=config.Config()), []
    t0 = datetime(2026, 12, 29, 9, 23, tzinfo=config.IST)

    def say(minute, kind, side=""):
        call = {"intent": kind, "side": side, "underlying": "NIFTY", "strike": 25350, "option_type": "PE",
                "instrument_flags": ""}
        run.Video.attach(video, positions, call, t0 + timedelta(minutes=minute))
        return call

    say(0, "ENTRY_BUY", "BUY")
    assert "sell_read_as_exit" in say(1, "ENTRY_SELL", "SELL")["instrument_flags"]
    say(4, "ENTRY_BUY", "BUY")
    for minute in (6, 7, 8):
        say(minute, "EXIT")
    assert [p["exit_time"].minute for p in positions] == [24, 29]


def test_one_trade_at_a_time_and_no_short_selling():
    from datetime import datetime, timedelta
    from types import SimpleNamespace

    import config
    import run

    video, positions = SimpleNamespace(cfg=config.Config()), []
    t0 = datetime(2026, 12, 29, 9, 23, tzinfo=config.IST)

    def say(minute, kind, side, option):
        call = {"intent": kind, "side": side, "underlying": "NIFTY", "strike": 25350, "option_type": option,
                "instrument_flags": ""}
        run.Video.attach(video, positions, call, t0 + timedelta(minutes=minute))
        return call["instrument_flags"]

    say(0, "ENTRY_BUY", "BUY", "PE")
    assert "repeat_of_open_trade" in say(1, "ENTRY_BUY", "BUY", "PE")
    assert "sell_ignored_buy_only" in say(2, "ENTRY_SELL", "SELL", "CE")
    say(5, "ENTRY_BUY", "BUY", "CE")
    assert [(p["option_type"], p["exit_time"] and p["exit_time"].minute) for p in positions] == [("PE", 28), ("CE", None)]


def test_model_output_is_tidied():
    base = {"spoken_strike": 25350, "level_basis": "unknown"}
    out = intent.tidy([{**base, "intent": "ENTRY_BUY", "entry_price": 25350}, {**base, "intent": "SL_SET"},
                       {**base, "intent": "TARGET_SET", "target_price": 0}, {**base, "intent": "EXIT"}])
    assert [(c["intent"], c.get("entry_price", 0)) for c in out] == [("ENTRY_BUY", 0), ("EXIT", 0)]


def test_colab_model_reply_is_cleaned_and_bad_intents_retried(monkeypatch):
    import sys
    import types

    import config

    replies = ['sorry, no', '```json\n{"calls": [{"utterance_id": "3", "intent": "ENTRY_BUY", "quote": "buy put", '
               '"strike": null, "option_type": "PUT", "entry_price": "72"}]}\n```']
    ai = types.SimpleNamespace(generate_text=lambda prompt, model_name: replies.pop(0))
    monkeypatch.setitem(sys.modules, "google", types.SimpleNamespace(colab=types.SimpleNamespace(ai=ai)))
    monkeypatch.setitem(sys.modules, "google.colab", types.SimpleNamespace(ai=ai))
    monkeypatch.setattr(intent.time, "sleep", lambda s: None)
    got = intent.parse_reply(intent._colab(config.Config(llm_provider="colab"), "x"))[0]
    assert (got["utterance_id"], got["entry_price"], got["strike"], got["option_type"]) == (3, 72.0, 0, "")
    assert not replies


def test_cached_reader_reuses_unchanged_text_and_catches_a_one_digit_change():
    import cv2
    import numpy as np
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    from ocr_clock import CachedReader

    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 15)

    def frame(price, noise=0):
        img = Image.new("RGB", (900, 90), "white")
        d = ImageDraw.Draw(img)
        d.text((20, 15), "NIFTY 29 Dec 25350 Put · NSE", font=font, fill="black")
        d.text((20, 45), f"C{price} +1.70", font=font, fill="black")
        a = np.array(img)[:, :, ::-1].astype(int)
        a += np.random.default_rng(noise).integers(-6, 7, a.shape)  # compression noise
        return np.clip(a, 0, 255).astype(np.uint8)

    read = CachedReader()
    text = lambda img: " ".join(t for t, _ in read(img))
    assert "28.75" in text(frame("28.75"))
    before = read.reads
    assert "28.75" in text(frame("28.75", noise=1)) and read.reads == before
    assert "28.76" in text(frame("28.76", noise=2))
    assert "28.16" in text(frame("28.16", noise=3))


def test_screen_stage_resumes_after_an_interruption(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd

    import config
    import run

    (tmp_path / "crops.json").write_text('{"header": [0, 0, 1, 1]}')
    frame = np.zeros((8, 8, 3), np.uint8)
    starts, stop_at = [], [700]

    def frames(path, start, end, step, w, h):
        starts.append(start)
        for t in range(start, end, 1000):
            if t // 1000 == stop_at[0]:
                raise KeyboardInterrupt("disconnected")
            yield t, frame

    monkeypatch.setattr(run.ocr_clock, "iter_frames", frames)
    monkeypatch.setattr(run.ocr_clock, "CachedReader", FakeReader)
    monkeypatch.setattr(run.fetch, "probe_media", lambda p: {"width": 8, "height": 8})
    video = SimpleNamespace(cfg=config.Config(), dir=tmp_path, start_ms=0, end_ms=1_000_000,
                            media=lambda: {"video": "v"}, fingerprints=lambda: {"screen": "abc"})
    with pytest.raises(KeyboardInterrupt):
        run.Video.do_screen(video)
    stop_at[0] = -1
    run.Video.do_screen(video)
    assert starts == [0, 600_000]
    got = pd.read_csv(tmp_path / "screen.csv")
    assert list(got.media_ms) == list(range(0, 1_000_000, 1000))
    assert not list(tmp_path.glob("screen.partial*"))


class FakeReader:
    reads = reused = 0

    def __call__(self, img):
        return []


def test_without_prefilter_every_line_is_classified():
    utts = [{"id": i, "text": "range 95 85 ka hai" if i % 3 else "buy karo"} for i in range(130)]
    classified = lambda **kw: sorted(i for _, ids in intent.chunks(utts, core=60, **kw) for i in ids)
    assert classified(prefilter=False) == list(range(130))
    assert len(classified()) == 44


def test_requests_run_in_parallel_and_saved_replies_survive_a_failure(monkeypatch):
    import json
    import threading

    import config

    gate = threading.Barrier(3, timeout=5)  # only passes if three requests are in flight together
    calls = []

    def fake(cfg, prompt):
        calls.append(prompt)
        gate.wait()
        if prompt == "c" and calls.count("c") == 1:
            raise RuntimeError("limit")
        return json.dumps({"calls": [prompt]})

    monkeypatch.setattr(intent, "_anthropic", fake)
    saved = {}
    with pytest.raises(RuntimeError):
        intent._ask(config.Config(), ["a", "b", "c"], {}, save=saved.update)
    assert len(saved) == 2
    gate = threading.Barrier(1)
    replies, _ = intent._ask(config.Config(), ["a", "b", "c"], saved)
    assert replies == [["a"], ["b"], ["c"]] and len(calls) == 4
