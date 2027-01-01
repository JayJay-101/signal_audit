"""Pipeline orchestrator. Stages: fetch > speech > clock > screen > intent > instrument > score > report."""
from __future__ import annotations

import argparse
import dataclasses as dc
import shutil
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import pandas as pd

import config
import fetch
import instrument
import intent
import marketdata
import ocr_clock
import report
import score
import speech
import zones
from config import EXCHANGE, IST
from manifest import Manifest, fingerprint, read_json, write_csv, write_json

STAGES = ["fetch", "speech", "clock", "screen", "intent", "instrument", "score"]
SCORING_VERSION = 6  # bump when call linking or scoring logic changes


class Video:
    def __init__(self, cfg, args):
        self.cfg, self.args = cfg, args
        if args.video_file:
            if not args.date:
                raise SystemExit("--date YYYY-MM-DD is required with --video-file")
            self.meta = fetch.local_meta(args.video_file, args.video_id, args.title, args.date, args.url or "")
        else:
            self.meta = None
            if args.video_id:  # reuse stored metadata (offline rescoring)
                hits = list(Path(cfg.work_dir).glob(f"{args.video_id}/*/meta.json"))
                self.meta = read_json(hits[0]) if hits else None
            self.meta = self.meta or fetch.video_info(cfg, args.url)
            if args.date:
                self.meta["trade_date"] = args.date
        self.vid = self.meta["video_id"]
        sliced = args.duration_min is not None
        self.scope = f"slice_{int(args.start_min)}_{int(args.duration_min)}" if sliced else "full"
        self.start_ms = int(args.start_min * 60_000) if sliced else 0
        length = self.meta["duration_s"]
        end = self.start_ms / 1000 + args.duration_min * 60 if sliced else length
        self.end_ms = int(min(end, length) * 1000)
        self.dir = Path(cfg.work_dir) / self.vid / self.scope
        self.dir.mkdir(parents=True, exist_ok=True)
        self.trade_date = date.fromisoformat(self.meta["trade_date"])
        self.man = Manifest(self.dir)
        write_json(self.dir / "meta.json", self.meta)

    # ---------------- media ----------------
    def media(self) -> dict:
        if self.args.video_file:
            return {"audio": self.args.video_file, "video": self.args.video_file}
        stored = read_json(self.dir / "media.json", {})
        if stored and all(Path(p).exists() for p in stored.values()):
            return stored
        paths = fetch.download(self.cfg, self.meta["url"], self.vid)
        write_json(self.dir / "media.json", paths)
        return paths

    # ---------------- stages ----------------
    def do_fetch(self):
        self.media()

    def do_speech(self):
        wav = Path(self.cfg.media_dir) / self.vid / f"{self.scope}.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        fetch.extract_wav(self.media()["audio"], wav, self.start_ms / 1000, (self.end_ms - self.start_ms) / 1000)
        words, info = speech.transcribe(self.cfg, str(wav), self.vid, self.start_ms)
        write_json(self.dir / "speech.json", info)
        write_csv(self.dir / "words.csv", words)
        wav.unlink()

    def crops(self, video_path: str) -> dict:
        found = dict(self.cfg.crops)
        if not {"clock", "header"} <= set(found):
            auto = ocr_clock.detect_crops(video_path, self.start_ms, self.end_ms, instrument.is_chart_header)
            found = {**auto, **found}
        missing = {"clock", "header"} - set(found)
        if missing:
            raise RuntimeError(f"could not locate {sorted(missing)} on screen; run `probe` and set cfg.crops")
        img = ocr_clock.grab(video_path, (self.start_ms + self.end_ms) // 2)
        h, w = img.shape[:2]
        for name, (x, y, bw, bh) in found.items():
            cv2.rectangle(img, (int(x * w), int(y * h)), (int((x + bw) * w), int((y + bh) * h)), (0, 0, 255), 2)
            cv2.putText(img, name, (int(x * w), max(int(y * h) - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255), 1)
        cv2.imwrite(str(self.dir / "layout.png"), img)
        write_json(self.dir / "crops.json", found)
        return found

    def do_clock(self):
        video = self.media()["video"]
        boxes = self.crops(video)
        frame_ms = 1000 / fetch.probe_media(video)["fps"]
        cal = ocr_clock.Calibrator(lambda t: ocr_clock.read_clock(video, boxes["clock"], t), frame_ms)
        segments = cal.calibrate(self.start_ms, self.end_ms, self.cfg.clock_dense_s,
                                 self.cfg.clock_dense_step_s, self.cfg.clock_periodic_s)
        if not segments:
            raise RuntimeError("no consistent clock readings; check layout.png and video resolution")
        readable = sum(v is not None for v in cal.cache.values()) / len(cal.cache)
        write_json(self.dir / "clock.json", {"segments": segments, "read_rate": round(readable, 3)})

    def do_screen(self):
        video = self.media()["video"]
        boxes = read_json(self.dir / "crops.json")
        # progress is checkpointed every 300 frames, so a disconnect resumes instead of starting over
        partial = self.dir / f"screen.partial-{self.fingerprints()['screen']}.csv"
        old = pd.read_csv(partial) if partial.exists() else pd.DataFrame()
        start = self.start_ms
        if len(old):
            start = int(old.media_ms.max()) + int(self.cfg.header_step_s * 1000)
            print(f"  screen: resuming at video minute {start / 60000:.1f}")
        join = lambda new: pd.concat([old, new], ignore_index=True) if len(old) else new
        if start < self.end_ms:
            media = fetch.probe_media(video)
            frames = ocr_clock.iter_frames(video, start, self.end_ms, self.cfg.header_step_s,
                                           media["width"], media["height"])
            old = join(instrument.screen_timeline(frames, boxes["header"],
                                                  save=lambda new: write_csv(partial, join(new))))
        write_csv(self.dir / "screen.csv", old)
        partial.unlink(missing_ok=True)

    def segments(self):
        if not hasattr(self, "_segments"):
            self._segments = read_json(self.dir / "clock.json")["segments"]
        return self._segments

    def ist(self, media_ms: int) -> datetime:
        offset, _, _ = ocr_clock.offset_at(self.segments(), media_ms)
        midnight = datetime.combine(self.trade_date, datetime.min.time(), IST)
        return midnight + timedelta(milliseconds=media_ms + offset)

    def screen(self) -> pd.DataFrame:
        return pd.read_csv(self.dir / "screen.csv")

    def do_intent(self):
        words = pd.read_csv(self.dir / "words.csv", keep_default_na=False)
        cached = read_json(self.dir / "llm_raw.json", {})
        calls, raw = intent.extract(self.cfg, words, self.screen(), cached,
                                    save=lambda replies: write_json(self.dir / "llm_raw.json", {**cached, **replies}))
        write_json(self.dir / "llm_raw.json", raw)
        write_json(self.dir / "intents.json", calls)

    def do_instrument(self):
        provider = marketdata.make_provider(self.cfg)
        screen, calls, expiries = self.screen(), [], {}
        for c in read_json(self.dir / "intents.json"):
            c["call_id"] = base = intent.call_id(self.vid, c)
            n = 1
            while any(c["call_id"] == other["call_id"] for other in calls):
                n += 1
                c["call_id"] = f"{base}-{n}"
            c.update(instrument.resolve(c, screen))
            flags = [f for f in c["instrument_flags"].split(";") if f]
            c["expiry"] = ""
            u = c["underlying"]
            if u and c["option_type"] and c["expiry_day"]:
                if u not in expiries:
                    expiries[u] = provider.expiries(u, self.trade_date)
                e = instrument.expiry_from_master(c["expiry_day"], c["expiry_month"], self.trade_date, expiries[u])
                if not e and (not provider.master_backed or not expiries[u]):
                    # no past expiries available (Dhan, or no market data at all): take the screen's date
                    e = date(self.trade_date.year, c["expiry_month"], c["expiry_day"])
                    e = e if e >= self.trade_date else e.replace(year=e.year + 1)
                    if (e - self.trade_date).days > 60:  # an index option this far out is a misread
                        e = None
                        flags.append("expiry_misread")
                    else:
                        flags.append("expiry_from_screen_only")
                if e:
                    c["expiry"] = e.isoformat()
                else:
                    flags.append("expiry_not_in_master")
            elif c["option_type"]:
                flags.append("expiry_unknown")
            c["instrument_flags"] = ";".join(flags)
            calls.append(c)
        write_json(self.dir / "resolved.json", intent.merge_repeats(calls, self.cfg.merge_window_s))

    def in_session(self, c: dict, when: datetime):
        u = c["underlying"]
        expiry = date.fromisoformat(c["expiry"]) if c["expiry"] else None
        hours = config.session(self.trade_date, EXCHANGE[u], expiry) if u else None
        return hours if hours and hours[0] <= when < hours[1] else None

    def do_score(self):
        cfg = self.cfg
        calls = read_json(self.dir / "resolved.json")
        segments = self.segments()
        rows, positions = [], []
        for c in calls:
            when = self.ist(c["media_end_ms"])
            _, error_ms, uncertain = ocr_clock.offset_at(segments, c["media_end_ms"])
            flags = [f for f in c["instrument_flags"].split(";") if f]
            if uncertain:
                flags.append("clock_uncertain")
            if c.get("confidence", 0) < cfg.review_confidence:
                flags.append("low_confidence")
            if not c.get("quote_matched", True):
                flags.append("quote_not_matched")
            if not c["underlying"]:
                flags.append("out_of_scope_or_unknown_instrument")
            elif not self.in_session(c, when):
                flags.append("outside_session")
            level = lambda price, points: price if price else (f"{points}pts" if points else None)
            url = f"{self.meta['url']}&t={max(c['media_start_ms'] // 1000 - 5, 0)}s" if self.meta["url"] else ""
            rows.append({
                "call_id": c["call_id"], "video_id": self.vid, "media_start_ms": c["media_start_ms"],
                "media_end_ms": c["media_end_ms"], "call_time_ist": when.isoformat(timespec="milliseconds"),
                "url_with_timestamp": url, "raw_text": c["raw_text"], "intent": c["intent"],
                "underlying": c["underlying"], "expiry": c["expiry"], "strike": c["strike"],
                "option_type": c["option_type"], "side": c.get("side", ""),
                "quoted_entry": c.get("entry_price") or None,
                "quoted_sl": level(c.get("sl_price"), c.get("sl_points")),
                "quoted_target": level(c.get("target_price"), c.get("target_points")),
                "instrument_source": c["instrument_source"], "confidence": c.get("confidence"),
                "review_flag": ";".join(flags), "offset_error_ms": error_ms})
            if self.in_session(c, when):
                self.attach(positions, c, when)
                if "sell_read_as_exit" in c["instrument_flags"]:
                    rows[-1]["review_flag"] = ";".join(filter(None, [rows[-1]["review_flag"], "sell_read_as_exit"]))
                for name in ("sell_ignored_buy_only", "repeat_of_open_trade"):
                    if name in c["instrument_flags"]:
                        rows[-1]["review_flag"] = ";".join(filter(None, [rows[-1]["review_flag"], name]))

        results, path = self.score_positions(positions)
        mismatched = {r["call_id"] for r in results if r["price_check"] == "MISMATCH"}
        for row in rows:
            if row["call_id"] in mismatched:
                row["review_flag"] = ";".join(filter(None, [row["review_flag"], "price_mismatch"]))
        write_csv(self.dir / "calls.csv", report.ordered(pd.DataFrame(rows), report.CALLS))
        write_csv(self.dir / "results.csv", report.ordered(pd.DataFrame(results), report.RESULTS))
        write_csv(self.dir / "path.csv", report.ordered(pd.DataFrame(path), report.PATH))

    def attach(self, positions: list, c: dict, when: datetime):
        """Entries open a position; management calls attach to the latest matching open one."""
        level = lambda price, points: ({"price": price, "basis": basis(price)} if price else
                                       {"points": points, "basis": c.get("level_basis")} if points else None)
        basis = lambda v: "index" if c["option_type"] and (c.get("level_basis") == "index" or v > 5000) else "premium"
        horizon = timedelta(minutes=self.cfg.max_hold_min)
        still_open = lambda p: p["exit_time"] is None and when - p["call_time"] <= horizon
        if c["intent"] == "ENTRY_SELL":
            # "sell" on an option he is still holding closes it; it is not a new short
            held = [p for p in positions if still_open(p) and p["side"] == "BUY"
                    and all(p["call"][k] == c[k] for k in ("underlying", "strike", "option_type"))]
            if held:
                for p in held:
                    p["exit_time"] = when
                c["instrument_flags"] = ";".join(filter(None, [c.get("instrument_flags"), "sell_read_as_exit"]))
                return
        flag = lambda name: c.__setitem__("instrument_flags",
                                          ";".join(filter(None, [c.get("instrument_flags"), name])))
        if c["intent"] in intent.ENTRY_INTENTS:
            side = c.get("side") or ("SELL" if c["intent"] == "ENTRY_SELL" else "BUY")
            if side == "SELL" and not self.cfg.writes_options:
                flag("sell_ignored_buy_only")
                return
            cond = None
            if c["intent"] == "CONDITIONAL" and c.get("condition_level"):
                cond = {"level": c["condition_level"], "basis": basis(c["condition_level"]),
                        "direction": c.get("condition_direction") or ("above" if side == "BUY" else "below")}
            if self.cfg.one_position:
                for p in filter(still_open, positions):
                    known = bool(c["option_type"])
                    same = all(not known or p["call"][k] == c[k] for k in ("underlying", "strike", "option_type"))
                    recent = when - p["call_time"] <= timedelta(seconds=self.cfg.merge_window_s)
                    same_box = bool(cond and p["condition"]
                                    and abs(cond["level"] - p["condition"]["level"]) <= 0.05 * cond["level"])
                    if same and (same_box or (known and recent and (not p["condition"] or cond))):  # said again: keep the first, adopt levels
                        for kind, spec in (("sl", level(c.get("sl_price"), c.get("sl_points"))),
                                           ("target", level(c.get("target_price"), c.get("target_points")))):
                            if spec:
                                p["updates"].append({"time": when, "kind": kind, **spec})
                        flag("repeat_of_open_trade")
                        return
                    if known:
                        p["exit_time"] = when
                        p["closed_by"] = "new_entry"
            positions.append({"call": c, "call_time": when, "side": side, "option_type": c["option_type"],
                              "condition": cond,
                              # an index-level entry cannot be filled on the premium series
                              "quoted_entry": c.get("entry_price") if c.get("entry_price")
                              and basis(c["entry_price"]) == "premium" else None,
                              "sl": level(c.get("sl_price"), c.get("sl_points")),
                              "target": level(c.get("target_price"), c.get("target_points")),
                              "updates": [], "exit_time": None, "partial_times": []})
            return
        def matches(p):
            e = p["call"]
            return (still_open(p)
                    and c["underlying"] == e["underlying"]
                    and c.get("spoken_strike") in (0, None, e["strike"])
                    and c.get("spoken_option_type") in ("", None, e["option_type"]))

        if c["intent"] == "EXIT":  # closes everything he holds there, so a repeated "exit" changes nothing
            for p in filter(matches, positions):
                p["exit_time"] = when
            return
        p = next((p for p in reversed(positions) if matches(p)), None)
        if p is None:
            return
        if c["intent"] == "BOOK_PARTIAL":
            p["partial_times"].append(when.isoformat())
        elif c["intent"] in ("SL_SET", "SL_TRAIL"):
            spec = {"to_cost": True} if c.get("sl_to_cost") else level(c.get("sl_price"), c.get("sl_points"))
            if spec:
                p["updates"].append({"time": when, "kind": "sl", **spec})
        elif c["intent"] == "TARGET_SET":
            spec = level(c.get("target_price"), c.get("target_points"))
            if spec:
                p["updates"].append({"time": when, "kind": "target", **spec})

    def score_positions(self, positions: list):
        provider = marketdata.make_provider(self.cfg)
        results, path = [], []
        cfg = self.cfg
        if provider.name == "screen":
            screen = self.screen()
            provider.load(screen, pd.Series([self.ist(int(t)) for t in screen.media_ms]))
            cfg = dc.replace(cfg, max_gap_min=1.0)  # any unseen minute could hide a stop-loss hit
        for p in positions:
            c = p["call"]
            u = c["underlying"]
            inst = {"underlying": u, "option_type": c["option_type"], "strike": c["strike"],
                    "expiry": date.fromisoformat(c["expiry"]) if c["expiry"] else None}
            index_bars = provider.bars({"underlying": u, "option_type": ""}, self.trade_date)
            probe = None
            if c.get("chart_price") and c.get("chart_price_ms") is not None:
                probe = (self.ist(int(c["chart_price_ms"])), c["chart_price"])
            provider.note = ""
            if "option_type_ambiguous" in c["instrument_flags"]:
                bars, provider.note = marketdata.empty(), "call or put not known"
            elif not inst["option_type"]:
                bars = index_bars  # he called the index itself
            elif inst["expiry"] and inst["strike"]:
                bars = provider.bars(inst, self.trade_date, probe)
            else:
                bars, provider.note = marketdata.empty(), "strike or expiry unknown"
            check = marketdata.price_matches(bars, *probe, self.cfg.price_check_tol_pct) if probe else "UNVERIFIED"
            hours = config.session(self.trade_date, EXCHANGE[u], inst["expiry"])
            if provider.name == "screen":
                check = "UNVERIFIED"  # it would only be compared with itself
            for res in score.score_call(p, bars, index_bars, hours, cfg, provider.step):
                if provider.name == "screen" and "data_gap" in res["flags"]:
                    res.update(outcome="NO_DATA", exit_reason="CHART_LEFT_SCREEN",
                               **{k: None for k in ("pnl_points", "pnl_pct", "exit_price", "exit_time")})
                if p.get("closed_by") and res["exit_reason"] == "HIS_EXIT":
                    res["exit_reason"] = "CLOSED_BY_NEXT_ENTRY"
                res.update(call_id=c["call_id"], data_source=provider.name,
                           bar_interval="1m" if provider.step == timedelta(minutes=1) else f"{provider.step.seconds}s",
                           price_check=check, data_note=provider.note,
                           partial_booked_at=";".join(p["partial_times"]))
                for key in ("entry_time", "exit_time", "sl_hit_time"):
                    res[key] = res[key].isoformat() if res[key] else None
                results.append(res)
            if not bars.empty:
                window = bars[(bars.ts >= p["call_time"] - timedelta(minutes=5))
                              & (bars.ts <= p["call_time"] + timedelta(minutes=self.cfg.max_hold_min + 5))]
                path += [{"call_id": c["call_id"], "timestamp_ist": r.ts.isoformat(), "open": r.open,
                          "high": r.high, "low": r.low, "close": r.close} for r in window.itertuples()]
        return results, path

    # ---------------- driver ----------------
    def fingerprints(self) -> dict:
        c, fps = self.cfg, {}
        inputs = {
            "fetch": [c.video_height, self.args.video_file],
            "speech": [self.start_ms, self.end_ms, c.whisper_model, c.whisper_beam, c.vad_min_silence_ms],
            "clock": [c.crops, c.clock_dense_s, c.clock_dense_step_s, c.clock_periodic_s],
            "screen": [c.header_step_s],
            "intent": [c.llm_provider, c.llm_model, c.llm_num_ctx, c.llm_think, c.llm_prefilter, intent.system_prompt(c)],
            "instrument": [c.data_provider, c.merge_window_s],
            "score": [SCORING_VERSION, self.meta["trade_date"], c.reaction_delay_s, c.slippage_points, c.slippage_pct,
                      c.max_hold_min, c.max_gap_min, c.breakeven_pct, c.default_sl_pct, c.default_target_pct,
                      c.price_check_tol_pct, c.review_confidence, c.one_position, c.writes_options, config.SESSIONS, sorted(config.HOLIDAYS)],
        }
        upstream = {"fetch": [], "speech": [], "clock": [], "screen": ["clock"],
                    "intent": ["speech", "screen"], "instrument": ["intent"], "score": ["instrument"]}
        for name in STAGES:
            fps[name] = fingerprint(inputs[name], [fps[u] for u in upstream[name]])
        return fps

    def process(self):
        fps = self.fingerprints()
        media_stages = ("speech", "clock", "screen")
        pending_media = [s for s in media_stages if not self.man.done(s, fps[s])
                         or self.args.force in (s, "all")]
        error = ""
        try:
            for name in STAGES:
                if name == "fetch" and not pending_media:
                    continue
                self.man.run(name, fps[name], getattr(self, f"do_{name}"), self.args.force in (name, "all"))
                if name == "screen" and self.cfg.delete_media:
                    shutil.rmtree(Path(self.cfg.media_dir) / self.vid, ignore_errors=True)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.write_video_row(error)
            report.build(self.cfg, self.scope)
        report.runtimes(self.cfg, self.vid, self.scope)

    def write_video_row(self, error: str):
        clock = read_json(self.dir / "clock.json", {})
        segs = clock.get("segments", [])
        write_json(self.dir / "video.json", {
            "video_id": self.vid, "url": self.meta["url"], "title": self.meta["title"],
            "trade_date": self.meta["trade_date"], "duration_s": self.meta["duration_s"],
            "speech_s": read_json(self.dir / "speech.json", {}).get("speech_s"),
            "offset_s": segs[0]["offset_ms"] / 1000 if segs else None,
            "offset_error_ms": max((s["offset_error_ms"] for s in segs), default=None),
            "segments": len(segs), "status": "failed" if error else "done", "error": error,
            "processed_s": (self.end_ms - self.start_ms) / 1000,
            "clock_read_rate": clock.get("read_rate"), "market_open_day": config.is_trading_day(self.trade_date)})


def score_zones(cfg, args):
    """Trade the buy zones drawn on screen. Needs a finished `process` run for the same video and slice."""
    v = Video(cfg, args)
    for need in ("clock.json", "screen.csv", "crops.json"):
        if not (v.dir / need).exists():
            raise SystemExit(f"run `process` first: {need} is missing in {v.dir}")
    events_path = v.dir / "zones.csv"
    debug = v.dir / "zones_debug"
    if not events_path.exists() or args.force == "all":
        video = v.media()["video"]
        media = fetch.probe_media(video)
        debug.mkdir(exist_ok=True)
        frames = ocr_clock.iter_frames(video, v.start_ms, v.end_ms, 5.0, media["width"], media["height"])
        write_csv(events_path, zones.timeline(frames, read_json(v.dir / "crops.json")["header"], debug))
    events = pd.read_csv(events_path)
    if "last_seen_ms" not in events:
        raise SystemExit("zones.csv is from an older version: rerun with --force all")
    trade_zones(cfg, v, events)


def trade_zones(cfg, v, events: pd.DataFrame):
    provider = marketdata.ScreenProvider(cfg)
    screen = v.screen()
    provider.load(screen, pd.Series([v.ist(int(t)) for t in screen.media_ms]))
    strict = dc.replace(cfg, max_gap_min=1.0)
    rows, taken = [], []  # taken = (entry, exit) of trades already open
    for n, z in enumerate(events.itertuples()):
        later = events.iloc[n + 1:]
        later = later[(later.underlying == z.underlying) & (later.strike == z.strike)
                      & (later.option_type == z.option_type)]
        when = v.ist(int(z.media_ms))
        valid_until = v.ist(int(z.last_seen_ms)) + timedelta(seconds=60)
        if len(later):  # redrawn: the old levels stop counting
            valid_until = min(valid_until, v.ist(int(later.media_ms.iloc[0])))
        inst = {"underlying": z.underlying, "strike": int(z.strike), "option_type": z.option_type, "expiry": None}
        bars = provider.bars(inst, v.trade_date)
        hours = config.session(v.trade_date, EXCHANGE[z.underlying], v.trade_date)
        before = bars[(bars.ts <= when) & (bars.ts >= when - timedelta(seconds=30))] if len(bars) else bars
        row = {"video_time": f"{z.media_ms // 60000}:{z.media_ms // 1000 % 60:02d}", "time_ist": when.strftime("%H:%M:%S"),
               "strike": int(z.strike), "type": z.option_type, "zone_top": z.top, "zone_bottom": z.bottom,
               "stop": z.stop, "target": z.target}
        if not hours or not hours[0] <= when < hours[1]:
            rows.append({**row, "outcome": "OUTSIDE_SESSION"})
        elif not len(before):
            rows.append({**row, "outcome": "NO_DATA"})
        elif before.close.iloc[-1] < z.bottom:
            rows.append({**row, "outcome": "SKIPPED_PRICE_BELOW_ZONE"})
        else:
            trades = zones.trade_zone(z._asdict(), bars, when, valid_until, hours, strict, provider.step)
            for number, res in enumerate(trades, 1):
                entry = res["entry_time"]
                if entry and any(a <= entry < b for a, b in taken):
                    res.update(outcome="SKIPPED_TRADE_OPEN", exit_reason=None, entry_price=None, exit_price=None,
                               pnl_points=None, mfe_points=None, mae_points=None)
                elif entry and res["outcome"] != "NO_DATA" and res["exit_time"]:
                    taken.append((entry, res["exit_time"]))
                rows.append({**row, "entry_no": number,
                             "entered": entry.strftime("%H:%M:%S") if entry else None,
                             **{k: res[k] for k in ("outcome", "exit_reason", "entry_price", "exit_price",
                                                    "pnl_points", "mfe_points", "mae_points")}})
    table = pd.DataFrame(rows)
    out = Path(cfg.output_dir) / v.scope
    write_csv(out / f"zone_results_{v.vid}.csv", table)  # one file per video
    print(table.to_string(index=False) if len(table) else "no zones found")
    done = table[table.outcome.isin(report.DECIDED)] if len(table) else table
    if len(done):
        for label, part in (("first entry per box", done[done.entry_no == 1]), ("with re-entries", done)):
            print(f"{label}: {len(part)} trades, profitable {(part.pnl_points > 0).sum()}, "
                  f"target hit {(part.outcome == 'HIT').sum()}, total points {part.pnl_points.sum():.2f}")
    print(f"saved {out / f'zone_results_{v.vid}.csv'}; check the marked frames in {v.dir / 'zones_debug'}")


def probe(cfg, args):
    """Show what OCR sees on real frames, per resolution, before trusting any crop."""
    out = Path(cfg.work_dir) / "probe"
    shutil.rmtree(out, ignore_errors=True)  # never show images from an earlier run
    out.mkdir(parents=True)
    start = args.start_min * 60
    sources = {}
    if args.video_file:
        sources["file"] = (args.video_file, start * 1000)
    else:
        info = fetch.video_info(cfg, args.url)
        minutes = (info["duration_s"] or 0) / 60
        print(f"{info['title']!r}: {minutes:.0f} min, status {info['live_status']}, date {info['trade_date']}")
        if info["live_status"] in ("is_live", "is_upcoming", "post_live"):
            raise SystemExit("this stream is still live or YouTube is still processing it: try again later")
        if start + 20 > (info["duration_s"] or 0):
            raise SystemExit(f"--start-min {args.start_min:g} is past the end of this {minutes:.0f}-minute video")
        for h in (360, 480, 720):
            paths = fetch.download(cfg, args.url, info["video_id"], h, (start, start + 20))
            sources[str(h)] = (paths["video"], 0)
    for label, (path, base) in sources.items():
        img = ocr_clock.grab(path, base + 10_000)
        if img is None:
            size = Path(path).stat().st_size
            print(f"\n== {label}: no picture in the downloaded clip ({Path(path).name}, {size} bytes)")
            continue
        cv2.imwrite(str(out / f"frame_{label}.png"), img)
        boxes = {**ocr_clock.detect_crops(path, int(base), int(base) + 20_000, instrument.is_chart_header, 4), **cfg.crops}
        print(f"\n== {label}: {img.shape[1]}x{img.shape[0]} crops={boxes}")
        h, w = img.shape[:2]
        marked = img.copy()
        for x, y, bw, bh in boxes.values():
            cv2.rectangle(marked, (int(x * w), int(y * h)), (int((x + bw) * w), int((y + bh) * h)), (0, 0, 255), 2)
        cv2.imwrite(str(out / f"frame_{label}.png"), marked)
        if missing := {"clock", "header"} - set(boxes):
            print(f"  NOT FOUND: {sorted(missing)}")
        for name, box in boxes.items():
            part = ocr_clock.crop(img, box)
            cv2.imwrite(str(out / f"{name}_{label}.png"), part)
            if name == "clock":
                text = " ".join(t for t, _ in ocr_clock.ocr(part))
                print(f"  clock: {text!r} -> {ocr_clock.parse_clock(text)}")
                continue
            for i, pane in enumerate(instrument.parse_panes(ocr_clock.ocr(part, side=1920), part.shape[1])):
                print(f"  chart {i}: {pane}")
    print(f"\nimages in {out}")


def check_data(cfg, args):
    """One real fetch with your credentials, to verify the adapter before a full run."""
    provider = marketdata.make_provider(cfg)
    day = date.fromisoformat(args.date)
    index = provider.bars({"underlying": args.underlying, "option_type": ""}, day)
    print(f"index bars: {len(index)}\n{index.head(3)}\n{provider.note}")
    upcoming = [e for e in provider.expiries(args.underlying, day) if e >= day]
    print("expiries on/after date:", upcoming[:5])
    if args.strike:
        inst = {"underlying": args.underlying, "strike": args.strike, "option_type": args.option_type,
                "expiry": date.fromisoformat(args.expiry)}
        probe_at = None
        if args.seen_price:
            probe_at = (datetime.fromisoformat(f"{args.date}T{args.seen_time}+05:30"), args.seen_price)
        bars = provider.bars(inst, day, probe_at)
        print(f"option bars: {len(bars)}\n{bars.head(3)}\n{provider.note}")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["process", "zones", "probe", "check-data", "list-streams", "gate-sample",
                                        "gate-eval", "plot", "report"])
    ap.add_argument("--config")
    ap.add_argument("--url")
    ap.add_argument("--video-file")
    ap.add_argument("--video-id")
    ap.add_argument("--title")
    ap.add_argument("--date")
    ap.add_argument("--start-min", type=float, default=0)
    ap.add_argument("--duration-min", type=float)
    ap.add_argument("--force", choices=STAGES + ["all"])
    ap.add_argument("--scope", default="full", help="full or slice_<start>_<minutes> (for report/gate/plot)")
    ap.add_argument("--call-id")
    ap.add_argument("--view", default="executable")
    ap.add_argument("--channel-url")
    ap.add_argument("--underlying", default="NIFTY")
    ap.add_argument("--strike", type=int)
    ap.add_argument("--option-type", default="CE")
    ap.add_argument("--expiry")
    ap.add_argument("--seen-price", type=float)
    ap.add_argument("--seen-time", default="10:00:00")
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = config.load(args.config)
    if args.command == "process":
        Video(cfg, args).process()
    elif args.command == "zones":
        score_zones(cfg, args)
    elif args.command == "probe":
        probe(cfg, args)
    elif args.command == "check-data":
        check_data(cfg, args)
    elif args.command == "list-streams":
        for v in fetch.list_completed_streams(cfg, args.channel_url, cfg.batch_count):
            print(v["trade_date"], v["video_id"], f"{(v['duration_s'] or 0) / 60:.0f}m", v["title"])
    elif args.command == "gate-sample":
        print(report.gate_sample(cfg, args.scope))
    elif args.command == "gate-eval":
        report.gate_eval(cfg, args.scope)
    elif args.command == "plot":
        print(report.plot_call(cfg, args.call_id, args.scope, args.view, show="google.colab" in sys.modules))
    elif args.command == "report":
        report.build(cfg, args.scope)


if __name__ == "__main__":
    main()
