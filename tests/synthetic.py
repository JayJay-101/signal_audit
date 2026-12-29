"""A generated screen recording with a known clock offset and one jump, plus fake words and market CSVs.
Runs every stage except YouTube download, Whisper and the LLM.   python tests/synthetic.py OUT_DIR"""
import json
import random
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

FPS, SECONDS, JUMP_AT = 10, 420, 250
CLOCK0 = datetime(2026, 12, 28, 10, 0, 0, 400_000)  # clock at media time 0
JUMP_S = 75


def clock_at(t):
    return CLOCK0 + timedelta(seconds=t + (JUMP_S if t >= JUMP_AT else 0))


def make_video(path):
    bold = font_manager.findfont("DejaVu Sans:bold")
    big, mid = ImageFont.truetype(bold, 34), ImageFont.truetype(bold, 17)
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "854x480",
                             "-r", str(FPS), "-i", "-", "-f", "lavfi", "-i", "sine=frequency=300", "-shortest",
                             "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", str(path)],
                            stdin=subprocess.PIPE)
    cache = {}
    for n in range(SECONDS * FPS):
        text = clock_at(n / FPS).strftime("%H:%M:%S")
        if text not in cache:
            img = Image.new("RGB", (854, 480), (19, 23, 34))
            d = ImageDraw.Draw(img)
            d.text((20, 14), "NIFTY 29 Dec ₹25350 Put · NSE  O101.00 H103.50 L99.50 C101.00", font=mid, fill="white")
            d.text((20, 46), "101.00 SELL      101.50 BUY", font=mid, fill="white")
            d.text((650, 420), text, font=big, fill=(255, 230, 0))
            for x in range(40, 600, 14):
                y = 200 + int(60 * np.sin(x / 40))
                d.rectangle([x, y, x + 8, y + 40], fill=(38, 166, 154))
            cache = {text: img.tobytes()}
        proc.stdin.write(cache[text])
    proc.stdin.close()
    assert proc.wait() == 0


def make_market(root):
    random.seed(1)
    for name, base, step in (("INDEX", 25360.0, 4.0), ("2026-12-29_25350PE", 101.0, 1.5)):
        rows, price, t = [], base, datetime(2026, 12, 28, 9, 15)
        while t < datetime(2026, 12, 28, 11, 0):
            close = price + random.uniform(-step, step)
            if name != "INDEX" and datetime(2026, 12, 28, 10, 2) <= t < datetime(2026, 12, 28, 10, 12):
                close = price + 2.5
            rows.append((t.isoformat(), price, max(price, close) + step / 3, min(price, close) - step / 3, close))
            price, t = close, t + timedelta(minutes=1)
        day = root / "NIFTY" / "2026-12-28"
        day.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close"]).to_csv(day / f"{name}.csv", index=False)


def fake_words(path, video_id):
    lines = [(95.0, "abhi yahan se put buy karo stop loss 90 target 120."), (200.0, "market ko dekhte hain."),
             (330.0, "ab exit karo sab.")]
    rows = []
    for start, line in lines:
        for i, word in enumerate(line.split()):
            rows.append((video_id, word, int((start + i * 0.4) * 1000), int((start + i * 0.4 + 0.35) * 1000), 0.9))
    pd.DataFrame(rows, columns=["video_id", "word", "start_ms", "end_ms", "prob"]).to_csv(path, index=False)


def main(out: Path):
    import run
    from manifest import Manifest

    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    video = out / "stream.mp4"
    make_video(video)
    make_market(out / "market")
    cfg = {"output_dir": str(out / "output"), "work_dir": str(out / "work"), "cache_dir": str(out / "cache"),
           "media_dir": str(out / "media"), "data_provider": "csv", "csv_data_dir": str(out / "market"),
           "llm_provider": "keyword"}
    (out / "config.json").write_text(json.dumps(cfg))
    argv = ["process", "--config", str(out / "config.json"), "--video-file", str(video), "--video-id", "synthetic01",
            "--date", "2026-12-28"]
    # stand in for Whisper: pre-seed words.csv and mark the speech stage done
    args = run.parser().parse_args(argv)
    import config
    v = run.Video(config.load(args.config), args)
    fake_words(v.dir / "words.csv", "synthetic01")
    (v.dir / "speech.json").write_text(json.dumps({"speech_s": 8.0}))
    Manifest(v.dir).run("speech", v.fingerprints()["speech"], lambda: None)
    run.main(argv)
    run.main(argv)  # rerun must be fully cached
    calls = pd.read_csv(out / "output/full/calls.csv")
    run.main(["plot", "--config", str(out / "config.json"), "--call-id", calls.call_id.iloc[0]])
    run.main(["gate-sample", "--config", str(out / "config.json")])

    segments = json.loads((v.dir / "clock.json").read_text())["segments"]
    midnight = CLOCK0.replace(hour=0, minute=0, second=0, microsecond=0)
    for seg, extra in zip(segments, (0, JUMP_S)):
        true = ((CLOCK0 - midnight).total_seconds() + extra) * 1000
        print(f"offset error: measured-true = {seg['offset_ms'] - true:+.0f} ms, stated ±{seg['offset_error_ms']} ms")
    print("segments:", segments)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
