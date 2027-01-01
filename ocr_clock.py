"""Frame access, OCR, crop detection and clock calibration.

The clock shows whole seconds, so a reading s at frame time t means
    offset = clock - media_time  lies in  [1000*s - t - frame, 1000*s + 1000 - t)
Intersecting many such intervals gives the offset and an honest error bound. Audio/video sync and
any delay between the streamer's clock and his voice are NOT included in that bound.
"""
from __future__ import annotations

import re
import subprocess

import cv2
import numpy as np

CLOCK_RE = re.compile(r"(?<!\d)([0-2]?\d)\s*[:.]\s*([0-5]\d)\s*[:.]\s*([0-5]\d)(?!\d)\s*([AP]\.?M\.?)?", re.I)
_ENGINES: dict = {}


def _engine(side: int = 960):
    if side not in _ENGINES:
        import logging
        from rapidocr import RapidOCR
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        # the default scales the short side UP to 736 px, which makes wide header strips very slow
        _ENGINES[side] = RapidOCR(params={"Det.limit_type": "max", "Det.limit_side_len": side})
        # set after construction (it resets the level): "detection result is empty" is normal with no chart up
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    return _ENGINES[side]


def ocr(img, side: int = 960) -> list[tuple[str, tuple[int, int, int, int]]]:
    """[(text, (x0, y0, x1, y1))] in reading order."""
    out = _engine(side)(img, use_det=True, use_cls=True, use_rec=True)  # flags are sticky in rapidocr
    if out is None or out.txts is None:
        return []
    items = []
    for text, box in zip(out.txts, out.boxes):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        items.append((text, (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))))
    return sorted(items, key=lambda it: (it[1][1] // 12, it[1][0]))


def grab(video_path: str, t_ms: float):
    proc = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(t_ms, 0) / 1000:.3f}", "-i", video_path,
                           "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                          capture_output=True)
    # ffmpeg 6.1 can abort (assertion) AFTER writing a good frame on clipped AV1 files: judge by the output
    img = cv2.imdecode(np.frombuffer(proc.stdout, np.uint8), cv2.IMREAD_COLOR) if proc.stdout else None
    if img is None and proc.returncode:
        print(f"warning: no frame at {t_ms / 1000:.1f}s: {proc.stderr.decode(errors='replace')[:200]}")
    return img


class CachedReader:
    """OCR for a sequence of similar frames. Finding text boxes is cheap; recognising them is ~85% of the
    cost, so a box is re-read only when its pixels change. Same output shape as ocr()."""
    CHANGED_PIXELS = 0.004  # share of a box's pixels that must differ; one digit is several percent

    def __init__(self, side: int = 1920):
        self.side, self.previous, self.reads, self.reused = side, [], 0, 0

    def __call__(self, img):
        engine = _engine(self.side)
        found = engine(img, use_det=True, use_cls=False, use_rec=False)
        current, items = [], []
        for box in (found.boxes if found is not None and found.boxes is not None else []):
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            rect = (max(int(min(xs)), 0), max(int(min(ys)), 0), int(max(xs)), int(max(ys)))
            text = None
            for old_rect, patch, old_text in self.previous:
                if max(abs(a - b) for a, b in zip(rect, old_rect)) <= 3:
                    # compare over the OLD rectangle, so 1-2 px detector jitter is not seen as a change
                    now = img[old_rect[1]:old_rect[3], old_rect[0]:old_rect[2]]
                    if now.shape == patch.shape and np.mean(cv2.absdiff(now, patch).max(axis=2) > 60) < self.CHANGED_PIXELS:
                        rect, text, keep = old_rect, old_text, patch
                        self.reused += 1
                        break
            if text is None:
                keep = img[rect[1]:rect[3], rect[0]:rect[2]].copy()
                if not keep.size:
                    continue
                out = engine(keep, use_det=False, use_cls=False, use_rec=True)
                sure = out is not None and out.txts and out.scores[0] >= 0.5
                text = out.txts[0] if sure else ""
                self.reads += 1
            current.append((rect, keep, text))
            if text:
                items.append((text, rect))
        self.previous = current
        return sorted(items, key=lambda it: (it[1][1] // 12, it[1][0]))


def iter_frames(video_path: str, start_ms: int, end_ms: int, step_s: float, width: int, height: int):
    """(media_ms, frame) every step_s from a single decode pass. Frames live in memory only.
    fps=30 first keeps n*step_s equal to media time; picking by grid slot cannot accumulate drift."""
    pick = f"fps=30,select='isnan(prev_selected_t)+gt(floor(t/{step_s}+0.001),floor(prev_selected_t/{step_s}+0.001))'"
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{start_ms / 1000:.3f}",
                             "-t", f"{(end_ms - start_ms) / 1000:.3f}", "-i", video_path, "-an", "-vf", pick,
                             "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                            stdout=subprocess.PIPE)
    size, n = width * height * 3, 0
    try:
        while len(raw := proc.stdout.read(size)) == size and start_ms + n * step_s * 1000 < end_ms:
            yield start_ms + int(n * step_s * 1000), np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            n += 1
    finally:
        proc.kill()
        proc.stdout.close()
        proc.wait()
    if n == 0:
        raise RuntimeError(f"ffmpeg decoded no frames from {video_path}")


def crop(img, box, min_height: int = 48):
    """box = [x, y, w, h] fractions. Small crops are upscaled for OCR."""
    h, w = img.shape[:2]
    x0, y0 = int(box[0] * w), int(box[1] * h)
    part = img[y0:y0 + max(int(box[3] * h), 1), x0:x0 + max(int(box[2] * w), 1)]
    if part.shape[0] < min_height * 2:
        scale = min_height * 2 / part.shape[0]
        part = cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(part, 10, 10, 10, 10, cv2.BORDER_REPLICATE)


def parse_clock(text: str) -> int | None:
    """Seconds since midnight IST. 12-hour clocks: hours below 8 are read as afternoon."""
    m = CLOCK_RE.search(text)
    if not m:
        return None
    h, mi, s, ampm = int(m[1]), int(m[2]), int(m[3]), (m[4] or "").upper()
    if h > 23:
        return None
    if ampm.startswith("P") and h < 12:
        h += 12
    elif ampm.startswith("A") and h == 12:
        h = 0
    elif not ampm and h < 8:
        h += 12
    return h * 3600 + mi * 60 + s


def read_clock(video_path: str, box, t_ms: float) -> int | None:
    img = grab(video_path, t_ms)
    if img is None:
        return None
    part = crop(img, box)
    fast = _engine()(part, use_det=False, use_cls=False, use_rec=True)  # recognition only: one line of text
    value = parse_clock(" ".join(fast.txts)) if fast is not None and fast.txts else None
    return value if value is not None else parse_clock(" ".join(t for t, _ in ocr(part)))


def same_line(items, anchor) -> str:
    """Text of the boxes on the anchor's line, from the anchor rightwards."""
    ax0, ay0, _, ay1 = anchor
    row = sorted((b, t) for t, b in items
                 if abs((b[1] + b[3]) - (ay0 + ay1)) <= (ay1 - ay0) and b[0] >= ax0 - 2)
    return " ".join(t for _, t in row)


def detect_crops(video_path: str, start_ms: int, end_ms: int, header_match, samples: int = 8) -> dict:
    """Find the burned-in clock (largest HH:MM:SS text) and the chart header on real frames."""
    clock, header = [], []
    for t in np.linspace(start_ms + 500, end_ms - 2000, samples):
        img = grab(video_path, t)
        if img is None:
            continue
        # chart header text is tiny: enlarge the frame for this search
        scale = max(1920 / img.shape[1], 1)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
        items = ocr(img, side=1920)
        for text, (x0, y0, x1, y1) in items:
            if parse_clock(text) is not None:
                clock.append((y1 - y0, [x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h]))
            row = same_line(items, (x0, y0, x1, y1))
            if header_match(row):
                line = y1 - y0
                # full width (charts can sit side by side), header row plus the SELL/BUY boxes below it,
                # very little above (ticker strips live there)
                header.append((max(y0 - line * 0.6, 0) / h, min(y0 + line * 5.5, h) / h))
    found = {}
    if clock:
        x, y, bw, bh = max(clock, key=lambda c: c[0])[1]
        found["clock"] = [round(v, 4) for v in (max(x - bw * 0.15, 0), max(y - bh * 0.25, 0), bw * 1.3, bh * 1.5)]
    if header:
        # union of every layout seen (index view and option view put headers at different heights)
        top = min(a for a, _ in header)
        found["header"] = [0.0, round(top, 4), 1.0, round(min(max(b for _, b in header) - top, 0.25), 4)]
    return found


class Calibrator:
    CLUSTER_MS = (0, 230, 470, 710, 930)
    MIN_CONFIRM = 3

    def __init__(self, reader, frame_ms: float):
        self.reader, self.frame_ms, self.cache = reader, frame_ms, {}

    def sample(self, t: float):
        t = int(round(t))
        if t not in self.cache:
            s = self.reader(t)
            self.cache[t] = None if s is None else (1000 * s - t - self.frame_ms, 1000 * s + 1000 - t)
        return self.cache[t]

    @staticmethod
    def _meet(a, b):
        lo, hi = max(a[0], b[0]), min(a[1], b[1])
        return (lo, hi) if lo < hi else None

    def _group(self, samples):
        """Time-ordered samples -> runs of mutually consistent offsets. Lone misreads are dropped."""
        segments, pending = [], []
        for t, iv in samples:
            if segments:
                joined = self._meet(segments[-1]["iv"], iv)
                if joined:
                    segments[-1].update(iv=joined, end=t, n=segments[-1]["n"] + 1)
                    pending = []
                    continue
            meet = iv
            for _, other in pending:
                meet = meet and self._meet(meet, other)
            if not meet:
                pending, meet = [], iv
            pending.append((t, iv))
            if len(pending) >= self.MIN_CONFIRM:
                segments.append({"start": pending[0][0], "end": t, "iv": meet, "n": len(pending)})
                pending = []
        return segments

    def calibrate(self, start_ms: int, end_ms: int, dense_s=60.0, dense_step_s=1.13, periodic_s=150.0) -> list[dict]:
        t = start_ms
        while t < end_ms and self.sample(t) is None:
            t += 30_000
        if t >= end_ms:
            raise RuntimeError("clock never readable: check the clock crop / video resolution")
        first = t
        points = [first + i * dense_step_s * 1000 for i in range(int(dense_s / dense_step_s) + 1)]
        base = first + dense_s * 1000
        while base < end_ms - 1000:
            base += periodic_s * 1000
            points += [min(base, end_ms - 1500) + d for d in self.CLUSTER_MS]
        points += [end_ms - 1500 + d for d in self.CLUSTER_MS]
        for p in points:
            if start_ms <= p < end_ms:
                self.sample(p)

        segments = self._group(self._ordered())
        # locate jumps: bisect between the last sample of one segment and the first of the next
        for a, b in zip(segments, segments[1:]):
            lo, hi = a["end"], b["start"]
            while hi - lo > 2000:
                mid = (lo + hi) // 2
                iv = self.sample(mid)
                if iv and self._meet(a["iv"], iv):
                    lo = mid
                elif iv and self._meet(b["iv"], iv):
                    hi = mid
                else:
                    break
        segments = self._group(self._ordered())
        # refine: sample densely across one predicted second change in each segment
        for seg in segments:
            if seg["iv"][1] - seg["iv"][0] <= 150:
                continue
            mid = sum(seg["iv"]) / 2
            edge = seg["start"] + (-(seg["start"] + mid)) % 1000 + 1000
            for step in range(-6, 7):
                p = edge + step * 90
                if seg["start"] <= p <= seg["end"]:
                    self.sample(p)
        segments = self._group(self._ordered())
        return [{"start_ms": int(s["start"]), "end_ms": int(s["end"]),
                 "offset_ms": int(round(sum(s["iv"]) / 2)),
                 "offset_error_ms": int(round((s["iv"][1] - s["iv"][0]) / 2)), "samples": s["n"]}
                for s in segments]

    def _ordered(self):
        return sorted((t, iv) for t, iv in self.cache.items() if iv)


def offset_at(segments: list[dict], media_ms: float) -> tuple[int, int, bool]:
    """(offset_ms, error_ms, uncertain). uncertain = inside a jump gap or far outside calibration."""
    if not segments:
        raise ValueError("no clock segments")
    for s in segments:
        if s["start_ms"] <= media_ms <= s["end_ms"]:
            return s["offset_ms"], s["offset_error_ms"], False
    nearest = min(segments, key=lambda s: min(abs(media_ms - s["start_ms"]), abs(media_ms - s["end_ms"])))
    gap = min(abs(media_ms - nearest["start_ms"]), abs(media_ms - nearest["end_ms"]))
    between = segments[0]["start_ms"] < media_ms < segments[-1]["end_ms"]
    return nearest["offset_ms"], nearest["offset_error_ms"], between or gap > 180_000
