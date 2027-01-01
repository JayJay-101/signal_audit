"""Buy zones drawn on his charts (light teal box, purple border), read from the frames.

Scored separately from spoken calls. A zone becomes a trade only when the price comes into it AFTER the box
has been visible on screen (he can draw or move boxes later, so earlier touches never count). Stop = the first
horizontal black line below the box; target = the first level label above it. Nothing missing is invented.
"""
from __future__ import annotations

import math
import re

import cv2
import numpy as np
import pandas as pd

import instrument
import ocr_clock
import score

AXIS_RE = re.compile(r"\d{1,4}\.\d\d")
LEVEL_RE = re.compile(r"(?:BASE\s*:?\s*)?(\d{2,4})", re.I)  # "81" and "BASE: 81"
CONFIRM = 2       # consecutive samples before a box counts as shown
SAME_PCT = 3.0    # edges within this are the same box


def find_boxes(img) -> list[tuple[int, int, int, int]]:
    """[(x0, top, x1, bottom)] pixel rectangles of filled zones with purple top and bottom edges."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    fill = ((h >= 80) & (h <= 100) & (s >= 22) & (s <= 90) & (v > 140)).astype(np.uint8)
    purple = (h >= 130) & (h <= 162) & (s >= 55) & (v > 100)
    # close gaps left by candles and lines drawn over the box
    fill = cv2.morphologyEx(fill, cv2.MORPH_CLOSE, np.ones((7, 25), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(fill)
    scale = img.shape[1] / 1280
    boxes = []
    for x, y, w, ht, area in stats[1:count]:
        if w < 70 * scale or ht < 12 * scale:
            continue
        first = max(y - 8, 0)
        rows = purple[first: y + ht + 8, x: x + w]
        edges = np.where(rows.mean(axis=1) > 0.3)[0]
        if not len(edges) or edges[-1] - edges[0] < 12 * scale:
            continue  # needs both a top and a bottom border
        top, bottom = int(edges[0]) + first, int(edges[-1]) + first
        inside = fill[top:bottom, x:x + w]  # candles above the box can inflate the component: judge the box
        columns = np.where(rows[edges].any(axis=0))[0]
        if inside.mean() < 0.4:
            continue
        # the shading must stop at the edges; if it carries on, a line is hiding the real border
        left, right = x + columns[0], x + columns[-1] + 1
        outside = (fill[max(top - 14, 0):max(top - 6, 0), left:right], fill[bottom + 6:bottom + 14, left:right])
        if any(strip.size and strip.mean() > 0.5 for strip in outside):
            continue
        boxes.append((int(x + columns[0]), top, int(x + columns[-1] + 1), bottom))
    return sorted(boxes)


def fit_axis(points: list[tuple[float, float]]):
    """points = [(y, price)] from the axis labels. TradingView axes are linear or logarithmic: take the model
    most labels agree on. Returns price(y) or None."""
    best = None
    for forward, back in ((math.log, math.exp), (float, float)):
        values = [(y, forward(p)) for y, p in points if p > 0]
        for i, (y1, v1) in enumerate(values):
            for y2, v2 in values[i + 1:]:
                if abs(y2 - y1) < 20 or (v2 - v1) / (y2 - y1) >= 0:  # price must fall going down
                    continue
                slope = (v2 - v1) / (y2 - y1)
                inliers = [(y, v) for y, v in values if abs((v - v1) / slope + y1 - y) <= 3]
                if len(inliers) >= 4 and (best is None or len(inliers) > best[0]):
                    a, b = np.polyfit([y for y, _ in inliers], [v for _, v in inliers], 1)
                    best = (len(inliers), lambda y, a=a, b=b, back=back: back(a * y + b))
    return best[1] if best else None


def axis_columns(items, width) -> list[tuple[float, list]]:
    """[(left x, [(y, price)])] one per price axis on screen: a column of decimal labels."""
    labels = sorted(((r[0], (r[1] + r[3]) / 2, float(t.strip())) for t, r in items if AXIS_RE.fullmatch(t.strip())))
    columns = []
    for x, y, value in labels:
        if columns and x - columns[-1][0] <= 0.03 * width:
            columns[-1][1].append((y, value))
        else:
            columns.append((x, [(y, value)]))
    return [c for c in columns if len(c[1]) >= 4]


def axis_of(box, items, width):
    """The first price axis to the right of where the box starts (the box can run under its own axis)."""
    for left, points in axis_columns(items, width):
        if left > box[0] + 0.05 * width:
            price = fit_axis(points)
            if price:
                return price, left
    return None, None


def black_line_below(img, box) -> int | None:
    """y of the first near-black horizontal line under the box, spanning most of its width."""
    x0, _, x1, bottom = box
    dark = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[:, x0:x1] < 60).mean(axis=1)
    reach = bottom + int(0.2 * img.shape[0])
    rows = np.where(dark[bottom + 3:reach] > 0.75)[0]
    return int(rows[0]) + bottom + 3 if len(rows) else None


def read_zones(img, items) -> list[dict]:
    """Zones of one frame in prices. items = OCR boxes of the frame."""
    out = []
    for box in find_boxes(img):
        price, axis_x = axis_of(box, items, img.shape[1])
        if price is None:
            continue
        x0, top_y, x1, bottom_y = box
        box = (x0, top_y, int(min(x1, axis_x)), bottom_y)
        x1 = box[2]
        top, bottom = price(top_y), price(bottom_y)
        line = black_line_below(img, box)
        levels = [float(m[1]) for t, r in items
                  if (m := LEVEL_RE.fullmatch(t.strip())) and x0 - 40 <= r[0] < axis_x and float(m[1]) > top * 1.01]
        out.append({"box": box, "top": round(top, 2), "bottom": round(bottom, 2),
                    "stop": round(price(line), 2) if line else None, "target": min(levels) if levels else None})
    return out


def pane_of(x: float, panes: list[dict]) -> dict | None:
    left = [p for p in panes if p.get("left") is not None and p["left"] <= x + 0.02]
    return max(left, key=lambda p: p["left"]) if left else None


def same_zone(a: dict, b: dict) -> bool:
    return all(abs(a[k] - b[k]) <= SAME_PCT / 100 * b[k] for k in ("top", "bottom"))


class Tracker:
    """Turns per-frame sightings into 'a new zone is now showing' events, one per instrument and box."""

    def __init__(self):
        self.shown, self.pending, self.live = {}, {}, {}

    def update(self, t: int, sightings: list[tuple[tuple, dict]]) -> list[dict]:
        events, seen = [], {}
        for key, zone in sightings:
            if key not in seen:  # the same chart can be open in two panes
                seen[key] = dict(zone)
            elif zone["target"] and same_zone(zone, seen[key]):  # keep the nearest level either pane shows
                seen[key]["target"] = min(filter(None, (seen[key]["target"], zone["target"])))
        for key, zone in seen.items():
            if key in self.shown and same_zone(zone, self.shown[key]):
                self.live[key]["last_seen_ms"] = t
                self.pending.pop(key, None)
                continue
            first, hits = self.pending.get(key, (zone, 0))
            hits = hits + 1 if same_zone(zone, first) else 1
            if hits >= CONFIRM:
                self.shown[key] = zone
                self.pending.pop(key, None)
                self.live[key] = {"media_ms": t, "last_seen_ms": t, "underlying": key[0], "strike": key[1],
                                  "option_type": key[2], **{k: zone[k] for k in ("top", "bottom", "stop", "target")}}
                events.append(self.live[key])  # same dict: later sightings extend last_seen_ms
            else:
                self.pending[key] = (zone if hits == 1 else first, hits)
        return events


def trade_zone(zone: dict, bars: pd.DataFrame, shown_at, valid_until, hours, cfg, step) -> list[dict]:
    """Every trade a viewer could take from one box: buy when price comes into it, sell at the target or stop,
    and buy again each time price leaves upward and returns. Ends when the stop is hit (box broken), the box
    is redrawn or gone (valid_until), or data runs out."""
    top, stop, target = zone["top"], zone["stop"], zone["target"]
    position = {"side": "BUY", "option_type": zone["option_type"], "quoted_entry": None,
                "condition": {"level": top, "direction": "below", "basis": "premium"},
                "sl": {"price": stop} if stop == stop and stop and stop < zone["bottom"] else None,
                "target": {"price": target} if target == target and target else None,
                "updates": [], "exit_time": None}
    trades, start = [], shown_at
    while start < valid_until and len(trades) < 20:
        res = score.score_call({**position, "call_time": start}, bars, bars.iloc[:0], hours, cfg, step)[-1]
        if res["entry_time"] and res["entry_time"] > valid_until:
            res.update(outcome="NOT_TRIGGERED", exit_reason="ZONE_GONE_BEFORE_ENTRY", entry_time=None,
                       entry_price=None, exit_price=None, pnl_points=None, mfe_points=None, mae_points=None)
        if "data_gap" in res["flags"]:
            res.update(outcome="NO_DATA", exit_reason="CHART_LEFT_SCREEN", pnl_points=None, exit_price=None)
        if res["entry_time"] or not trades:  # an untriggered first try is worth a row; later ones are not
            trades.append(res)
        if not res["entry_time"] or res["outcome"] == "NO_DATA" or res["exit_reason"] == "SL" or not res["exit_time"]:
            break
        back_above = bars[(bars.ts > res["exit_time"]) & (bars.low > top)]
        if back_above.empty:
            break
        start = back_above.ts.iloc[0].to_pydatetime()
    return trades


def timeline(frames, header_box, debug_dir=None) -> pd.DataFrame:
    read_header, read_chart = ocr_clock.CachedReader(), ocr_clock.CachedReader()
    tracker, events = Tracker(), []
    last_boxes, last_sightings, age = [], [], 0
    for n, (t, img) in enumerate(frames):
        if debug_dir and n % 300 == 60 and not events:  # nothing found so far: keep samples to diagnose why
            cv2.imwrite(str(debug_dir / f"sample_{t // 1000:06d}.png"), img)
        if n and n % 200 == 0:
            print(f"  zones: {n} frames, {len(events)} zones so far", flush=True)
        boxes = find_boxes(img)  # cheap colour test first: OCR only when a box appears or moves
        if not boxes:
            tracker.update(t, [])
            last_boxes = []
            continue
        unmoved = len(boxes) == len(last_boxes) and all(
            max(abs(a - b) for a, b in zip(x, y)) <= 3 for x, y in zip(boxes, last_boxes))
        age = age + 1 if unmoved else 0
        if unmoved and age % 6:  # re-read every 30 s anyway, in case the chart behind the box changed
            events += tracker.update(t, last_sightings)
            continue
        strip = ocr_clock.crop(img, header_box)
        panes = instrument.parse_panes(read_header(strip), strip.shape[1])
        sightings = []
        for zone in read_zones(img, read_chart(img)):
            pane = pane_of(zone["box"][0] / img.shape[1], panes)
            if pane and pane["strike"] and pane["option_type"]:
                sightings.append(((pane["underlying"], pane["strike"], pane["option_type"]), zone))
        last_boxes, last_sightings = boxes, sightings
        new = tracker.update(t, sightings)
        events += new
        if new and debug_dir:
            marked = img.copy()
            for _, z in sightings:
                x0, y0, x1, y1 = z["box"]
                cv2.rectangle(marked, (x0, y0), (x1, y1), (0, 0, 255), 2)
                cv2.putText(marked, f"{z['top']:g}-{z['bottom']:g} stop {z['stop']} tgt {z['target']}",
                            (x0, max(y0 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.imwrite(str(debug_dir / f"zone_{t // 1000:06d}.png"), marked)
            cv2.imwrite(str(debug_dir / f"raw_{t // 1000:06d}.png"), img)
    columns = ["media_ms", "last_seen_ms", "underlying", "strike", "option_type", "top", "bottom", "stop", "target"]
    return pd.DataFrame(events, columns=columns)
