import math

import cv2
import numpy as np

import zones


def chart(top=95.0, bottom=85.0, line=81.0):
    """A pane with a log price axis, a teal zone with purple border and a black line below it."""
    y = lambda p: int(100 + 900 * (math.log(120) - math.log(p)))
    img = np.full((720, 1280, 3), 255, np.uint8)
    cv2.rectangle(img, (40, y(top)), (440, y(bottom)), (228, 227, 191), -1)
    cv2.rectangle(img, (40, y(top)), (440, y(bottom)), (176, 80, 150), 1)
    for x in range(80, 300, 30):  # candles over the box
        cv2.rectangle(img, (x, y(top) - 30), (x + 8, y(bottom) - 10), (154, 166, 38), -1)
    cv2.line(img, (40, y(line)), (440, y(line)), (0, 0, 0), 2)
    items = [(f"{p:.2f}", (410, y(p) - 7, 450, y(p) + 7)) for p in (110, 104, 97, 91, 88, 75, 70)]
    items += [("100", (380, y(101) - 7, 400, y(101) + 7)), ("110", (380, y(111) - 7, 400, y(111) + 7))]
    return img, items


def test_zone_stop_and_target_are_read_in_prices():
    img, items = chart()
    [z] = zones.read_zones(img, items)
    assert abs(z["top"] - 95) < 0.6 and abs(z["bottom"] - 85) < 0.6 and abs(z["stop"] - 81) < 0.6
    assert z["target"] == 100


def test_teal_without_a_purple_border_is_not_a_zone():
    img = np.full((720, 1280, 3), 255, np.uint8)
    cv2.rectangle(img, (40, 200), (440, 300), (228, 227, 191), -1)
    assert zones.find_boxes(img) == []


def test_a_zone_is_announced_once_after_it_stays_and_again_only_if_moved():
    key = ("NIFTY", 25400, "PE")
    box = {"top": 95, "bottom": 85, "stop": 81, "target": 100}
    moved = {"top": 125, "bottom": 115, "stop": 110, "target": None}
    t = zones.Tracker()
    events = []
    for n, z in enumerate([box, box, {**box, "top": 95.4}, box, moved, box, moved, moved, moved]):
        events += t.update(n, [(key, z), (key, z)])
    assert [(e["media_ms"], e["top"]) for e in events] == [(1, 95), (7, 125)]


def test_a_line_hiding_the_top_border_does_not_create_a_thinner_box():
    img, items = chart(top=90, bottom=81, line=76)
    y = lambda p: int(100 + 900 * (math.log(120) - math.log(p)))
    cv2.line(img, (40, y(90)), (440, y(90)), (0, 0, 0), 3)            # black level over the top edge
    cv2.line(img, (40, y(83.6)), (440, y(83.6)), (176, 80, 150), 1)   # something purple inside the box
    assert all(abs(z["top"] - 83.6) > 1 for z in zones.read_zones(img, items))


def test_base_label_counts_as_a_target():
    img, items = chart(top=72, bottom=64, line=56)
    y = int(100 + 900 * (math.log(120) - math.log(81)))
    items = [i for i in items if i[0] not in ("100", "110")] + [("BASE: 81", (370, y - 7, 405, y + 7))]
    assert zones.read_zones(img, items)[0]["target"] == 81
