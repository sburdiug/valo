"""Replay the same online utility tracker against saved --minimap-evidence crops."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from valo.local_files import safe_child
from valo.minimap_crop import shape_minimap
from valo.minimap_smoke import SmokePresence
from valo.minimap_synthetic import png_background, read_image
from valo.minimap_utility import UtilityTracker


def legacy_line_color(image, ends):
    x, y = np.rint(np.linspace(*ends, 80)).astype(int).T
    b, g, r = image[y, x].astype(np.int16).T
    teal, red = np.count_nonzero(g-r >= 52), np.count_nonzero(r-(b+g)//2 >= 100)
    if max(teal, red) >= 20 and abs(teal-red) >= 12:
        return "teal" if teal > red else "red"


@lru_cache(maxsize=8)
def reference(name):
    if not name or not name.isalnum():
        raise ValueError(f"Unknown minimap {name!r}")
    png = read_image(safe_child("data/reference/map_png/aligned", f"{name}.png"), cv2.IMREAD_UNCHANGED)
    return png_background(png)[0]


def refresh_objects(rows, directory):
    """Recompute objects in memory without touching the saved captures or player tracks."""
    tracker = UtilityTracker()
    smoke = SmokePresence()
    for row in rows:
        if not row["tracked"] or row.get("phase") not in ("live", "preround"):
            smoke.reset()
            yield row
            continue
        raw = row.get("_source_crop")
        if raw is None:
            path = row.get("minimap_evidence", {}).get("images", {}).get("crop")
            if not path:
                raise ValueError("Object review requires saved crops or a recording with minimap checksums")
            raw = cv2.imread(str(safe_child(directory, path)))
            if raw is None:
                raise FileNotFoundError(directory / path)
        image, _ = shape_minimap(raw, row["map"])
        for c in row["candidates"]:
            if c.get("subtype") == "wall-like" and "line_color" not in c:
                c["line_color"] = legacy_line_color(image, c["endpoints"])
        row["tracking_map"] = row["map"]
        hud = dict(status=row.get("hud_status"), events=row["events"],
                   roster=[dict(player_id=k, **p) for k, p in row["hud_players"].items()],
                   side_colors=row.get("hud_side_colors"),
                   tracking=dict(map_epoch=row["map_epoch"], round_from_score=row["round"],
                                 team_sides=row.get("hud_team_sides")))
        row["utility"] = tracker.observe(image, row, hud)
        scope = row["map"], row["segment"], row["map_epoch"], row["round"]
        row["smoke"] = smoke.observe(image, reference(row["map"]), row["timestamp_s"], scope, row["with_hud"])
        yield row


def replay(path, start, end):
    def selected(src):
        for row in map(json.loads, src):
            if row["timestamp_s"] > end:
                break
            if row["timestamp_s"] >= start:
                yield row

    with path.open(encoding="utf-8") as src:
        for row in refresh_objects(selected(src), path.parent):
            if not row["tracked"] or row.get("phase") not in ("live", "preround"):
                continue
            crop = safe_child(path.parent, row["minimap_evidence"]["images"]["crop"])
            yield dict(timestamp_s=row["timestamp_s"], map=row["map"], segment=row["segment"], round=row["round"],
                       crop=str(crop), raw_lines=sum(c.get("subtype") == "wall-like" for c in row["candidates"]),
                       smoke=row["smoke"], **row["utility"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float, default=float("inf"))
    args = parser.parse_args()
    if args.out.resolve() == args.log.resolve():
        parser.error("Choose an output different from the source log")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    visible, flags = Counter(), Counter()
    count = 0
    with args.out.open("w", encoding="utf-8") as out:
        for row in replay(args.log, args.start, args.end):
            count += 1
            visible.update(c["ability"] for c in row.get("candidates", ()))
            flags.update(f["type"] for f in row.get("flags", ()))
            print(json.dumps(row), file=out)
    print(count, "samples", dict(visible), dict(flags))


if __name__ == "__main__":
    main()
