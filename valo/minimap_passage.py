"""Offline route costs on the directed minimap raster, independent of player tracking."""

import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import pairwise
from math import dist, isfinite
from typing import NamedTuple

import numpy as np

from valo.minimap_overlap import walking_distance
from valo.minimap_route_graph import terrain


def smoke_mask(shape, circles):
    """Union of arbitrary discs in the coordinate system of the minimap."""
    mask = np.zeros(shape, dtype=bool)
    height, width = shape
    for (x, y), radius in circles:
        if not (0 <= x < width and 0 <= y < height and isfinite(radius) and 0 < radius <= max(shape)):
            raise ValueError("Invalid smoke geometry")
        left, top = max(0, int(x-radius)), max(0, int(y-radius))
        right, bottom = min(width, int(x+radius)+1), min(height, int(y+radius)+1)
        yy, xx = np.ogrid[top:bottom, left:right]
        mask[top:bottom, left:right] |= (xx-x)**2 + (yy-y)**2 <= radius**2
    return mask


class SmokeDisk(NamedTuple):
    center: tuple
    radius: float
    kind: str
    support: tuple


def smoke_weights(factor, one_way_factor=None):
    if one_way_factor is None:
        one_way_factor = 1 + 2*(factor-1)
    if not isfinite(one_way_factor) or not 1 <= factor <= one_way_factor:
        raise ValueError("Require finite weights with 1 <= smoke factor <= one-way factor")
    return factor, one_way_factor


def passage_masks(shape, circles):
    """Keep the one-way footprint as a subset, even when several disks overlap."""
    all_smoke = smoke_mask(shape, [(c.center, c.radius) for c in circles])
    raised = [(c.center, c.radius) for c in circles if c.kind == "one_way_candidate"]
    return all_smoke, smoke_mask(shape, raised) if raised else None


def passage_cost(atlas, routes, origin, destination, budget, mask, factor, *,
                 one_way_mask=None, one_way_factor=None, include_paths=False):
    """Price a plausible shortest walk, then allow a risk-weighted alternative."""
    factor, one_way_factor = smoke_weights(factor, one_way_factor)
    path = []
    base = walking_distance(atlas, routes, origin, destination, budget, path=path)
    if base is None:
        return None
    if mask is None:
        return {"distance_px": base}
    inside = [bool(mask[y, x]) for x, y in path]
    covered = sum(dist(a, b) * (u + v) * .5
                  for (a, b), (u, v) in zip(pairwise(path), pairwise(inside)))
    raised = 0.
    if one_way_mask is not None:
        on_box = [bool(one_way_mask[y, x]) for x, y in path]
        raised = sum(dist(a, b) * (u + v) * .5
                     for (a, b), (u, v) in zip(pairwise(path), pairwise(on_box)))
    cost = base + (factor-1) * covered + (one_way_factor-factor) * raised
    best = cost
    alternative = path
    if cost > base:
        # A detour is a planning alternative. It must not alter the observed time or distance.
        alternative = [] if include_paths else None
        surcharge = mask * (factor-1.0)
        if one_way_mask is not None:
            surcharge[one_way_mask] = one_way_factor-1
        best = walking_distance(atlas, routes, origin, destination, cost + 1e-8,
                                extra_cost=surcharge, path=alternative)
        if best is None:
            raise RuntimeError("Weighted graph lost the original feasible walk")
    result = dict(distance_px=base, smoke_px=covered, one_way_px=raised, enters=sum(not u and v for u, v in pairwise(inside)),
                  exits=sum(u and not v for u, v in pairwise(inside)), cost=cost, best_cost=best)
    if include_paths:
        result.update(base_path=path, best_path=alternative)
    return result


SCOPE = ("match_id", "map", "map_epoch", "round", "track_segment")
IDENTITY = (*SCOPE, "hud_player_id", "match_player_key", "agent", "team_id", "track_id")
FIELDS = (*IDENTITY,
          "from_frame", "to_frame", "from_s", "to_s", "from_zone", "to_zone",
          "x0", "y0", "x1", "y1", "status", "smoke_evidence", "smoke_ids",
          "distance_px", "smoke_px", "one_way_px", "enters", "exits", "cost", "best_cost")


def confirmed_disks(directory):
    by_frame = defaultdict(dict)
    with (directory / "smoke_intervals.jsonl").open(encoding="utf-8") as src:
        for index, line in enumerate(src, 1):
            item = json.loads(line)
            scope = tuple(str(item[k]) for k in SCOPE)
            circle = SmokeDisk(tuple(item["center"]), item["radius_px"], item.get("smoke_kind", "unknown"),
                               tuple(map(tuple, item.get("support_polygon", ()))))
            for frame in item["source_frames"]:
                by_frame[scope, str(frame)][index] = circle
    return by_frame


def write_movements(directory, factor, one_way_factor=None):
    """Join consecutive live positions only to smoke actually observed on both frames."""
    factor, one_way_factor = smoke_weights(factor, one_way_factor)
    disks = confirmed_disks(directory)
    samples = {}
    previous = None
    with (directory / "samples.csv").open(newline="", encoding="utf-8") as src:
        for row in csv.DictReader(src):
            frame = row["source_frame"]
            samples[frame] = (previous, row["smoke_count"], row["width_px"], row["height_px"])
            previous = frame

    mask_for = lru_cache(maxsize=8)(passage_masks)

    counts = Counter()
    last = {}
    with ((directory / "positions.csv").open(newline="", encoding="utf-8") as src,
          (directory / "movements.csv").open("w", newline="", encoding="utf-8") as out):
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        for row in csv.DictReader(src):
            pid = row["hud_player_id"]
            if not pid or row["phase"] != "live" or row["position_status"] != "visible":
                continue
            scope = tuple(row[k] for k in SCOPE)
            previous = last.get(pid)
            last[pid] = row
            if previous is None or scope != tuple(previous[k] for k in SCOPE):
                continue
            start, end = previous["source_frame"], row["source_frame"]
            dt = float(row["timestamp_s"]) - float(previous["timestamp_s"])
            a, b = [tuple(round(float(p[k])) for k in ("x_px", "y_px")) for p in (previous, row)]
            prev_frame, detected, w, h = samples[end]
            _, prior_detected, pw, ph = samples[start]
            graph = terrain(row["map"])
            segment = {k: row[k] for k in IDENTITY}
            segment.update(from_frame=start, to_frame=end, from_s=previous["timestamp_s"], to_s=row["timestamp_s"],
                           from_zone=previous["zone"], to_zone=row["zone"], x0=a[0], y0=a[1], x1=b[0], y1=b[1])
            if row["relocation"]:
                status = row["relocation"]
            elif previous["track_id"] != row["track_id"]:
                status = "track_change"
            elif start != prev_frame or not 0 < dt <= .51:
                status = "gap"
            elif previous["hud_state"] != "alive" or row["hud_state"] != "alive":
                status = "life_unknown"
            elif not graph or (pw, ph) != (w, h) or graph[0].shape != (int(h), int(w)):
                status = "no_graph"
            elif dist(a, b) > 9 + 45*dt:
                status = "jump"
            else:
                first, second = disks.get((scope, start), {}), disks.get((scope, end), {})
                ids = sorted(first.keys() & second.keys())
                if ids:
                    evidence = "confirmed"
                elif detected == prior_detected == "0":
                    evidence = "clear"
                else:
                    evidence = "unconfirmed" if detected and prior_detected else "unknown"
                mask, raised = (mask_for(graph[0].shape, tuple(second[i] for i in ids))
                                if evidence in ("clear", "confirmed") else (None, None))
                result = passage_cost(*graph, a, b, 9 + 45*dt, mask, factor,
                                      one_way_mask=raised, one_way_factor=one_way_factor)
                if result is None:
                    status = "no_walk"
                else:
                    status = "stationary" if a == b else "walk"
                    segment.update(smoke_evidence=evidence, smoke_ids=" ".join(map(str, ids)))
                    segment.update({k: round(v, 5) for k, v in result.items()})
                    if result.get("smoke_px", 0) > 0:
                        counts["through_smoke"] += 1
                    if result.get("one_way_px", 0) > 0:
                        counts["through_one_way_candidate"] += 1
            counts[status] += 1
            writer.writerow(dict(segment, status=status))
    return dict(smoke_factor=factor, one_way_factor=one_way_factor, counts=dict(counts))
