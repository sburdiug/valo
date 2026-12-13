"""Verify exported match tables and seek one original live frame per round."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from math import isclose
from pathlib import Path

import cv2
import numpy as np

from valo.local_files import identifier, run_file, safe_child
from valo.minimap_route_graph import ZONE_DIR, route_graph
from valo.minimap_export import open_log, sample_rows, source_sample
from valo.minimap_passage import SCOPE, confirmed_disks, smoke_weights
from valo.minimap_synthetic import png_background, read_image


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def audit_analysis(directory, summary, samples, roster, visible_zones):
    """Validate analytical overlays independently of the original player and HUD tables."""
    counts = Counter()
    with (directory / "abilities.jsonl").open(encoding="utf-8") as file:
        for line in file:
            event = json.loads(line)
            frame = event["source_frame"]
            sample, (_, _, w, h) = samples[frame]
            card = roster[event["map"], str(event["map_epoch"]), event["player_id"]]
            if (sample["skip_reason"] or float(sample["timestamp_s"]) != event["timestamp_s"]
                    or any(str(event[k]) != sample[k] for k in ("match_id", "map", "map_epoch", "round", "phase"))
                    or card["agent"] != event["ability"].split(".")[0] or card["team_id"] != event["team_id"]):
                raise ValueError(f"Ability disagrees with source or roster at frame {frame}")
            points = [event[k] for k in ("center", "previous") if k in event]
            points.extend(event.get("endpoints", []))
            points.extend(event.get("continuation", []))
            if any(not (0 <= x < w and 0 <= y < h) for x, y in points):
                raise ValueError(f"Ability outside minimap at frame {frame}")
            counts["ability_candidates" if event["type"] == "ability_candidate" else "ability_flags"] += 1
    for key in ("ability_candidates", "ability_flags"):
        if counts[key] != summary["counts"].get(key, 0):
            raise ValueError(f"Unexpected count of {key}")

    factor = summary["movement"]["smoke_factor"]
    _, one_way = smoke_weights(factor, summary["movement"].get("one_way_factor", factor))
    disks = confirmed_disks(directory)
    previous = {b: a for a, b in zip(samples, list(samples)[1:])}
    statuses = Counter()
    for step in csv_rows(directory / "movements.csv"):
        statuses[step["status"]] += 1
        if not step["cost"]:
            continue
        a, b = int(step["from_frame"]), int(step["to_frame"])
        track = step["hud_player_id"], step["track_segment"], step["track_id"]
        if (previous.get(b) != a or step["status"] not in ("walk", "stationary")
                or not 0 < float(step["to_s"]) - float(step["from_s"]) <= .51):
            raise ValueError(f"Priced discontinuity at frame {b}")
        scope = tuple(step[k] for k in SCOPE)
        expected = disks.get((scope, str(a)), {}).keys() & disks.get((scope, str(b)), {}).keys()
        if set(map(int, step["smoke_ids"].split())) != expected:
            raise ValueError(f"Smoke observation missing at frame {b}")
        for frame, side in ((a, "from"), (b, "to")):
            sample, _ = samples[frame]
            if (visible_zones.get((frame, *track)) != step[side+"_zone"]
                    or sample["timestamp_s"] != step[side+"_s"] or sample["phase"] != "live"
                    or any(sample[k] != step[k] for k in ("match_id", "map", "map_epoch", "round"))
                    or not expected and sample["smoke_count"] != "0"):
                raise ValueError(f"Unverified route endpoint at frame {frame}")
        base, covered, cost, best = (float(step[k]) for k in ("distance_px", "smoke_px", "cost", "best_cost"))
        raised = float(step.get("one_way_px", 0))
        if raised and not any(disks[scope, str(b)][i].kind == "one_way_candidate" for i in expected):
            raise ValueError(f"One-way charge without a matching candidate at frame {b}")
        price = base+(factor-1)*covered+(one_way-factor)*raised
        if not (0 <= raised <= covered <= base and base <= best <= cost
                and (expected or not covered) and isclose(cost, price, abs_tol=1e-5*(1+one_way))):
            raise ValueError(f"Invalid route price at frame {b}")
        counts["priced_steps"] += 1
        if covered:
            statuses["through_smoke"] += 1
        if raised:
            statuses["through_one_way_candidate"] += 1
        if cost-best > 1e-4:
            counts["cheaper_routes"] += 1
    if dict(statuses) != summary["movement"]["counts"]:
        raise ValueError("Movement totals disagree with match.json")
    return dict(counts, through_smoke=statuses["through_smoke"],
                through_one_way_candidate=statuses["through_one_way_candidate"])


def audit_match(directory, log_path=None, video_path=None):
    summary = json.loads(safe_child(directory, "match.json").read_bytes())
    log_path = log_path or run_file(summary["compact_log"], directory)
    video_path = video_path or run_file(summary["video"], directory)
    samples, accepted_by_round = {}, defaultdict(list)
    skipped = Counter()
    first_pts = summary["first_s"]
    largest_gap = 0.
    last_pts = first_pts
    crop_hashes = {}
    with open_log(log_path) as log:
        for sample, original in zip(csv_rows(directory / "samples.csv"), sample_rows(log), strict=True):
            frame, pts = int(sample["source_frame"]), float(sample["timestamp_s"])
            if (frame, pts) != (original["source_frame"], original["timestamp_s"]) or frame in samples:
                raise ValueError(f"Sample disagrees with the source log at frame {frame}")
            largest_gap = max(largest_gap, pts-last_pts)
            last_pts = pts
            roi = original["minimap_roi_frame_xywh"]
            samples[frame] = sample, roi
            reason = sample["skip_reason"]
            if reason:
                skipped[reason] += 1
            if not reason:
                if not sample["raw_crop"] and not sample["difference"] and original.get("crop_sha256"):
                    crop_hashes[frame] = original["crop_sha256"]
                else:
                    for key in ("raw_crop", "difference"):
                        if not sample[key] or not safe_child(log_path.parent, sample[key]).is_file():
                            raise ValueError(f"Missing {key} for accepted source frame {frame}")
                if sample["phase"] == "live":
                    accepted_by_round[sample["map"], sample["map_epoch"], sample["round"]].append(frame)
    if len(samples) != summary["counts"]["samples"] or dict(skipped) != summary["skipped"]:
        raise ValueError("Sample totals disagree with match.json")

    roster = {(row["map"], row["map_epoch"], row["hud_player_id"]): row
              for row in csv_rows(directory / "rosters.csv")}
    zones = {}
    position_counts = Counter()
    unresolved_ids = 0
    seen = set()
    visible_zones = {}
    for pos in csv_rows(directory / "positions.csv"):
        frame = int(pos["source_frame"])
        sample, roi = samples[frame]
        shared = ("match_id", "timestamp_s", "map", "map_epoch", "round", "phase")
        if sample["skip_reason"] or any(pos[k] != sample[k] for k in shared):
            raise ValueError(f"Position has the wrong sample at source frame {frame}")
        rx, ry, width, height = roi
        x, y = float(pos["x_px"]), float(pos["y_px"])
        expected = {"x_frame_px": x+rx, "y_frame_px": y+ry, "x_norm": x/(width-1), "y_norm": y/(height-1)}
        if (not (0 <= x < width and 0 <= y < height)
                or not all(isclose(float(pos[k]), value, abs_tol=1e-9) for k, value in expected.items())):
            raise ValueError(f"Coordinate conversion failed at source frame {frame}")
        name = pos["map"]
        if name not in zones:
            zones[name] = (read_image(ZONE_DIR / f"{name}.png", cv2.IMREAD_UNCHANGED),
                           json.loads((ZONE_DIR / f"{name}.json").read_bytes()))
        atlas, zone_names = zones[name]
        if pos["zone"] != (zone_names[atlas[round(y), round(x)]] or ""):
            raise ValueError(f"Zone lookup disagrees at source frame {frame}")
        ident = pos["hud_player_id"]
        if ident:
            card = roster[name, pos["map_epoch"], ident]
            if any(pos[k] != card[k] for k in ("team_id", "agent", "match_player_key")):
                raise ValueError(f"Roster mismatch for {ident} at source frame {frame}")
            marker = frame, ident
            if marker in seen:
                raise ValueError(f"Multiple positions for {ident} at source frame {frame}")
            seen.add(marker)
            if pos["position_status"] == "visible":
                visible_zones[frame, ident, pos["track_segment"], pos["track_id"]] = pos["zone"]
        else:
            unresolved_ids += 1
        position_counts[pos["position_status"]] += 1
    if (unresolved_ids != summary["counts"].get("positions_without_hud_id", 0)
            or any(count != summary["counts"].get(status+"_positions", 0) for status, count in position_counts.items())):
        raise ValueError("Position totals disagree with match.json")

    transitions = Counter()
    for edge in csv_rows(directory / "zone_transitions.csv"):
        ident, segment, track = (edge[k] for k in ("hud_player_id", "track_segment", "track_id"))
        start, end = int(edge["from_frame"]), int(edge["to_frame"])
        if (visible_zones[start, ident, segment, track] != edge["from_zone"]
                or visible_zones[end, ident, segment, track] != edge["to_zone"]):
            raise ValueError(f"Zone transition disagrees with player positions at frame {end}")
        allowed = edge["to_zone"] in route_graph(edge["map"])["zones"][edge["from_zone"]]["adjacent"]
        if edge["direct_edge"] != str(allowed):
            raise ValueError(f"Zone transition disagrees with directed graph at frame {end}")
        transitions["direct" if allowed else "without_direct_edge"] += 1
    with (directory / "smoke_intervals.jsonl").open(encoding="utf-8") as file:
        smoke_count = 0
        smoke_first_misses_checked = 0
        for line in file:
            smoke = json.loads(line)
            smoke_count += 1
            frames = smoke["source_frames"]
            if len(frames) < 3 or frames != sorted(set(frames)):
                raise ValueError(f"Invalid frame list for smoke interval {smoke_count}")
            missing_frame = smoke.get("first_missing_source_frame")
            checked_frames = frames if missing_frame is None else [*frames, missing_frame]
            for frame in checked_frames:
                sample, _ = samples[frame]
                if sample["skip_reason"] or sample["phase"] != "live" or any(
                        sample[k] != str(smoke[k]) for k in ("map", "map_epoch", "round")):
                    raise ValueError(f"Smoke interval crosses an unavailable frame or round at frame {frame}")
            for frame, key in zip((frames[0], frames[2], frames[-1]),
                                  ("first_observed_s", "confirmed_s", "last_observed_s")):
                if float(samples[frame][0]["timestamp_s"]) != smoke[key]:
                    raise ValueError(f"Smoke interval disagrees with source time at frame {frame}")
            if missing_frame is not None:
                missing_s = float(samples[missing_frame][0]["timestamp_s"])
                loss = [smoke["last_observed_s"], missing_s] if smoke["end_reason"] == "no_recent_detection" else None
                if missing_frame <= frames[-1] or missing_s != smoke["first_missing_s"] or loss != smoke["loss_window_s"]:
                    raise ValueError(f"Smoke detection loss disagrees with source at frame {missing_frame}")
                smoke_first_misses_checked += 1
    if (sum(transitions.values()) != summary["counts"].get("zone_transitions", 0)
            or smoke_count != summary["counts"].get("smoke_intervals", 0)):
        raise ValueError("Transition or smoke interval totals disagree with match.json")

    analysis = audit_analysis(directory, summary, samples, roster, visible_zones) if "movement" in summary else None
    checked = []
    references = {}
    video = cv2.VideoCapture(str(video_path))
    try:
        for row in summary["rounds"]:
            name = row["map"]
            frames = accepted_by_round[name, str(row["map_epoch"]), str(row["round"])]
            if not frames:
                raise ValueError(f"No accepted live sample in {name} round {row['round']}")
            number = frames[len(frames)//2]
            sample, (x, y, w, h) = samples[number]
            frame, pts, index = source_sample(video, number, float(sample["timestamp_s"]))
            crop = frame[y:y+h, x:x+w]
            if number in crop_hashes:
                if hashlib.sha256(crop.tobytes()).hexdigest() != crop_hashes[number]:
                    raise ValueError(f"Minimap checksum differs from source frame {number}")
                checked.append({"map": name, "round": row["round"], "source_frame": number,
                                "timestamp_s": pts, "seek_frame": index, "evidence": "sha256"})
                continue
            if not np.array_equal(crop, read_image(safe_child(log_path.parent, sample["raw_crop"]))):
                raise ValueError(f"Saved crop differs from source frame {number}")
            if name not in references:
                references[name] = png_background(read_image(
                    safe_child("data/reference/map_png/aligned", identifier(name) + ".png"), cv2.IMREAD_UNCHANGED))
            reference, footprint = references[name]
            difference = cv2.absdiff(crop, reference)
            difference[footprint == 0] = 0
            if not np.array_equal(difference, read_image(safe_child(log_path.parent, sample["difference"]))):
                raise ValueError(f"Saved difference disagrees at source frame {number}")
            checked.append({"map": name, "round": row["round"], "source_frame": number, "timestamp_s": pts,
                            "seek_frame": index})
    finally:
        video.release()
    return {"match_id": summary["match_id"], "samples": len(samples), "largest_sample_gap_s": largest_gap,
            "skipped": dict(skipped), "positions": dict(position_counts), "positions_without_hud_id": unresolved_ids,
            "zone_transitions": dict(transitions), "smoke_intervals": smoke_count,
            "smoke_first_misses_checked": smoke_first_misses_checked,
            "source_frames_verified": checked, "coverage": summary.get("coverage"), "analysis": analysis}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path, help="Explicit path to a log outside the export directory")
    parser.add_argument("--video", type=Path, help="Explicit path to a video outside the export directory")
    args = parser.parse_args()
    result = audit_match(args.directory, args.log, args.video)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(result['source_frames_verified'])} source frames, {result['samples']} samples, "
          f"{sum(result['positions'].values())} positions")
