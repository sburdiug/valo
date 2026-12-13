"""Export a compact chronological minimap log as match samples, positions and rounds."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
from itertools import chain, pairwise
import json
from math import dist
from pathlib import Path

import cv2

from valo.local_files import safe_child
from valo.minimap_route_graph import ZONE_DIR, route_graph
from valo.minimap_passage import smoke_weights, write_movements
from valo.minimap_smoke import SmokeIntervals, smoke_support
from valo.minimap_export import open_log, sample_rows, video_crops


POSITION_FIELDS = (
    "match_id", "map", "map_epoch", "round", "timestamp_s", "source_frame", "phase",
    "track_segment", "track_id", "hud_player_id", "match_player_key", "team_id",
    "minimap_team", "agent", "hud_state", "position_status", "position_source",
    "x_px", "y_px", "x_frame_px", "y_frame_px", "x_norm", "y_norm", "zone", "relocation", "source_hud_player_id",
)
ROSTER_FIELDS = ("match_id", "map", "map_epoch", "hud_player_id", "match_player_key", "name",
                 "agent", "team_id", "team_name", "position_rows")


def round_for_sample(row, confirmed, label_reads, latest_round):
    """A held score may continue a round already established in this tracking segment."""
    scope = row["map"], row["map_epoch"], row["segment"]
    number, label = row["round"], row["hud_round"]
    previous = confirmed.get(scope)
    if not row["tracked"]:
        label_reads.pop(scope, None)
        return None, None
    phase = row["phase"]
    t = row["timestamp_s"]
    last_label, last_time, streak = label_reads.get(scope, (None, t, 0))
    if label is not None and phase in ("live", "preround"):
        streak = streak+1 if label == last_label and 0 < t-last_time <= .35 else 1
        label_reads[scope] = label, t, streak
    else:
        streak = 0
        label_reads.pop(scope, None)
    if row["phase"] in ("live", "postround") and previous is not None and number == previous + 1:
        # The broadcast awards the point before the old round's outcome animation ends.
        started = any(e["type"] == "round_started" and e.get("round_number") == number for e in row["events"])
        if not started:
            return previous, "score_advanced_before_cut"
    if (row["score_current"] and previous is not None and number == previous and label is not None
            and 0 < label < number and str(number).startswith(str(label))):
        return number, "score_with_truncated_label"
    prior_map_round = latest_round.get(scope[:2])
    if row["score_current"] and number is not None and label in (None, number):
        source = "current_score"
    elif (streak >= 3 and label > 0
          and (prior_map_round is None or prior_map_round <= label <= prior_map_round + 1)):
        number, source = label, "repeated_round_label"
    elif previous is not None and label in (None, previous):
        return previous, "held_in_segment"
    else:
        return None, None
    if prior_map_round is not None and number < prior_map_round:
        return None, None
    confirmed[scope] = number
    latest_round[scope[:2]] = number
    return number, source


def confirmed_id(ident, lineup, provisional, occupied):
    """Some archived tracks retain provisional IDs after the HUD rebuilds its roster."""
    if not ident or ident in lineup:
        return ident
    old = provisional.get(ident)
    if not old or not all(old.get(k) for k in ("name", "agent", "team_id")):
        return None
    matches = [pid for pid, card in lineup.items()
               if all(card.get(k) == old[k] for k in ("name", "agent", "team_id"))]
    if len(matches) == 1 and matches[0] not in occupied:
        occupied.add(matches[0])
        return matches[0]


def player_positions(row, scope, lineup, provisional, number, rechecked=None):
    rx, ry, width, height = row["minimap_roi_frame_xywh"]
    if min(width, height) < 2:
        raise ValueError(f"Invalid minimap size at source frame {row['source_frame']}")
    occupied = {p.get("player_id") for p in row["with_hud"] if p["kind"] == "player"}
    for track in row["with_hud"]:
        if track["kind"] != "player" or track["status"] == "ended":
            continue
        status = track["status"]
        source = track.get("position_source")
        center = track["center"]
        zone = track.get("zone")
        if status == "missing":
            hypothesis = track.get("overlap_hypothesis")
            if not hypothesis or hypothesis["group_observed_s"] != row["timestamp_s"]:
                continue
            center, zone = hypothesis["center"], hypothesis.get("zone")
            status, source = "inferred", "overlap"
        elif status == "merged":
            source = "shared_marker"
        elif status == "visible":
            source = source or "marker"
        else:
            continue
        if rechecked and track["id"] in rechecked:
            center, zone = rechecked[track["id"]]
            status, source = "inferred", "overlap_portrait"
        x, y = center
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"Position outside minimap at source frame {row['source_frame']}")
        original = track.get("player_id")
        ident = confirmed_id(original, lineup, provisional, occupied)
        current = row["hud_players"].get(ident, {})
        player = lineup.get(ident, {})
        name = player.get("name")
        relocation = None
        if source == "relocated_portrait" or (track.get("relocation_check") or {}).get("state") == "matched":
            relocation = "relocated"
        elif track.get("reacquisition_source") == "remote_portrait_sequence":
            relocation = "remote_return"
        yield {
            **scope, "round": number, "track_segment": row["segment"], "track_id": track["id"],
            "hud_player_id": ident, "source_hud_player_id": original,
            "match_player_key": name.strip().casefold() if name else None,
            "team_id": player.get("team_id"), "minimap_team": track["team"],
            "agent": player.get("agent") or track.get("agent"), "hud_state": current.get("state"),
            "position_status": status, "position_source": source,
            "x_px": x, "y_px": y, "x_frame_px": x+rx, "y_frame_px": y+ry,
            "x_norm": x/(width-1), "y_norm": y/(height-1), "zone": zone, "relocation": relocation,
        }


def skip_reason(row, number):
    if not row["tracked"]:
        return row["skip_reason"] or "untracked"
    if row["phase"] not in ("live", "preround"):
        return "outside_live_or_buy"
    if row["hud_status"] == "rejected_hud":
        return "rejected_hud"
    if number is None:
        return "unconfirmed_round"
    if row["minimap_roi_frame_xywh"] is None:
        return "missing_crop_geometry"
    return None


@lru_cache(maxsize=8)
def zone_atlas(name):
    if not name or not name.isalnum():
        return None
    names, pixels = ZONE_DIR / f"{name}.json", ZONE_DIR / f"{name}.png"
    if names.is_file() and pixels.is_file():
        return json.loads(names.read_bytes()), cv2.imread(str(pixels), cv2.IMREAD_UNCHANGED)


def point_zone(row, point):
    zones = zone_atlas(row["map"])
    w, h = row["minimap_roi_frame_xywh"][2:]
    x, y = map(round, point)
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError(f"Object outside minimap at frame {row['source_frame']}")
    if zones and zones[1] is not None and zones[1].shape == (h, w):
        return zones[0][zones[1][y, x]]


def ability_observations(row):
    utility = row.get("utility") or {}
    for candidate in utility.get("candidates", ()):
        if "endpoints" in candidate:
            zones = {"endpoint_zones": [point_zone(row, p) for p in candidate["endpoints"]]}
            if "continuation" in candidate:
                zones["continuation_zones"] = [point_zone(row, p) for p in candidate["continuation"]]
        else:
            zones = {"zone": point_zone(row, candidate["center"])}
        yield dict(candidate, **zones, type="ability_candidate")
    for flag in utility.get("flags", ()):
        item = dict(flag)
        if "center" in flag:
            item["zone"] = point_zone(row, flag["center"])
        if "previous" in flag:
            item["previous_zone"] = point_zone(row, flag["previous"])
        yield item


def match_portrait(image, center, search):
    # Same 11px face patch as minimap_continuity. A flat patch scores 1 in OpenCV.
    x, y = map(round, center)
    face = image[y-5:y+6, x-5:x+6]
    if face.shape != (11, 11, 3) or cv2.meanStdDev(face)[1].max() < 10:
        return None
    scores = cv2.matchTemplate(search, face, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(scores)
    scores[max(0, v-2):v+3, max(0, u-2):u+3] = -1
    if score >= .70 and score - scores.max() >= .08:
        return u, v


def portrait_location(directory, frames, a, b):
    images = []
    for row in frames:
        path = row.get("minimap_evidence", {}).get("images", {}).get("crop")
        images.append(cv2.imread(str(safe_child(directory, path))) if path else row.get("_source_crop"))
    w, h = frames[1]["minimap_roi_frame_xywh"][2:]
    if any(im is None or im.shape[:2] != (h, w) for im in images):
        return None
    x, y = (round((p+q)/2) for p, q in zip(a, b))
    if not (10 <= x < w-10 and 10 <= y < h-10):
        return None
    search = images[1][y-10:y+11, x-10:x+11]
    left = match_portrait(images[0], a, search)
    right = match_portrait(images[2], b, search)
    if left is not None and left == right:
        return x-5+left[0], y-5+left[1]


def recheck_overlaps(directory, samples):
    """Recheck a single uncertain point, never synthesize an observation in a gap."""
    first, middle, last = (s[0] for s in samples)
    if any(reason or row["phase"] != "live" or number != samples[1][1]
           or any(row[k] != middle[k] for k in ("map", "map_epoch", "segment", "minimap_roi_frame_xywh"))
           for row, number, _, reason in samples):
        return {}
    if not all(0 < b["timestamp_s"] - a["timestamp_s"] <= .30 for a, b in pairwise((first, middle, last))):
        return {}
    uncertain = [tr for tr in middle["with_hud"] if tr["kind"] == "player" and tr.get("player_id") and tr.get("identity_locked")
                 and (tr["status"] == "merged" or tr["status"] == "missing" and
                      (tr.get("overlap_hypothesis") or {}).get("group_observed_s") == middle["timestamp_s"])]
    if not uncertain:
        return {}
    anchors = [{tr["id"]: tr for tr in row["with_hud"] if tr["kind"] == "player"
                and tr["status"] == "visible" and tr.get("identity_locked")}
               for row in (first, last)]
    w, h = middle["minimap_roi_frame_xywh"][2:]
    result = {}
    for tr in uncertain:
        a, b = (side.get(tr["id"]) for side in anchors)
        if not a or not b or not tr.get("agent") or any(a.get(k) != tr[k] or b.get(k) != tr[k]
                                                        for k in ("player_id", "team", "agent")):
            continue
        shared = (tr if tr["status"] == "merged" else tr["overlap_hypothesis"])["center"]
        if dist(a["center"], b["center"]) > 7 or min(dist(shared, p["center"]) for p in (a, b)) < 12:
            continue
        point = portrait_location(directory, (first, middle, last), a["center"], b["center"])
        if point is None or any(dist(point, p["center"]) < 9 for p in middle["with_hud"]
                                if p["kind"] == "player" and p["status"] in ("visible", "merged")):
            continue
        zones = zone_atlas(middle["map"])
        if not zones or zones[1] is None or zones[1].shape != (h, w):
            continue
        zone = zones[0][zones[1][point[1], point[0]]]
        if zone and zone == a.get("zone") == b.get("zone"):
            result[tr["id"]] = point, zone
    # Neither identity can claim the same patch when two rechecks disagree on its owner.
    return {key: value for key, value in result.items()
            if all(other == key or dist(value[0], point) >= 9 for other, (point, _) in result.items())}


def match_samples(log, refresh_directory=None, video=None, *, expected_map=None):
    memory = {}, {}, {}
    rows = sample_rows(log)
    if video is not None:
        rows = video_crops(rows, video)
    if refresh_directory is not None:
        from scripts.review_minimap_utility import refresh_objects
        rows = refresh_objects(rows, refresh_directory)
    for row in rows:
        # Keep every timestamp for the source audit, but exclude cutaways to other maps.
        if expected_map and row["map"] not in (expected_map, None, "unknown"):
            row = dict(row, tracked=False, skip_reason="out_of_series_map", events=[],
                       hud_players={}, score_current=False, provisional_map=False)
        number, source = round_for_sample(row, *memory)
        yield row, number, source, skip_reason(row, number)


def save_event(file, scope, number, event):
    file.write(json.dumps({**scope, "round": number, **event}, ensure_ascii=False) + "\n")


def save_zone_transition(file, previous, current):
    a, b = previous["zone"], current["zone"]
    if not a or not b or a == b or current["timestamp_s"] - previous["timestamp_s"] > .51:
        return False
    graph = route_graph(current["map"])
    zones = graph["zones"] if graph else {}
    if a not in zones or b not in zones:
        return False
    fields = ("match_id", "map", "map_epoch", "round", "track_segment", "track_id", "hud_player_id")
    file.writerow({**{k: current[k] for k in fields},
                   "from_s": previous["timestamp_s"], "to_s": current["timestamp_s"],
                   "from_frame": previous["source_frame"], "to_frame": current["source_frame"],
                   "from_zone": a, "to_zone": b, "direct_edge": b in zones[a]["adjacent"]})
    return True


def match_coverage(summary, manifest):
    maps = {}
    for row in summary["rounds"]:
        if "continues_epoch" not in row:
            maps.setdefault(row["map"], []).append(row["round"])
    coverage = []
    for expected in manifest["expected_maps"]:
        name, final = expected["map"], expected["final_score"]
        rounds = maps.get(name, [])
        target_rounds = list(range(1, expected["rounds"]+1))
        observed_score = summary["last_confirmed_score"].get(name)
        coverage.append({"map": name, "rounds_observed": rounds, "rounds_expected": expected["rounds"],
                         "missing_rounds": sorted(set(target_rounds)-set(rounds)),
                         "round_sequence_complete": rounds == target_rounds,
                         "last_hud_score": observed_score, "reference_final_score": final,
                         "final_score_read_from_hud": observed_score == final})
    start, end = manifest["source_window_s"]
    # Headless scheduling accepts the next decoded frame, with at most one sample of boundary slack.
    endpoints_present = abs(summary["first_s"]-start) <= .3 and abs(summary["last_s"]-end) <= .3
    expected_order = [value["map"] for value in manifest["expected_maps"]]
    return {"source_window_s": [start, end], "source_endpoints_present": endpoints_present,
            "map_order_matches": list(maps) == expected_order,
            "all_rounds_present": all(m["round_sequence_complete"] for m in coverage),
            "team_order": manifest["team_order"], "maps": coverage,
            "result_source": manifest["result_source"], "patch_source": manifest["patch_source"]}


def export_match(log_path, output, match_id, video, smoke_patch=None, manifest=None, *, recheck=False,
                 smoke_factor=2.0, one_way_factor=None, refresh_objects=False, expected_map=None):
    smoke_factor, one_way_factor = smoke_weights(smoke_factor, one_way_factor)
    if manifest:
        if video.name != manifest["recording"]:
            raise ValueError(f"Expected recording {manifest['recording']}, got {video.name}")
        if match_id not in (None, manifest["match_id"]) or smoke_patch not in (None, manifest["smoke_patch"]):
            raise ValueError("Match ID and patch must agree with the recording manifest")
        match_id, smoke_patch = manifest["match_id"], manifest["smoke_patch"]
    if not match_id:
        raise ValueError("Choose a match ID or supply a recording manifest")
    durations = ()
    if smoke_patch:
        catalog = Path(__file__).resolve().parents[1] / "config/minimap_smoke_durations.json"
        durations = json.loads(catalog.read_bytes()).get(smoke_patch)
        if durations is None:
            raise ValueError(f"No smoke duration profile for {smoke_patch}")
    output.mkdir(parents=True, exist_ok=False)
    counters = Counter()
    skipped = Counter()
    rounds = {}
    provisional_cards = {}
    roster_by_map = {}
    team_names = {}
    positions_per_player = Counter()
    scores = {}
    confirmed_maps = set()
    smoke_intervals = SmokeIntervals(durations)
    previous_positions = {}
    first, last = None, (-1, -1.0)
    with (
        open_log(log_path) as log,
        (output / "positions.csv").open("w", encoding="utf-8", newline="") as positions_file,
        (output / "samples.csv").open("w", encoding="utf-8", newline="") as samples_file,
        (output / "events.jsonl").open("w", encoding="utf-8") as events_file,
        (output / "zone_transitions.csv").open("w", encoding="utf-8", newline="") as transition_file,
        (output / "smoke_intervals.jsonl").open("w", encoding="utf-8") as smoke_file,
        (output / "abilities.jsonl").open("w", encoding="utf-8") as ability_file,
    ):
        positions = csv.DictWriter(positions_file, fieldnames=POSITION_FIELDS)
        samples = csv.DictWriter(samples_file, fieldnames=(
            "match_id", "map", "map_epoch", "timestamp_s", "source_frame", "phase", "round",
            "round_source", "skip_reason", "raw_crop", "difference", "width_px", "height_px", "smoke_count",
        ))
        transitions = csv.DictWriter(transition_file, fieldnames=(
            "match_id", "map", "map_epoch", "round", "track_segment", "track_id", "hud_player_id",
            "from_s", "to_s", "from_frame", "to_frame", "from_zone", "to_zone", "direct_edge",
        ))
        positions.writeheader()
        samples.writeheader()
        transitions.writeheader()
        previous = None
        resolved = match_samples(log, log_path.parent if refresh_objects else None,
                                 video if refresh_objects or recheck else None, expected_map=expected_map)
        for sample, following in pairwise(chain(resolved, [None])):
            row, number, round_source, reason = sample
            rechecked = {}
            if recheck and previous and following:
                rechecked = recheck_overlaps(log_path.parent, (previous, sample, following))
                counters["rechecked_positions"] += len(rechecked)
            previous = sample
            point = row["source_frame"], row["timestamp_s"]
            if point[0] <= last[0] or point[1] <= last[1]:
                raise ValueError(f"Non-monotonic source frame/PTS {point}")
            first = first or point
            last = point
            counters["samples"] += 1
            scope = {key: row[key] for key in ("map", "map_epoch", "timestamp_s", "source_frame", "phase")}
            scope["match_id"] = match_id
            map_key = row["hud_map"], row["map_epoch"]
            if row["tracked"] and row["map"] == row["hud_map"] and row["hud_map"] not in (None, "unknown"):
                confirmed_maps.add(map_key)
            # A broadcast can already have a stable geometry and roster before the HUD map lock.
            provisional = row["tracked"] and row.get("provisional_map") and row["map"] not in (None, "unknown")
            segment_key = row["map"], row["segment"], number
            for ident, card in row["hud_players"].items():
                if provisional:
                    provisional_cards.setdefault(segment_key, {})[ident] = card
                    roster_by_map.setdefault((row["map"], row["map_epoch"]), {})[ident] = card
                elif map_key in confirmed_maps:
                    roster_by_map.setdefault(map_key, {})[ident] = card
            if row["score_current"] and map_key in confirmed_maps:
                scores[row["hud_map"]] = row["score"]
            evidence = row.get("minimap_evidence", {})
            images = evidence.get("images", {})
            smoke_scope = None
            circles = None
            width, height = (row["minimap_roi_frame_xywh"] or [None, None, None, None])[2:]
            if not reason and row["phase"] == "live":
                if "smoke" in row:
                    circles = [dict(disk, zone=point_zone(row, disk["center"]))
                               for disk in row["smoke"]["circles"] if not disk.get("held")]
                else:
                    circles = evidence.get("smoke_candidates")
            if circles is not None:
                smoke_scope = {key: scope[key] for key in ("match_id", "map", "map_epoch")}
                smoke_scope.update(round=number, track_segment=row["segment"], width_px=width, height_px=height)
                for disk in circles:
                    disk.update(smoke_support(row["map"], (height, width), disk["center"]))
            lineup = roster_by_map.get((row["map"], row["map_epoch"]), {})
            roster_agents = frozenset(card["agent"] for card in lineup.values()) if len(lineup) == 10 else None
            for interval in smoke_intervals.observe(smoke_scope, point[1], point[0], circles or (), roster_agents):
                smoke_file.write(json.dumps(interval, ensure_ascii=False) + "\n")
                counters["smoke_intervals"] += 1
            samples.writerow({**scope, "round": number, "round_source": round_source, "skip_reason": reason,
                              "width_px": width, "height_px": height,
                              "smoke_count": len(circles) if circles is not None else None,
                              "raw_crop": images.get("crop"), "difference": images.get("difference")})
            if row["phase"] in ("live", "preround", "postround") and row["hud_status"] != "rejected_hud":
                for event in row["events"]:
                    if event["type"] == "teams_identified":
                        for team in event["teams"]:
                            team_names[row["map_epoch"], team["team_id"]] = team["name"]
                    if map_key in confirmed_maps or row["tracked"] and row.get("provisional_map"):
                        save_event(events_file, scope, number, event)
                        counters[event["type"]] += 1
                    else:
                        counters["hud_events_without_confirmed_map"] += 1
            if reason:
                skipped[reason] += 1
                previous_positions = {}
                continue
            key = row["map"], row["map_epoch"], number
            previous_round = next(reversed(rounds.values()), None)
            timeline = rounds.setdefault(key, {
                "map": row["map"], "map_epoch": row["map_epoch"], "round": number,
                "provisional": bool(provisional), "first_segment": row["segment"],
                "first_s": row["timestamp_s"], "live_start_event_s": None, "samples": 0, "positions": 0,
            })
            if (not timeline["samples"] and previous_round and previous_round["provisional"] and not provisional
                    and (previous_round["map"], previous_round["first_segment"], previous_round["round"]) == segment_key
                    and 0 < row["timestamp_s"] - previous_round["last_s"] <= .51
                    and not any(e["type"] == "round_started" for e in row["events"])):
                timeline["continues_epoch"] = previous_round["map_epoch"]
            timeline["last_s"] = row["timestamp_s"]
            timeline["samples"] += 1
            for event in row["events"]:
                if event["type"] == "round_started" and event.get("round_number") == number:
                    timeline["live_start_event_s"] = event["timestamp_s"]
            current_positions = {}
            prior_cards = provisional_cards.get(segment_key, {})
            for obs in player_positions(row, scope, lineup, prior_cards, number, rechecked):
                if obs["source_hud_player_id"] != obs["hud_player_id"]:
                    counters["relinked_ids" if obs["hud_player_id"] else "unresolved_old_ids"] += 1
                positions.writerow(obs)
                counters[obs["position_status"] + "_positions"] += 1
                counters["positions_without_hud_id"] += int(obs["hud_player_id"] is None)
                if obs["hud_player_id"] is not None:
                    positions_per_player[row["map"], row["map_epoch"], obs["hud_player_id"]] += 1
                timeline["positions"] += 1
                if obs["position_status"] == "visible" and obs["hud_player_id"] is not None:
                    track_key = (*key, obs["track_segment"], obs["track_id"], obs["hud_player_id"])
                    current_positions[track_key] = obs
                    prior = previous_positions.get(track_key)
                    if prior and save_zone_transition(transitions, prior, obs):
                        counters["zone_transitions"] += 1
            previous_positions = current_positions
            for ability in ability_observations(row):
                save_event(ability_file, scope, number, dict(ability, track_segment=row["segment"]))
                counters["ability_candidates" if ability["type"] == "ability_candidate" else "ability_flags"] += 1
            for smoke in circles or ():
                save_event(events_file, scope, number, {"type": "smoke_candidate", **smoke})
                counters["smoke_candidates"] += 1
        for interval in smoke_intervals.finish():
            smoke_file.write(json.dumps(interval, ensure_ascii=False) + "\n")
            counters["smoke_intervals"] += 1
    if first is None:
        raise ValueError("Empty compact minimap log")
    with (output / "rosters.csv").open("w", encoding="utf-8", newline="") as roster_file:
        writer = csv.DictWriter(roster_file, fieldnames=ROSTER_FIELDS)
        writer.writeheader()
        for (map_name, epoch), cards in roster_by_map.items():
            for ident, card in sorted(cards.items()):
                name = card["name"]
                team = card["team_id"]
                writer.writerow(dict(match_id=match_id, map=map_name, map_epoch=epoch, hud_player_id=ident,
                                     match_player_key=name.strip().casefold() if name else None,
                                     name=name, agent=card["agent"], team_id=team, team_name=team_names.get((epoch, team)),
                                     position_rows=positions_per_player[map_name, epoch, ident]))
    summary = {
        "match_id": match_id, "video": str(video.absolute()), "compact_log": str(log_path.resolve()),
        "movement": write_movements(output, smoke_factor, one_way_factor),
        "objects_refreshed": refresh_objects,
        "smoke_patch": smoke_patch,
        "first_source_frame": first[0], "first_s": first[1], "last_source_frame": last[0], "last_s": last[1],
        "counts": dict(counters), "skipped": dict(skipped), "last_confirmed_score": scores,
        "rounds": list(rounds.values()),
    }
    if manifest:
        summary["coverage"] = match_coverage(summary, manifest)
    (output / "match.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--match-id")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-patch", help="Apply a smoke duration profile for the recording's game patch")
    parser.add_argument("--smoke-factor", type=float, default=2.0,
                        help="Analytical weight for confirmed smoke on the directed graph (1 = neutral)")
    parser.add_argument("--one-way-factor", type=float,
                        help="Weight for a likely one-way (default doubles the surcharge, 3 at normal weight 2)")
    parser.add_argument("--refresh-objects", action="store_true",
                        help="Recompute objects from saved crops or the original recording and minimap checksums")
    parser.add_argument("--manifest", type=Path, help="Recording metadata and reference maps and results")
    parser.add_argument("--recheck-overlaps", action="store_true", help="Verify isolated shared markers using both adjacent portraits")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes()) if args.manifest else None
    summary = export_match(args.log, args.output, args.match_id, args.video, args.smoke_patch, manifest,
                           recheck=args.recheck_overlaps, smoke_factor=args.smoke_factor, one_way_factor=args.one_way_factor,
                           refresh_objects=args.refresh_objects)
    total = sum("continues_epoch" not in r for r in summary["rounds"])
    print(f"{summary['match_id']}: {total} rounds, {summary['counts']['samples']} samples")
