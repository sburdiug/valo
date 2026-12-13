"""Build round-by-round player trajectories and events from a recording."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import cv2

from valo.minimap_export import open_log, sample_rows


OUTPUT_NAMES = ("digest.json", "trajectories.csv", "kills.csv")


def read_rows(path, stop_file=None):
    """Yield compact observations from a plain or compressed tracking log."""
    with open_log(path) as log:
        for row in sample_rows(log):
            if stop_file is not None and Path(stop_file).exists():
                break
            yield row


def _round_key(map_name, map_epoch, number):
    return map_name, map_epoch, number


def _new_round(map_name, map_epoch, number):
    return {
        "map": map_name,
        "map_epoch": map_epoch,
        "round_number": number,
        "start_s": None,
        "end_s": None,
        "start_observed": False,
        "phases": [],
        "score": None,
        "spike_planted": None,
        "kills": [],
        "players": {},
        "_kill_by_id": {},
        "_pending_assists": {},
    }


def _ensure_round(rounds, map_name, map_epoch, number):
    key = _round_key(map_name, map_epoch, number)
    return rounds.setdefault(key, _new_round(map_name, map_epoch, number))


def _ensure_player(round_data, player_id):
    if not player_id:
        return None
    return round_data["players"].setdefault(player_id, {
        "player_id": player_id,
        "name": None,
        "agent": None,
        "team_id": None,
        "trajectory": [],
        "death_s": None,
        "killed_by": None,
        "weapon": None,
        "kills": [],
        "assists": [],
    })


def _merge_identity(player, identity):
    for field in ("name", "agent", "team_id"):
        if identity.get(field) is not None:
            player[field] = identity[field]


def _timestamp(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _record_death(round_data, player_id, timestamp_s, *, killed_by=None, weapon=None):
    player = _ensure_player(round_data, player_id)
    if player is None:
        return
    timestamp_s = _timestamp(timestamp_s)
    if timestamp_s is not None and (player["death_s"] is None or timestamp_s < player["death_s"]):
        player["death_s"] = timestamp_s
    if killed_by and player["killed_by"] is None:
        player["killed_by"] = killed_by
    if weapon and player["weapon"] is None:
        player["weapon"] = weapon


def _actor_key(actor):
    return actor.get("player_id") or (actor.get("name"), actor.get("agent"))


def _merge_assists(current, additions):
    merged = list(current or [])
    known = {_actor_key(actor) for actor in merged}
    for actor in additions or []:
        key = _actor_key(actor)
        if key not in known:
            merged.append(actor)
            known.add(key)
    return merged


def _event_key(event):
    if event.get("event_id") is not None:
        return str(event["event_id"])
    killer = event.get("killer") or {}
    victim = event.get("victim") or {}
    return (event.get("timestamp_s"), _actor_key(killer), _actor_key(victim))


def _consume_event(round_data, event, fallback_round):
    kind = event.get("type")
    timestamp_s = _timestamp(event.get("timestamp_s"))
    number = event.get("round_number")
    if number is None:
        number = fallback_round

    if kind == "round_started":
        round_data["start_observed"] = True
    elif kind == "spike_planted":
        if round_data["spike_planted"] is None or timestamp_s is not None and timestamp_s < round_data["spike_planted"]:
            round_data["spike_planted"] = timestamp_s
    elif kind == "player_died":
        _record_death(round_data, event.get("player_id"), timestamp_s)
    elif kind == "killfeed_elimination":
        event_id = _event_key(event)
        killer = event.get("killer") or {}
        victim = event.get("victim") or {}
        kill = round_data["_kill_by_id"].get(event_id)
        if kill is None:
            kill = {
                "event_id": event.get("event_id"),
                "timestamp_s": timestamp_s,
                "killer": killer,
                "victim": victim,
                "weapon": event.get("weapon"),
                "damage_source": event.get("damage_source"),
                "assists": [],
            }
            round_data["_kill_by_id"][event_id] = kill
            round_data["kills"].append(kill)
        kill["assists"] = _merge_assists(kill["assists"], event.get("assists"))
        if kill.get("weapon") is None:
            kill["weapon"] = event.get("weapon")
        if not kill.get("damage_source"):
            kill["damage_source"] = event.get("damage_source")
        _record_death(round_data, victim.get("player_id"), timestamp_s, killed_by=killer,
                      weapon=event.get("weapon"))
        pending = round_data["_pending_assists"].pop(event_id, [])
        kill["assists"] = _merge_assists(kill["assists"], pending)
    elif kind == "killfeed_assists_updated":
        event_id = _event_key(event)
        kill = round_data["_kill_by_id"].get(event_id)
        if kill is None:
            round_data["_pending_assists"][event_id] = _merge_assists(
                round_data["_pending_assists"].get(event_id, []), event.get("assists"))
        else:
            kill["assists"] = _merge_assists(kill["assists"], event.get("assists"))


def _finish_round(round_data):
    for kill in round_data["kills"]:
        killer = kill.get("killer") or {}
        victim = kill.get("victim") or {}
        killer_player = _ensure_player(round_data, killer.get("player_id"))
        victim_player = _ensure_player(round_data, victim.get("player_id"))
        if killer_player is not None:
            _merge_identity(killer_player, killer)
            killer_player["kills"].append(kill)
        if victim_player is not None:
            _merge_identity(victim_player, victim)
            _record_death(round_data, victim.get("player_id"), kill.get("timestamp_s"),
                          killed_by=killer, weapon=kill.get("weapon"))
        for actor in kill["assists"]:
            assistant = _ensure_player(round_data, actor.get("player_id"))
            if assistant is not None:
                _merge_identity(assistant, actor)
                assistant["assists"].append(kill)
    round_data["kills"].sort(key=lambda kill: (kill.get("timestamp_s") is None, kill.get("timestamp_s") or 0))
    for player in round_data["players"].values():
        player["trajectory"].sort(key=lambda point: point["t"])
        player["kills"].sort(key=lambda kill: (kill.get("timestamp_s") is None, kill.get("timestamp_s") or 0))
        player["assists"].sort(key=lambda kill: (kill.get("timestamp_s") is None, kill.get("timestamp_s") or 0))
    round_data.pop("_kill_by_id")
    round_data.pop("_pending_assists")


def build_digest(rows):
    """Group observations by map, map epoch and round, then attach HUD events."""
    rounds = {}
    skipped_rows = 0
    for row in rows:
        map_name = row.get("map")
        number = row.get("round")
        if not map_name or map_name == "unknown" or number is None:
            skipped_rows += 1
            continue
        map_epoch = row.get("map_epoch")
        round_data = _ensure_round(rounds, map_name, map_epoch, number)
        timestamp_s = _timestamp(row.get("timestamp_s"))
        if timestamp_s is not None:
            if round_data["start_s"] is None or timestamp_s < round_data["start_s"]:
                round_data["start_s"] = timestamp_s
            if round_data["end_s"] is None or timestamp_s > round_data["end_s"]:
                round_data["end_s"] = timestamp_s
        phase = row.get("phase")
        if phase and phase not in round_data["phases"]:
            round_data["phases"].append(phase)
        if phase in ("preround", "pre_round"):
            round_data["start_observed"] = True
        if row.get("score") is not None:
            round_data["score"] = row["score"]

        for player_id, identity in (row.get("hud_players") or {}).items():
            player = _ensure_player(round_data, player_id)
            if player is not None:
                _merge_identity(player, identity)
                if identity.get("state") == "dead":
                    _record_death(round_data, player_id, timestamp_s)

        assigned_events = []
        for event in row.get("events") or []:
            if not isinstance(event, dict):
                continue
            if event.get("map_name") not in (None, map_name):
                continue
            event_number = event.get("round_number")
            event_round = round_data if event_number is None or event_number == number else _ensure_round(
                rounds, map_name, map_epoch, event_number)
            event_time = _timestamp(event.get("timestamp_s"))
            if event_time is not None:
                if event_round["start_s"] is None or event_time < event_round["start_s"]:
                    event_round["start_s"] = event_time
                if event_round["end_s"] is None or event_time > event_round["end_s"]:
                    event_round["end_s"] = event_time
            if event.get("type") == "round_started":
                event_round["start_observed"] = True
            assigned_events.append((event_round, event))
        for event_round, event in assigned_events:
            _consume_event(event_round, event, number)
            if event.get("type") == "spike_planted" and event_round["spike_planted"] is None:
                event_round["spike_planted"] = _timestamp(event.get("timestamp_s"))

        for track in (row.get("with_hud") or []):
            if (track.get("kind") != "player" or track.get("status") not in ("visible", "merged")
                    or not track.get("player_id") or not isinstance(track.get("center"), (list, tuple))
                    or len(track["center"]) != 2):
                continue
            player = _ensure_player(round_data, track["player_id"])
            if player is None or player["death_s"] is not None and timestamp_s is not None and timestamp_s > player["death_s"]:
                continue
            point = {
                "t": timestamp_s,
                "x": track["center"][0],
                "y": track["center"][1],
                "zone": track.get("zone"),
                "status": track["status"],
                "source": track.get("source") or "with_hud",
            }
            if timestamp_s is not None and not any(existing["t"] == timestamp_s for existing in player["trajectory"]):
                player["trajectory"].append(point)

    for round_data in rounds.values():
        _finish_round(round_data)
    maps = {}
    for (map_name, _, _), round_data in rounds.items():
        maps.setdefault(map_name, {"rounds": []})["rounds"].append(round_data)
    for map_data in maps.values():
        map_data["rounds"].sort(key=lambda item: (str(item["map_epoch"]), item["round_number"]))
    return {"maps": maps, "skipped_rows": skipped_rows}


def _output_paths(output_dir):
    output_dir = Path(output_dir)
    return {name: output_dir / name for name in OUTPUT_NAMES}


def ensure_outputs_available(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = [path for path in _output_paths(output_dir).values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing output: {existing[0]}")


def write_outputs(digest, output_dir):
    """Write the JSON digest and flat trajectory/kill CSVs without overwriting."""
    output_dir = Path(output_dir)
    paths = _output_paths(output_dir)
    ensure_outputs_available(output_dir)
    with paths["digest.json"].open("x", encoding="utf-8", newline="\n") as file:
        json.dump(digest, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")

    with paths["trajectories.csv"].open("x", encoding="utf-8", newline="") as file:
        fields = ("map", "map_epoch", "round", "player_id", "player", "t", "x", "y", "zone", "status", "source")
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for map_name, map_data in digest["maps"].items():
            for round_data in map_data["rounds"]:
                for player in round_data["players"].values():
                    for point in player["trajectory"]:
                        writer.writerow({"map": map_name, "map_epoch": round_data["map_epoch"],
                                         "round": round_data["round_number"], "player_id": player["player_id"],
                                         "player": player["name"], **point})

    with paths["kills.csv"].open("x", encoding="utf-8", newline="") as file:
        fields = ("map", "map_epoch", "round", "event_id", "timestamp_s", "killer_id", "killer",
                  "victim_id", "victim", "weapon", "assists")
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for map_name, map_data in digest["maps"].items():
            for round_data in map_data["rounds"]:
                for kill in round_data["kills"]:
                    killer, victim = kill["killer"], kill["victim"]
                    writer.writerow({"map": map_name, "map_epoch": round_data["map_epoch"],
                                     "round": round_data["round_number"], "event_id": kill["event_id"],
                                     "timestamp_s": kill["timestamp_s"], "killer_id": killer.get("player_id"),
                                     "killer": killer.get("name"), "victim_id": victim.get("player_id"),
                                     "victim": victim.get("name"), "weapon": kill["weapon"],
                                     "assists": json.dumps(kill["assists"], ensure_ascii=False)})
    return paths


def video_duration(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open recording: {path}")
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(frame_count) or not math.isfinite(fps) or frame_count <= 0 or fps <= 0:
            raise ValueError(f"Cannot determine recording duration: {path}")
        return frame_count / fps
    finally:
        capture.release()


def run_pass(video, out_dir, start, duration, sample_fps, player_detector=None, stop_file=None):
    """Run the existing headless tracker once and return its compact log path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    event_log = out_dir / "tracks.jsonl.gz"
    if event_log.exists():
        raise FileExistsError(f"Refusing to overwrite existing tracking log: {event_log}")
    command = [sys.executable, "-m", "valo.stream_hud", str(Path(video)),
               "--minimap-tracking", "--tracks-only", "--event-log", str(event_log),
               "--start", str(start), "--duration", str(duration), "--sample-fps", str(sample_fps)]
    if player_detector:
        command.extend(("--player-detector", player_detector))
    if stop_file:
        command.extend(("--stop-file", str(Path(stop_file))))
    subprocess.run(command, check=True)
    return event_log


def main(argv=None):
    parser = argparse.ArgumentParser(description="Split a recording into round trajectories and events.")
    parser.add_argument("video", nargs="?", type=Path, help="recording to analyze")
    parser.add_argument("--from-log", type=Path, help="reuse an existing tracks-only JSONL log")
    parser.add_argument("--output", type=Path, required=True, help="directory for digest.json and CSV outputs")
    parser.add_argument("--start", type=float, default=0, help="recording offset in seconds")
    parser.add_argument("--duration", type=float, help="analysis duration in seconds; defaults to video end")
    parser.add_argument("--sample-fps", type=float, default=4, help="analysis sampling rate")
    parser.add_argument("--stop-file", type=Path, help="stop the video pass and save a partial digest")
    parser.add_argument("--player-detector", choices=("classical", "heatmap-cpu", "heatmap-cuda",
                                                        "hybrid-cpu", "hybrid-cuda"))
    args = parser.parse_args(argv)

    if (args.video is None) == (args.from_log is None):
        parser.error("provide VIDEO or --from-log, but not both")
    if args.start < 0 or not math.isfinite(args.start) or args.sample_fps <= 0 or not math.isfinite(args.sample_fps):
        parser.error("--start must be non-negative and --sample-fps must be positive")
    ensure_outputs_available(args.output)
    if args.from_log:
        if not args.from_log.is_file():
            parser.error(f"tracking log does not exist: {args.from_log}")
        source = args.from_log
    else:
        if not args.video.is_file():
            parser.error(f"recording does not exist: {args.video}")
        duration = args.duration
        if duration is None:
            duration = video_duration(args.video) - args.start
        if duration <= 0 or not math.isfinite(duration):
            parser.error("--duration must be positive and the recording must contain time after --start")
        source = run_pass(args.video, args.output, args.start, duration, args.sample_fps,
                          args.player_detector, args.stop_file)
    digest = build_digest(read_rows(source, args.stop_file if args.from_log else None))
    write_outputs(digest, args.output)


if __name__ == "__main__":
    main()