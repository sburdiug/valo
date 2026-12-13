"""Compact per-sample records for streaming match datasets."""

from contextlib import contextmanager
import gzip
import hashlib
import json
from math import isclose
from pathlib import Path
from types import SimpleNamespace

import cv2

from valo.log_limits import checked_lines, check_size


@contextmanager
def _read_log(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        yield checked_lines(stream)


def open_log(path, mode="r"):
    path = Path(path)
    if mode == "r":
        return _read_log(path)
    if mode not in ("w", "x"):
        raise ValueError("Expected r, w or x log mode")
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", compresslevel=3, encoding="utf-8", newline="\n")
    return path.open(mode, encoding="utf-8")


class HudFrames:
    """Round economy reads the roster and then the rounds, in two bounded-memory passes."""
    def __init__(self, path):
        self.path = path

    def __iter__(self):
        with open_log(self.path) as log:
            for line in log:
                if '"hud_observation"' in line:
                    row = json.loads(line)
                    if row.get("type") == "hud_observation":
                        yield row


def sample_rows(log):
    """Read tracks-only rows or pair each GUI minimap with its own HUD reading."""
    hud = None
    total = 0
    for number, line in enumerate(log, 1):
        # Also bound callers supplying their own iterable of JSON strings.
        size = len(line) if isinstance(line, bytes) or line.isascii() else len(line.encode("utf-8"))
        total += size
        check_size(size, total)
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at line {number}. Finish writing the sample first.") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Line {number}: expected compact --tracks-only schema")
        if "type" not in record:
            yield record
            continue
        if record["type"] == "hud_observation":
            hud = record
        if record["type"] != "minimap_observation":
            continue
        if "source_frame" not in record:
            raise ValueError("This legacy preview lacks source frame numbers. Use a new run or --tracks-only.")
        if hud and hud["timestamp_s"] != record["timestamp_s"]:
            raise ValueError("HUD and minimap timestamps disagree")
        tracking = record.get("tracking") or dict(
            segment=None, tracked=False, skip_reason="tracking_disabled", method=None,
            timing_ms={}, candidates=[], with_hud=[], without_hud=[])
        row = compact_observation(SimpleNamespace(**record), tracking, hud, record["analysis_ms"],
                                  source_frame=record["source_frame"], roi=record["minimap_roi_frame_xywh"])
        if hud and "hud_context" in hud:
            row["hud_context"] = hud["hud_context"]
        if tracking.get("excluded_map"):
            row["excluded_map"] = tracking["excluded_map"]
        hud = None
        yield row


def source_sample(video, number, timestamp_s):
    """Verify the exact PTS even when an average-FPS seek drifts from a sequential decode."""
    expected_index = number
    for prop, value in ((cv2.CAP_PROP_POS_FRAMES, number), (cv2.CAP_PROP_POS_MSEC, timestamp_s*1000)):
        if not video.set(prop, value):
            continue
        ok, frame = video.read()
        pts = video.get(cv2.CAP_PROP_POS_MSEC)/1000
        # A timestamp seek can land one frame early on a cut VOD. Keep both exact checks below.
        if prop == cv2.CAP_PROP_POS_MSEC and ok and 1e-5 < timestamp_s-pts < .05:
            ok, frame = video.read()
            pts = video.get(cv2.CAP_PROP_POS_MSEC)/1000
        if ok and isclose(pts, timestamp_s, abs_tol=1e-5, rel_tol=0):
            index = int(video.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            if index != expected_index:
                raise ValueError(f"Source frame index mismatch at frame {number}")
            return frame, pts, index
        if ok and prop == cv2.CAP_PROP_POS_FRAMES:
            # The timestamp retry must account for the measured drift exactly.
            expected_index = number + round((timestamp_s-pts)*video.get(cv2.CAP_PROP_FPS))
    raise ValueError(f"Source PTS mismatch at frame {number}")


def video_crops(rows, video_path):
    """Rebuild missing review images from the recording in a single forward pass."""
    video = None
    try:
        for row in rows:
            if (not row.get("crop_sha256") or not row["tracked"] or
                    row.get("minimap_evidence", {}).get("images", {}).get("crop")):
                yield row
                continue
            number, pts = row["source_frame"], row["timestamp_s"]
            if video is None:
                video = cv2.VideoCapture(str(video_path))
                if not video.isOpened():
                    raise OSError(f"Cannot reopen recording for minimap checks: {video_path}")
            # Use the sequential decoder between nearby samples, seek across long gaps.
            frame = None
            if 0 < pts - video.get(cv2.CAP_PROP_POS_MSEC)/1000 <= 1:
                while video.grab():
                    current = video.get(cv2.CAP_PROP_POS_MSEC)/1000
                    if current >= pts - 1e-5:
                        if abs(current - pts) <= 1e-5:
                            _, frame = video.retrieve()
                        break
            if frame is None:
                frame, _, _ = source_sample(video, number, pts)
            x, y, w, h = row["minimap_roi_frame_xywh"]
            crop = frame[y:y+h, x:x+w].copy()
            if hashlib.sha256(crop.tobytes()).hexdigest() != row["crop_sha256"]:
                raise ValueError(f"Minimap checksum differs from source frame {number}")
            row["_source_crop"] = crop
            yield row
    finally:
        if video is not None:
            video.release()


def compact_observation(observation, tracking, hud, analysis_ms, *, source_frame, roi):
    if tracking is None:
        raise ValueError("Compact export requires minimap tracking")
    fields = ("kind", "subtype", "team", "heatmap_team", "agent", "center", "bbox", "endpoints", "source",
              "observer_highlight", "line_color")
    hud = hud or {}
    clock = hud.get("tracking") or {}
    players = {}
    if hud.get("status") != "rejected_hud" and not clock.get("identity_suspended"):
        for card in hud.get("players", ()):
            confirmed = card.get("confirmed") or {}
            if confirmed.get("player_id"):
                players[confirmed["player_id"]] = {key: confirmed.get(key) for key in
                                                   ("agent", "name", "team_id", "state")}
    return {
        "timestamp_s": observation.timestamp_s, "source_frame": source_frame,
        **({"crop_sha256": tracking["crop_sha256"]} if "crop_sha256" in tracking else {}),
        "minimap_roi_frame_xywh": list(roi) if roi is not None else None,
        "map": tracking.get("tracking_map") or observation.map_name,
        "hud_map": observation.map_name, "provisional_map": bool(tracking.get("provisional_map")),
        "mode": observation.mode, "phase": tracking.get("phase"), "phase_policy": tracking.get("phase_policy"),
        "round": clock.get("round_from_score"), "hud_round": (hud.get("scoreboard") or {}).get("round_number"),
        "score": clock.get("confirmed_score"), "score_current": bool(clock.get("score_current")),
        "map_epoch": clock.get("map_epoch"), "hud_status": hud.get("status"), "hud_players": players,
        "hud_side_colors": hud.get("side_colors") or {},
        "hud_team_sides": clock.get("team_sides") or {},
        **({"utility": tracking["utility"]} if "utility" in tracking else {}),
        **({"smoke": tracking["smoke"]} if "smoke" in tracking else {}),
        "observer_player_id": hud.get("observer_player_id"),
        "spike_carrier_player_id": hud.get("spike_carrier_player_id"),
        "carrier_badge": tracking.get("carrier_badge"),
        "segment": tracking["segment"], "tracked": tracking["tracked"], "skip_reason": tracking["skip_reason"],
        "method": tracking["method"], "confirm_frames": tracking.get("confirm_frames", 1),
        "player_detector": tracking.get("player_detector", "classical"),
        "analysis_ms": analysis_ms, "timing_ms": tracking["timing_ms"],
        "candidates": [{k:c[k] for k in fields if k in c} for c in tracking["candidates"]],
        **({"minimap_evidence": tracking["minimap_evidence"]} if "minimap_evidence" in tracking else {}),
        "with_hud": tracking["with_hud"], "without_hud": tracking["without_hud"],
        "events": hud.get("events", []),
    }
