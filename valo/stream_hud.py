"""Play sampled VOD frames through the HUD gate and emit state changes.

Example:
  python -m valo.stream_hud data/raw/match.mp4 --sample-fps 4 --show
  Add --minimap-tracking to compare reference-difference tracks with and without HUD evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from bisect import bisect_left
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import lru_cache
from math import dist
from pathlib import Path

import cv2
import numpy as np

from valo.hud_gate import HUDGate, Observation
from valo.hud_analyzer import HUDAnalyzer
from valo.hud_context import ContextFilter, HZ, context_result
from valo.hud_recognition import TextOCR
from valo.preview_audio import PreviewAudio
from valo.preview_controls import KEYS, LEFT, RIGHT, Layers, seek_frames
from valo.hud_state import HUDSlotTracker, confirmed_tracking_round, format_hud_event, run_json
from valo.hud_abilities import DEFAULT_CATALOG
from valo.hud_equipment import DEFAULT_WEAPONS
from valo.map_identifier import MapStateTracker
from valo.minimap_crop import shape_minimap
from valo.minimap_difference import PLAYER_DETECTORS
from valo.minimap_export import HudFrames, compact_observation, open_log
from valo.minimap_route_graph import route_graph
from valo.minimap_team_preview import PlayerTrails, line as trail_line
from valo.minimap_utility import UtilityTracker
from valo.minimap_smoke import SmokePresence


def recover_minimap(frame, roi, identifier):
    """Only recover a card-less crop when its static map edges identify it."""
    x, y, width, height = roi
    image = frame[y:y+height, x:x+width]
    if image.shape[:2] != (height, width):
        return None, None
    prediction = identifier.predict(image)
    if prediction.label == "unknown":
        return None, None
    return image, prediction


def buy_geometry(score, margin):
    return score is not None and margin is not None and score >= .50 and margin >= .15


def minimap_hud_snapshot(snapshot, phase, phase_policy):
    if not snapshot or snapshot.get("status") == "rejected_hud":
        return None
    if phase_policy == "visible" and phase == "preround":
        # Held deaths and kill rows belong to the previous round.
        if "players" in snapshot:
            players = [{**p, "confirmed": {**(p.get("confirmed") or {}), "state": None}}
                       for p in snapshot["players"]]
            return {**snapshot, "players": players, "events": []}
        return {**snapshot, "roster": [{**r, "state": None} for r in snapshot.get("roster", [])], "events": []}
    return snapshot


class FinalScoreMapBreak:
    """Release the old map lock if a confirmed final score is followed by a fresh buy phase."""

    def __init__(self):
        self.final_at_s = None

    def observe(self, observation, hud):
        if not hud or hud.get("status") == "rejected_hud":
            return False
        read = hud.get("tracking") or {}
        score = read.get("confirmed_score")
        t = observation.timestamp_s
        if (observation.mode == "round_win" and read.get("score_current") and score
                and max(score) >= 13 and abs(score[0]-score[1]) >= 2
                and (hud.get("scoreboard") or {}).get("round_number") == sum(score)):
            self.final_at_s = t
        if (self.final_at_s is None or t-self.final_at_s < 3 or observation.mode != "pre_round_hud"
                or not read.get("score_current") or score != [0, 0]
                or "score_zero_reset" not in read.get("reset_reasons", ())):
            return False
        self.final_at_s = None
        return True


class MinimapSession:
    """Apply identical crop and broadcast-cut rules in live and saved-run analysis."""

    def __init__(self, method="motion", compare_trackers=False, phase_policy="visible", confirm_frames=1,
                 player_detector="classical"):
        from valo.minimap_tracking import MinimapTracking
        self.tracker = MinimapTracking(method=method, compare_trackers=compare_trackers, confirm_frames=confirm_frames,
                                       player_detector=player_detector)
        self.segment = 0
        self.in_play = False
        self.provisional_map = None
        if phase_policy not in ("visible", "live-only"):
            raise ValueError(f"Unknown minimap phase policy: {phase_policy}")
        self.phase_policy = phase_policy
        self.phase = None
        self.geometry_votes = MapStateTracker(3, 8)
        self.map_reads = deque(maxlen=4)
        self.utility = UtilityTracker()
        self.smoke = SmokePresence()

    def clear_map_lock(self):
        self.provisional_map = None
        self.geometry_votes = MapStateTracker(3, 8)
        self.map_reads.clear()

    def restart(self):
        # A new segment resets the track sets without reloading the detector.
        self.segment += 1
        self.in_play = False
        self.phase = None
        self.clear_map_lock()
        self.utility = UtilityTracker()
        self.smoke.reset()

    def should_recover(self, mode):
        return mode in ("invalid_hud", "live_hud", "1v1clutch_hud") or (
            self.phase_policy == "visible" and mode in ("pre_round_hud", "round_win"))

    def observe(self, image, timestamp_s, mode, map_name, candidate, hud, score=None, margin=None):
        phase = {"pre_round_hud": "preround", "round_win": "postround",
                 "live_hud": "live", "1v1clutch_hud": "live"}.get(mode)
        boundary = None
        if self.phase_policy == "live-only" and mode in ("pre_round_hud", "round_win") and self.in_play:
            self.segment += 1
            self.in_play = False
        elif self.phase_policy == "visible" and phase:
            if phase == "preround" and self.phase in ("live", "postround"):
                boundary = "new_preround"
            elif phase == "live" and self.phase == "postround":
                boundary = "postround_cut"
            if boundary:
                self.segment += 1
            self.phase = phase
        reason = None
        confirmed = map_name not in (None, "", "unknown")
        strong = score is not None and score >= .75 and margin is not None and margin >= .40
        corroborated = score is not None and score >= .60 and margin is not None and margin >= .30
        # EMEA buy overlays weaken the static edges even on a visible map.
        # Count only current, agreeing crops, never the map held from last round.
        buy = phase == "preround"
        if self.map_reads:
            previous_t, previous_map = self.map_reads[-1]
            if boundary or candidate != previous_map or not 0 < timestamp_s-previous_t <= (.375 if buy else .51):
                self.map_reads.clear()
        if (self.phase_policy == "visible" and image is not None and candidate not in (None, "", "unknown")
                and score is not None and margin is not None
                and ((phase == "live" and not confirmed and margin > 0)
                     or (buy and buy_geometry(score, margin) and (not confirmed or candidate == map_name)))):
            self.map_reads.append((timestamp_s, candidate))
        else:
            self.map_reads.clear()
        repeated = len(self.map_reads) == self.map_reads.maxlen
        voted = self.geometry_votes.update(candidate if strong and image is not None else "unknown")
        early = phase == "live" or (self.phase_policy == "visible" and
                (phase in ("preround", "postround") or mode == "invalid_hud" and voted == candidate))
        provisional = (not confirmed and image is not None and early
                       and candidate not in (None, "", "unknown") and self.provisional_map in (None, candidate)
                       and (strong or repeated))
        if provisional:
            self.provisional_map = candidate
        elif confirmed:
            self.provisional_map = map_name
        effective = candidate if provisional else map_name
        if image is None:
            reason = "missing_minimap"
        elif (not provisional and not confirmed) or candidate != effective:
            reason = "waiting_for_confirmed_map"
        elif self.phase_policy == "live-only" and phase in ("preround", "postround"):
            reason = "round_boundary"
        elif self.phase_policy == "visible" and phase != "live" and not (corroborated or buy and repeated):
            reason = "weak_current_geometry"
        snapshot = None
        def accepted_hud():
            nonlocal snapshot
            snapshot = minimap_hud_snapshot(hud() if callable(hud) else hud, phase, self.phase_policy)
            return snapshot
        observation = self.tracker.observe(image if reason is None else None, effective,
                                           timestamp_s, accepted_hud, round_key=self.segment)
        if reason is None and self.tracker.difference_mask is None:
            reason = "no_confirmed_reference"
        if reason is None:
            self.in_play = True
        if provisional:
            observation["diagnostics"].append("provisional_map_from_static_edges" if strong
                                              else f"provisional_map_from_repeated_{phase}_geometry")
        if boundary:
            observation["diagnostics"].append(boundary)
        observation.update(tracked=reason is None, skip_reason=reason, segment=self.segment,
                           tracking_map=effective, provisional_map=provisional, phase=phase,
                           phase_policy=self.phase_policy)
        objects_started = time.perf_counter()
        if snapshot and reason is None:
            utility = self.utility.observe(image, observation, snapshot)
            if utility:
                observation["utility"] = utility
        if reason is None and phase in ("live", "preround"):
            clock = (snapshot or {}).get("tracking") or {}
            scope = effective, self.segment, clock.get("map_epoch"), clock.get("round_from_score")
            observation["smoke"] = self.smoke.observe(image, self.tracker.detector.reference,
                                                       timestamp_s, scope, observation["with_hud"])
            timing = observation["timing_ms"]
            timing["objects"] = (time.perf_counter() - objects_started) * 1000
            timing["total"] += timing["objects"]
        else:
            self.smoke.reset()
        return observation


class HUDStateTracker:
    """Keep the last confirmed HUD state through inconclusive frames."""

    def __init__(self, killfeed_roi=None) -> None:
        self.confirmed_mode: str | None = None
        self.confirmed_phase: str | None = None
        self.missing = False
        self.killfeed_roi = killfeed_roi
        self.killfeed_events = {}

    def record_event(self, event):
        if event['type'] not in ('killfeed_elimination', 'killfeed_assists_updated'):
            return False
        self.killfeed_events[event['event_id']] = event
        if len(self.killfeed_events) > 6:
            del self.killfeed_events[next(iter(self.killfeed_events))]
        return True

    def update(self, observation: Observation) -> dict | None:
        if observation.mode in ("invalid_hud", "context_only"):
            if self.missing:
                return None
            self.missing = True
            return {"type": "hud_observation_missing", "last_confirmed_mode": self.confirmed_mode, "last_confirmed_phase": self.confirmed_phase, **asdict(observation)}
        self.missing = False
        self.confirmed_mode = observation.mode
        if observation.phase == self.confirmed_phase:
            return None
        previous_phase = self.confirmed_phase
        self.confirmed_phase = observation.phase
        return {"type": "phase_changed", "previous_phase": previous_phase, **asdict(observation)}


@lru_cache(maxsize=2048)
def fitted_label(text, width):
    scale = .4
    while cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > width-8 and scale > .32:
        scale -= .02
    full_text = text
    while full_text and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > width-8:
        full_text = full_text[:-1]
        text = full_text + "..."
    return text, scale


def debug_label(display, text, x, y, width, color):
    """Keep a readable label within its card instead of extending into gameplay."""
    text, scale = fitted_label(text, width)
    cv2.rectangle(display, (x, y), (x+width-1, y+15), (20, 20, 20), -1)
    cv2.putText(display, text, (x+4, y+12), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


@dataclass
class RoutePoint:
    time: float
    center: tuple
    zone: str | None
    status: str
    source: str
    connected: bool


INFERRED_COLOR = (95, 205, 255)


def current_overlap(row, timestamp_s):
    hypothesis = row.get('overlap_hypothesis')
    if (row['status'] == 'missing' and not row.get('end_reason') and hypothesis
            and hypothesis['group_observed_s'] == timestamp_s):
        return hypothesis
    return None


class PreviewRoutes:
    def __init__(self, sample_fps):
        self.max_gap = 1.5 / sample_fps
        self.scope = self.time = self.round = None
        self.points, self.labels, self.colors, self.last_seen = {}, {}, {}, {}
        self.trails = PlayerTrails()
        self.cache = None

    def observe(self, tracking, hud):
        map_name = tracking['tracking_map']
        if self.scope and map_name in (None, '', 'unknown'):
            map_name = self.scope[0]
        scope = map_name, tracking['segment']
        t = tracking['timestamp_s']
        number = confirmed_tracking_round(hud)
        reset = (scope != self.scope or 'tracking_reset' in tracking.get('diagnostics', ())
                 or self.time is not None and t <= self.time
                 or number is not None and self.round is not None and number != self.round
                 or any(p.get('end_reason') == 'confirmed_round_change' for p in tracking['with_hud']))
        if reset:
            self.points.clear()
            self.labels.clear()
            self.colors.clear()
            self.last_seen.clear()
            self.round = self.time = None
        if number is not None:
            self.round = number
        if tracking['tracked']:
            graph = route_graph(scope[0])
            for row in tracking['with_hud']:
                if row['kind'] != 'player' or row.get('end_reason'):
                    continue
                key = row['id']
                status = row['status']
                overlap = current_overlap(row, t)
                if status == 'missing':
                    last_seen = overlap['last_observed_s'] if overlap else row.get('last_seen_s')
                    if last_seen is not None:
                        self.last_seen[key] = last_seen
                    if overlap is None:
                        continue
                elif status in ('visible', 'merged', 'ambiguous'):
                    self.last_seen[key] = row.get('last_seen_s', t)
                else:
                    continue
                path = self.points.setdefault(key, [])
                connected = bool(path and path[-1].time == self.time and t-self.time <= self.max_gap
                                 and row.get('reacquired_after_s') is None
                                 and (overlap or path[-1].status != 'inferred'))
                position = overlap or row
                zone = position.get('zone')
                if connected and graph and zone in graph['zones'] and path[-1].zone in graph['zones']:
                    previous_zone = path[-1].zone
                    connected = zone == previous_zone or zone in graph['zones'][previous_zone]['adjacent']
                path.append(RoutePoint(t, tuple(map(round, position['center'])), zone,
                                       'inferred' if overlap else status,
                                       'overlap_hypothesis' if overlap else row.get('position_source', 'candidate'), connected))
                self.labels[key] = row.get('agent') or f'Track {key}'
                tint = row.get('color')
                self.colors[key] = tuple(bytes.fromhex(tint[1:])[::-1]) if tint else (175, 175, 175)
        self.trails.observe(self, tracking, hud, reset)
        self.scope, self.time, self.cache = scope, t, None
        return reset

    def render(self, image, pinned, linked_only=False):
        key = pinned[2] if pinned and pinned[:2] == self.scope else None
        h, w = image.shape[:2]
        if self.cache is None or self.cache[0] != (key, h, w, linked_only):
            layer = np.zeros_like(image)
            summary = None
            for track_id, path in self.points.items():
                if key is not None and track_id != key:
                    continue
                segments = self.trails.segments.get(track_id)
                if linked_only and segments is None:
                    continue
                start = 0 if key is not None or segments is not None else bisect_left(path, self.time-4, key=lambda p:p.time)
                if start == len(path):
                    continue
                color = self.colors[track_id]
                if key is not None:
                    graph = route_graph(self.scope[0])
                    latest = path[-1]
                    current_inference = latest.status == 'inferred' and latest.time == self.time
                    zone = latest.zone if latest.status != 'inferred' or current_inference else None
                    if graph and graph['size'] == [w,h] and zone in graph['zones']:
                        outlines = graph['zones'][zone]['outlines']
                        cv2.polylines(layer, [np.asarray(p, np.int32) for p in outlines], True,
                                      tuple(c//2 for c in (INFERRED_COLOR if current_inference else color)), 1)
                    zones = deque(maxlen=5)
                    for point in path:
                        if zones and not point.connected and zones[-1] != '...':
                            zones.append('...')
                        name = point.zone or '?'
                        if not zones or zones[-1] != name:
                            zones.append(name)
                    summary = f"{self.labels[key]} #{key} | {' > '.join(zones)}"
                    if current_inference:
                        summary += ' | inferred overlap'
                    last_seen = self.last_seen.get(key)
                    if last_seen is not None and last_seen != self.time:
                        summary += f" | last seen {last_seen:.2f}s"
                if segments is None:
                    draw_route(layer, path[start:], color)
                else:
                    for a,b,style in segments:
                        trail_line(layer, a, b, color, style)
            self.cache = (key,h,w,linked_only), layer, cv2.cvtColor(layer, cv2.COLOR_BGR2GRAY), summary
        _, layer, mask, summary = self.cache
        cv2.copyTo(layer, mask, image)
        return summary


def draw_route(image, path, color):
    previous = None
    phase = 0.
    dash_style = None
    for index, point in enumerate(path):
        end = point.center
        if previous is None or not point.connected:
            if point.status != 'inferred':
                cv2.circle(image, end, 1, color, -1)
            phase = 0.
            dash_style = None
        elif previous.center != end:
            start = previous.center
            if previous.status == point.status == 'visible':
                cv2.line(image, start, end, color, 1)
                phase = 0.
                dash_style = None
            else:
                # Carry dash phase across short consecutive steps as well as long ones.
                inferred = point.status == 'inferred' or previous.status == 'inferred'
                if inferred != dash_style:
                    phase = 0.
                dash_style = inferred
                dash, period = (6, 11) if inferred else (4, 8)
                length = dist(start, end)
                offset = -phase
                while offset < length:
                    lo, hi = max(0.,offset), min(length,offset+dash)
                    if hi > lo:
                        a, b = [tuple(round(x+(y-x)*d/length) for x,y in zip(start,end)) for d in (lo,hi)]
                        cv2.line(image, a, b, INFERRED_COLOR if inferred else color, 1)
                    offset += period
                phase = (phase+length) % period
        if point.status == 'inferred':
            following = path[index+1] if index+1 < len(path) else None
            if not point.connected or not following or not following.connected or following.status != 'inferred':
                cv2.drawMarker(image, end, INFERRED_COLOR, cv2.MARKER_DIAMOND, 4, 1)
        previous = point


def preview_roi(roi, enlarged, shape):
    x,y,w,h = roi
    if enlarged:
        # Leave room for the first player card below the map in the 1080p HUD.
        scale = min(1.3, (shape[1]-x)/w, (shape[0]-y)/h)
        w,h = round(w*scale), round(h*scale)
    return x,y,w,h


def preview_tracks(tracking, linked_only):
    rows = tracking.get('with_hud', ())
    if not linked_only:
        return rows
    return [r for r in rows if r['kind'] == 'player' and r.get('agent') and r.get('player_id')
            and not r.get('end_reason')]


def select_preview_track(minimap, px, py, pinned, displayed_roi=None, linked_only=False):
    tracking = minimap.get('tracking') or {}
    x,y,w,h = minimap['roi']
    _,_,dw,dh = displayed_roi or minimap['roi']
    if not (x <= px < x+dw and y <= py < y+dh):
        return pinned
    px, py = x+(px-x)*w/dw, y+(py-y)*h/dh
    if not tracking.get('tracked'):
        return None
    choices = []
    for row in preview_tracks(tracking, linked_only):
        if row['kind'] != 'player' or row.get('end_reason'):
            continue
        overlap = current_overlap(row, tracking['timestamp_s'])
        if row['status'] == 'missing' and overlap is None:
            continue
        cx, cy = (overlap or row)['center']
        choices.append(((cx+x-px)**2+(cy+y-py)**2, row['id']))
    choices.sort()
    if not choices or choices[0][0] > 12**2:
        return None
    tied = [(tracking['tracking_map'], tracking['segment'], k) for d,k in choices if d == choices[0][0]]
    index = tied.index(pinned)+1 if pinned in tied else 0
    return tied[index] if index < len(tied) else None


def draw_utility(image, utility, smokes=()):
    for candidate in utility.get("candidates", ()):
        color = (180, 255, 125) if candidate["color"] == "teal" else (110, 150, 255)
        if "endpoints" in candidate:
            a, b = candidate["endpoints"]
            cv2.line(image, a, b, color, 1, cv2.LINE_AA)
            if "continuation" in candidate:
                cv2.line(image, *candidate["continuation"], color, 1, cv2.LINE_AA)
            x, y = a
        else:
            x, y = candidate["center"]
            cv2.rectangle(image, (x-10, y-10), (x+10, y+10), (25,25,25), 3)
            cv2.rectangle(image, (x-10, y-10), (x+10, y+10), color, 1)
        label = candidate["ability"] + "?"
        width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .37, 1)[0][0]
        left, top = min(x+10, image.shape[1]-width-2), max(12, y-10)
        # A camera next to a smoke can otherwise put its name across the circle.
        for disk in smokes:
            cx, cy = disk["center"]
            r = disk["radius_px"]
            if left-r <= cx <= left+width+r and top-10-r <= cy <= top+r and y+17 < image.shape[0]:
                top = y+14
                break
        origin = left, top
        for ink, width in (((30, 30, 30), 3), (color, 1)):
            cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .37, ink, width, cv2.LINE_AA)


def draw_smokes(image, disks):
    for disk in disks:
        held = disk.get("held", False)
        raised = not held and disk.get("smoke_kind") == "one_way_candidate"
        label = "SMK?" if held else "1W?" if raised else "SMK"
        color = (62, 165, 255) if raised else (250, 250, 250)
        center = disk["center"]
        radius = round(disk["radius_px"])
        for ink, width in (((25,25,25), 3), (color, 1)):
            cv2.circle(image, center, radius, ink, width, cv2.LINE_AA)
            # Keep the centre available for portraits and the one-way support outline.
            origin = min(max(0, center[0]-11), image.shape[1]-26), max(10, center[1]-radius-3)
            cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX,
                        .36, ink, width, cv2.LINE_AA)
        if raised and disk.get("support_polygon") is not None:
            cv2.polylines(image, [np.rint(disk["support_polygon"]).astype(np.int32)], True, color, 1, cv2.LINE_AA)


def draw(frame, timestamp_s: float, observation: Observation, tracker: HUDStateTracker, minimap=None, analysis_ms=None, video_fps=None, analysis_fps=None, hud=None, event_lines=(), pinned=None, routes=None, *, enlarged=False, trails=True, linked_only=False, show_utility=False, show_one_way=False, show_players=True, show_smokes=None):
    display = frame.copy()
    if show_smokes is None:
        show_smokes = show_utility
    route_summary = None
    roi = observation.minimap_roi
    player_colors = routes.trails.colors if routes else {}
    if minimap is not None:
        x,y,w,h=minimap.get('roi') or observation.minimap_roi
        if minimap['image'].shape[:2]!=(h,w) or x<0 or y<0 or x+w>display.shape[1] or y+h>display.shape[0]:
            raise ValueError('Analyzed minimap does not fit its frame ROI')
        image=frame[y:y+h,x:x+w].copy()
        if minimap['crop_mask'] is not None:image[~minimap['crop_mask']]=(70,70,70)
        tracking = minimap.get('tracking')
        if tracking and tracking['tracked'] and timestamp_s-observation.timestamp_s <= 1:
            if routes is not None and trails:
                route_summary = routes.render(image, pinned, linked_only)
            angles = (show_one_way and not linked_only and not pinned and routes is not None
                      and routes.time == tracking["timestamp_s"] == observation.timestamp_s
                      and routes.scope == (tracking["tracking_map"], tracking["segment"])
                      and 0 <= timestamp_s-routes.time <= min(.51, routes.max_gap))
            if show_smokes and not linked_only and not pinned:
                draw_smokes(image, tracking.get("smoke", {}).get("circles", ()))
            if angles:
                from valo.minimap_one_way_preview import draw_one_way
                draw_one_way(image, tracking, hud, player_colors)
            inferred = []
            markers = preview_tracks(tracking, linked_only) if show_players else ()
            allowed = {tr['id'] for tr in markers} if linked_only else None
            faces = {tr['id'] for tr in markers
                     if tr.get('position_source') in ('group_portrait', 'carrier_badge') and tr['status'] == 'visible'}
            for track in markers:
                if track.get('end_reason') or not track.get('center'):
                    continue
                key = (tracking.get('tracking_map'), tracking.get('segment'), track['id'])
                if pinned and pinned[:2] == key[:2] and pinned != key:
                    continue
                cx, cy = map(round, track['center'])
                tint = track.get('color')
                color = tuple(bytes.fromhex(tint[1:])[::-1]) if tint else (175, 175, 175)
                color = player_colors.get(track.get('player_id'), color)
                search = track.get('local_search')
                if tint and search and (pinned == key or track.get('status') == 'missing'):
                    sx, sy, sw, sh = search['bbox']
                    cv2.rectangle(image, (sx,sy), (sx+sw-1,sy+sh-1), color, 1)
                    if track.get('status') == 'missing':
                        cv2.putText(image, f"{track['agent']} ?", (sx, max(10,sy-2)), cv2.FONT_HERSHEY_SIMPLEX, .33, color, 1)
                if track.get('status') == 'missing':
                    overlap = current_overlap(track, tracking['timestamp_s'])
                    if overlap is not None:
                        inferred.append((overlap['center'], track.get('agent') or track['id']))
                    continue
                members = track.get('members') or []
                if linked_only:
                    members = [member for member in members if member in allowed]
                if len(members) > 1 and pinned != key:
                    marker = next((member for member in members if member in faces), members[0])
                    if track['id'] != marker:
                        continue
                cv2.circle(image, (cx, cy), 9, color, 1, cv2.LINE_AA)
                label = '+'.join(map(str,members)) if len(members)>1 else str(track['id'])
                if track.get('subtype') == 'possible_yoru_decoy':
                    label += ' Yoru decoy?'
                if (tint or linked_only) and track.get('agent') and (len(members) < 2 or track['id'] in faces):
                    label += ' ' + track['agent']
                cv2.putText(image, label, (cx+8, cy-5),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
            for center, agent in inferred:
                cx, cy = map(round, center)
                cv2.drawMarker(image, (cx, cy), INFERRED_COLOR, cv2.MARKER_DIAMOND, 24, 1, cv2.LINE_AA)
                label = f'{agent} inferred'
                label_w = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .4, 1)[0][0]
                cv2.putText(image, label, (max(0, min(cx+12, w-label_w-1)), min(h-3, cy+15)),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, INFERRED_COLOR, 1, cv2.LINE_AA)
            if show_utility and not linked_only and not pinned:
                draw_utility(image, tracking.get("utility", {}), tracking.get("smoke", {}).get("circles", ()))
        roi = preview_roi((x,y,w,h), enlarged, frame.shape)
        _,_,dw,dh = roi
        if (dw,dh) != (w,h):
            image = cv2.resize(image, (dw,dh))
        display[y:y+dh,x:x+dw]=image
    color = (50, 180, 70) if observation.mode != "invalid_hud" else (40, 130, 240)
    left=roi[0]+roi[2]+15 if roi else 440
    width = min(900, display.shape[1]-left)
    if tracker.killfeed_roi is not None:
        width = min(width, tracker.killfeed_roi['x']-left-12)
    lines=[f"{timestamp_s:08.3f}s | {observation.mode} | {observation.phase} | cards {observation.cards_present}/10 | map {observation.map_name} ({observation.map_candidate} {observation.map_top_score:.2f})"]
    if hud is not None:
        board, tracked = hud.get('scoreboard') or {}, hud.get('tracking', {})
        lines.append(f"HUD {hud['timestamp_s']:.2f}s | score {tracked.get('confirmed_score')} {'current' if tracked.get('score_current') else 'held'} | ROUND {board.get('round_number')} (score: {tracked.get('round_from_score')}) | timer {board.get('round_timer')} | {hud['status']}")
        for field, label in (('observer_player_id', 'POV'), ('spike_carrier_player_id', 'Spike')):
            if hud.get(field):
                slot = next((p['confirmed'] for p in hud['players']
                             if p.get('confirmed', {}).get('player_id') == hud[field]), None)
                if slot:
                    lines[-1] += f" | {label} {slot.get('name') or slot['agent']}"
        clock = hud.get('round_clock', {})
        lines.append(f"Round elapsed {clock.get('elapsed_s')}s | remaining {clock.get('remaining_s')}s | {clock.get('phase')} | {clock.get('remaining_source')}")
        if hud.get('teams'):
            lines.append('Teams: '+' vs '.join(t['name'] for t in hud['teams'])+' | locked for map')
    metrics = []
    status='analysis pending' if analysis_ms is None else 'skipped (no valid minimap geometry/HUD)'
    if minimap is not None:
        status='geometry +7px; player detection off'
        if minimap.get('tracking'):
            tracked = minimap['tracking']
            status = (f"{len(tracked['candidates'])} candidates | "
                      f"{tracked['timing_ms']['total']:.1f} ms tracking" if tracked['tracked']
                      else tracked['skip_reason'])
    if routes is not None:
        tracked = (minimap or {}).get('tracking') or {}
        if pinned or linked_only:
            status += " | U show objects (hidden by filter)"
        elif not (show_utility or show_smokes):
            status += " | U objects off"
        elif not tracked.get('tracked') or timestamp_s-observation.timestamp_s > 1:
            status += " | U waiting for map"
        else:
            smoke_count = len(tracked['smoke']['circles']) if 'smoke' in tracked else '-'
            ability_count = len(tracked['utility']['candidates']) if 'utility' in tracked else '-'
            status += f" | U {'on' if show_smokes and show_utility else 'mixed'}: smokes {smoke_count if show_smokes else 'off'}, utility {ability_count if show_utility else 'off'}"
    elif video_fps is not None:
        status += " | G tracking off"
    metrics.append(f'Minimap: {status}')
    if analysis_ms is not None:
        metrics.append(f"analysis {analysis_ms:.1f} ms")
    if video_fps is not None:
        age=max(0.,timestamp_s-observation.timestamp_s)
        metrics.append(f'source {video_fps:.2f} FPS; target {analysis_fps:g} FPS; age {age:.2f}s')
    if metrics:
        lines.append(' | '.join(metrics))
    if route_summary:
        lines.extend([route_summary, 'Solid: observed   Dashed: uncertain   Dotted: relocation   Amber diamond: inferred'])
    elif routes is not None and minimap and minimap.get('tracking', {}).get('tracked'):
        lines.append(f"M map   T trails {'on' if trails else 'off'}   G tracking on   F {'agents only' if linked_only else 'all markers'}   U smokes + utility   O one-way {'on' if show_one_way else 'off'}")
    if show_one_way and routes is not None and not linked_only and not pinned:
        lines.append("O one-way | Dashed line to open circle: possible sight through smoke, aim unknown")
    for i,line in enumerate(lines):
        debug_label(display, line, left, 80+17*i, width, color if i==0 else (235,235,235))
    if event_lines:
        for i, line in enumerate(["LIVE EVENTS (source video time)", *event_lines]):
            debug_label(display, line, left, 80+17*(len(lines)+1+i), width, (130,220,250))
    if tracker.killfeed_events and tracker.killfeed_roi is not None:
        roi = tracker.killfeed_roi
        rows = hud.get('killfeed', []) if hud is not None else []
        bottom = max((r['roi_frame_xywh'][1]+r['roi_frame_xywh'][3] for r in rows), default=roi['y']+120)
        top = max(roi['y']+120, bottom)+8
        players = hud.get('players', []) if hud is not None else []
        limit = min((p['roi_frame_xywh'][1] for p in players), default=display.shape[0])-8
        count = min(6, max(0, (limit-top)//17-1))
        if count:
            recent = list(tracker.killfeed_events.values())[-count:]
            for i, line in enumerate(['KILLFEED (source video time)', *map(format_hud_event, recent)]):
                debug_label(display, line, roi['x'], top+17*i, roi['width'], (130,220,250))
    if hud is not None and hud['mode'] in ('live_hud', 'round_win'):
        for p in hud['players']:
            fixed, candidate = p.get('confirmed', {}), p.get('confirmation', {})
            x, y, w, h = p['roi_frame_xywh']
            state_color = {'alive': (50,180,70), 'dead': (70,70,230)}.get(p.get('state'), (130,130,130))
            # Mirror the life marker to the outer edge of each team column.
            edge = x-7 if p['side'] == 'left' else x+w+3
            cv2.rectangle(display, (edge,y), (edge+3,y+h-1), state_color, -1)
            hp = fixed.get('health')
            health = str(hp) + ('' if fixed.get('health_current') else ' held') if hp is not None else '--'
            saved = f"Saved: {fixed.get('agent') or '?'} / {fixed.get('name') or '?'} | HP {health}"
            shield = fixed.get('shield')
            saved += f" | Shield {str(shield) + ('' if fixed.get('shield_current') else ' held') if shield is not None else '--'}"
            label_color = (110,220,160) if fixed.get('agent') else (80,170,240)
            debug_label(display, saved, x, y+1, w, player_colors.get(fixed.get('player_id'), label_color))
            current = f"Now: {p.get('agent') or '?'} / {p.get('name') or '?'} {candidate.get('observations',0)}/4 | HP {p.get('health') if p.get('health') is not None else '--'} {candidate.get('health_observations',0)}/2"
            if p.get('agent_match_method') == 'locked':
                current = f"Identity locked | HP {p.get('health') if p.get('health') is not None else '--'} {candidate.get('health_observations',0)}/2"
            elif p.get('agent_match_method') == 'transition_pending':
                current = 'Waiting for confirmed side-change score'
            sources = p.get('text_sources', {})
            if 'cache' in sources.values():
                current += ' | cached: '+','.join(k for k,v in sources.items() if v == 'cache')
            if fixed.get('abilities'):
                current = ' '.join(f"{a['slot']}:{a['charges'] if a['current'] else '?'}" for a in fixed['abilities'])
                ultimate = fixed.get('ultimate', {})
                current += f" X:{ultimate.get('points') if ultimate.get('current') else '?'}/{ultimate.get('points_required', '?')}"
                current += f" | HP {p.get('health') if p.get('health') is not None else '--'} {candidate.get('health_observations',0)}/2"
            current += f" | Shield {p.get('shield') if p.get('shield') is not None else '--'}"
            if p.get('weapon') is not None or p.get('credits') is not None:
                if fixed.get('abilities'):
                    current = ' '.join(f"{a['slot']}:{a['charges'] if a['current'] else '?'}" for a in fixed['abilities'])
                    ultimate = fixed.get('ultimate', {})
                    current += f" X:{ultimate.get('points') if ultimate.get('current') else '?'}/{ultimate.get('points_required', '?')}"
                current += f" | {p.get('weapon') or '?'} ${p.get('credits') if p.get('credits') is not None else '?'}"
            if p.get('state') == 'dead':
                current = 'Dead | abilities skipped'
            debug_label(display, current, x, y+h-5, w, (235,235,235))
    return display


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential HUD gate with state-change JSONL output.")
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("--layout", type=Path, default=Path("config/hud_layout_vct_pacific_1080p.json"))
    parser.add_argument("--agent-catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--weapon-catalog", type=Path, default=DEFAULT_WEAPONS)
    parser.add_argument("--sample-fps", type=float, default=4)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float, default=90)
    parser.add_argument("--event-log", type=Path, default=Path("data/output/hud_events.jsonl.gz"),
                        help="Use .jsonl.gz for compressed output without HUD card PNGs or duplicate HUD frames")
    parser.add_argument("--match-manifest", type=Path,
                        help="ignore footage of maps outside the recorded match")
    parser.add_argument("--stop-file", type=Path, help="stop and save the run when this file appears (desktop launcher)")
    parser.add_argument("--audio", action="store_true", help="play video audio with ffplay during --show")
    parser.add_argument("--audio-control", type=Path, help="preview sound is on while this launcher control file exists")
    parser.add_argument("--show", action="store_true", help="preview the recording (L layers, Left/Right 5s, M map size, T trails, G tracking, F agents only, U objects, O one-way, Space pause, Q save and stop)")
    parser.add_argument("--recognize-hud", action="store_true", help="recognize and confirm HUD fields; enabled automatically by --show")
    parser.add_argument("--hud-context", action="store_true", help="check the 4 Hz HUD against clock, score, map and replay evidence")
    parser.add_argument("--minimap-tracking", action="store_true", help="track map differences in both modes and log their source timestamps; enables HUD recognition")
    parser.add_argument("--tracking-method", choices=("motion", "nearest", "global"),
                        help="enable minimap tracking with one association method (default: motion)")
    parser.add_argument("--player-detector", choices=PLAYER_DETECTORS,
                        help="enable minimap tracking with this player detector (preview: hybrid, offline: classical)")
    parser.add_argument("--confirm-frames", type=int, choices=(1, 2, 4),
                        help="Independent consecutive observations before publishing a new player")
    parser.add_argument("--phase-policy", choices=("visible", "live-only"), default="visible",
                        help="include geometrically verified buy/end frames or reproduce the live-only experiment")
    parser.add_argument("--tracks-only", action="store_true",
                        help="write one compact JSONL record per sample without retaining HUD frames or player-card PNGs")
    parser.add_argument("--minimap-evidence", action="store_true",
                        help="save original crops, in-map colour differences and unclassified signature masks alongside the log")
    parser.add_argument("--hud-threshold", type=float, help="override the layout's card threshold (fallback: 0.20)")
    parser.add_argument("--pre-round-threshold", type=float, default=0.16)
    parser.add_argument("--round-win-threshold", type=float, default=0.72)
    parser.add_argument("--map-confirm-frames", type=int, default=8)
    parser.add_argument("--map-switch-frames", type=int, default=12)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.hud_context and args.sample_fps != HZ:
        parser.error(f"--hud-context requires --sample-fps {HZ}")
    if args.hud_context:
        args.recognize_hud = True
    args.confirm_frames = args.confirm_frames or (2 if args.show else 1)
    args.minimap_tracking = args.minimap_tracking or args.tracking_method is not None or args.player_detector is not None or args.minimap_evidence
    if args.tracks_only and (not args.minimap_tracking or args.show):
        parser.error("--tracks-only requires headless minimap tracking")
    compressed = args.event_log.suffix == ".gz"
    sampled_decode = args.tracks_only or (compressed and not args.show)
    if (args.tracks_only or compressed) and args.event_log.exists():
        parser.error("Choose a new --event-log path to preserve the existing run")
    if args.self_test:
        tracker = HUDStateTracker()
        assert tracker.update(Observation("live_hud", "ACTIVE_ROUND", 8, 0, 0.0))["type"] == "phase_changed"
        assert tracker.update(Observation("1v1clutch_hud", "ACTIVE_ROUND", 2, 1, 0.0)) is None
        assert tracker.update(Observation("invalid_hud", "NON_GAME", 0, 2, 0.0))["last_confirmed_mode"] == "1v1clutch_hud"
        assert tracker.update(Observation("invalid_hud", "NON_GAME", 0, 3, 0.0)) is None
        return
    if args.video is None or not args.video.is_file() or args.start<0 or args.sample_fps <= 0 or args.duration <= 0 or args.map_confirm_frames <= 0 or args.map_switch_frames <= 0:
        parser.error("video must exist; frame counts, --sample-fps and --duration must be positive")
    series_maps = set()
    if args.match_manifest:
        manifest = json.loads(args.match_manifest.read_bytes())
        if manifest["recording"] != args.video.name or not manifest["expected_maps"]:
            parser.error("match manifest must describe this video and list the maps in the series")
        series_maps = {m["map"] for m in manifest["expected_maps"]}
    gate = HUDGate(args.layout, args.hud_threshold, args.pre_round_threshold, args.round_win_threshold)
    hud_analyzer = HUDAnalyzer(args.layout, recognize=True, agent_catalog=args.agent_catalog, weapon_catalog=args.weapon_catalog) if args.show or args.recognize_hud or args.minimap_tracking else None
    context = ContextFilter(gate, hud_analyzer) if args.hud_context else None
    def new_session():
        detector = args.player_detector
        if args.show and detector is None:
            import torch
            detector = "hybrid-cuda" if torch.cuda.is_available() else "hybrid-cpu"
            print(f"Minimap tracking | {detector}", flush=True)
        return MinimapSession(method=args.tracking_method or "motion", phase_policy=args.phase_policy,
                              confirm_frames=args.confirm_frames, player_detector=detector or "classical")
    minimap_session = new_session() if args.minimap_tracking else None
    if args.show and minimap_session and hud_analyzer.recognizer.ocr is None:
        # Initialize the CPU inference session before the source playback clock starts.
        hud_analyzer.recognizer.ocr = TextOCR()
    hud_tracker = HUDSlotTracker()
    hud_frames = []
    event_lines = deque(maxlen=6)
    hud = None
    hud_dir = (args.event_log.with_suffix("").stem if compressed else args.event_log.stem) + "_hud"
    hud_output = args.event_log.parent / hud_dir
    if hud_analyzer is not None and not args.tracks_only:
        if (hud_output/"hud_run.json").exists() or (hud_output/"run.json").exists():
            parser.error("Choose a new --event-log to preserve its existing HUD run")
        (hud_output if compressed else hud_output/"cards").mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {args.video}")
    tracker = HUDStateTracker(hud_analyzer.killfeed.roi if hud_analyzer is not None else None)
    map_tracker = MapStateTracker(args.map_confirm_frames, args.map_switch_frames)
    map_break = FinalScoreMapBreak()
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if source_fps <= 0:
        raise RuntimeError("cannot determine source FPS")
    capture.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    next_analysis_s = args.start
    playback_start_s = args.start
    part = 0
    end_s = args.start + args.duration
    observation = Observation("invalid_hud", "NON_GAME", 0, args.start, 0.0)
    minimap=None;analysis_ms=None
    started_at = time.monotonic()
    playback_delay = 0.
    hud_jobs = ThreadPoolExecutor(max_workers=1) if minimap_session else None
    scheduled = displayed = completed_samples = tracked_samples = skipped_repaints = 0
    last_display_s = None
    pinned = None
    routes = PreviewRoutes(args.sample_fps) if args.show and minimap_session else None
    layers = Layers()
    clicks = deque()
    def select_track(event, px, py, flags, userdata):
        nonlocal pinned
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        action = layers.hit(px, py, frame.shape[1])
        if action:
            clicks.append(action)
            # A click on a player can dismiss the menu and select them in one step.
            if action != "menu" or not layers.menu:
                return
        if not layers.players or not routes or not minimap or timestamp_s-observation.timestamp_s > 1:
            return
        roi = preview_roi(minimap['roi'], layers.enlarged, frame.shape)
        pinned = select_preview_track(minimap, px, py, pinned, roi, layers.linked_only)

    def show_preview():
        display = draw(frame,timestamp_s,observation,tracker,minimap,analysis_ms,source_fps,args.sample_fps,
                       hud,event_lines,pinned,routes,enlarged=layers.enlarged,trails=layers.trails,
                       linked_only=layers.linked_only,show_players=layers.players,show_smokes=layers.smokes,
                       show_utility=layers.utility,show_one_way=layers.one_way)
        layers.paint(display, routes is not None, pinned)
        cv2.imshow('HUD stream preview', display)
    args.event_log.parent.mkdir(parents=True, exist_ok=True)
    evidence_dir = args.event_log.with_name(args.event_log.stem + "_minimap")
    if args.minimap_evidence:
        if args.event_log.exists():
            parser.error("--minimap-evidence requires a new --event-log path")
        evidence_dir.mkdir(exist_ok=False)

    def analyze_frame(frame, timestamp_s, minimap_session, source_frame=None, *, warmup=False):
        nonlocal map_tracker
        started=time.perf_counter()
        observed=gate.observe(frame,timestamp_s)
        if context:
            observed, evidence = context.apply(frame, observed)
        blocked = context is not None and observed.mode in ('context_only', 'invalid_hud')
        recovered = None
        if minimap_session and args.phase_policy == 'visible' and observed.mode == 'pre_round_hud':
            # Context already measured the unmasked crop. Reuse it for map confirmation.
            if context:
                label, top, gap = evidence['map_candidate'], evidence['map_score'], evidence['map_margin']
            else:
                recovered = recover_minimap(frame, gate.standard_minimap_roi, gate.map_identifier)
                prediction = recovered[1]
                label, top, gap = (prediction.label, prediction.top_score, prediction.margin) if prediction else ('unknown', 0, 0)
            if label != 'unknown' and buy_geometry(top, gap) and map_tracker.current in ('unknown', label):
                observed.minimap_roi = gate.standard_minimap_roi
                observed.map_candidate, observed.map_top_score, observed.map_margin = label, top, gap
        if not blocked and minimap_session is not None and args.phase_policy == 'live-only' and observed.mode == 'invalid_hud' and observed.minimap_roi is None:
            recovered = recover_minimap(frame, gate.standard_minimap_roi, gate.map_identifier)
            _, prediction = recovered
            if prediction is not None:
                observed.minimap_roi = gate.standard_minimap_roi
                observed.map_candidate = prediction.label
                observed.map_top_score = prediction.top_score
                observed.map_margin = prediction.margin
        excluded_map = None
        if series_maps:
            visible_map = observed.map_candidate
            if not blocked and visible_map == 'unknown' and minimap_session and minimap_session.should_recover(observed.mode):
                recovered = recovered or recover_minimap(frame, gate.standard_minimap_roi, gate.map_identifier)
                if recovered[1] is not None:
                    visible_map = recovered[1].label
            if visible_map not in series_maps and visible_map != 'unknown':
                excluded_map = visible_map
                observed.mode, observed.phase = 'invalid_hud', 'NON_GAME'
                observed.map_candidate, observed.minimap_roi = 'unknown', None
        previous=map_tracker.current
        observed.map_name=map_tracker.update('unknown' if blocked else observed.map_candidate)
        # Both readers see this same frame. Only the assisted association waits for HUD.
        def read_hud():
            snapshot = hud_analyzer.analyze(frame, observed, tracker=hud_tracker)
            return context_result(snapshot, evidence, context.last_replay_s) if context else snapshot
        hud_job = hud_jobs.submit(read_hud) if minimap_session else None
        hud_result = read_hud() if hud_analyzer is not None and hud_job is None else None
        result=None
        candidate, score, margin = observed.map_candidate, observed.map_top_score, observed.map_margin
        if minimap_session is not None or hud_result is None or hud_result['status'] != 'rejected_hud':
            image=gate.minimap(frame,observed)
            roi = observed.minimap_roi
            if (not blocked and not excluded_map and minimap_session and args.phase_policy == 'visible' and minimap_session.should_recover(observed.mode)
                    and (image is None or candidate == 'unknown')):
                image, prediction = recovered or recover_minimap(frame, gate.standard_minimap_roi, gate.map_identifier)
                if prediction is not None:
                    candidate, score, margin = prediction.label, prediction.top_score, prediction.margin
                    roi = gate.standard_minimap_roi
            if image is not None:
                image,mask=shape_minimap(image,candidate)
                if mask is not None:
                    result={'image':image,'crop_mask':mask,'roi':roi}
        tracking = None
        if minimap_session is not None:
            tracking = minimap_session.observe(result['image'] if result and not blocked else None, timestamp_s,
                                               observed.mode, observed.map_name, candidate, hud_job.result, score, margin)
            if blocked:
                # Time still advances, but a replay or map-only frame cannot publish old player IDs.
                tracking.update(skip_reason=evidence['decision'], with_hud=[], without_hud=[])
            if excluded_map:
                tracking['skip_reason'] = 'out_of_series_map'
                tracking['excluded_map'] = excluded_map
            hud_result = hud_job.result()
            if result is not None:
                result['tracking'] = tracking
            if (compressed or args.minimap_evidence) and tracking["tracked"] and not warmup:
                x, y, w, h = result["roi"]
                raw_crop = frame[y:y+h, x:x+w]
                if compressed:
                    tracking["crop_sha256"] = hashlib.sha256(raw_crop.tobytes()).hexdigest()
                if args.minimap_evidence:
                    from valo.minimap_signatures import save_signatures
                    detector = minimap_session.tracker.detector
                    tracking["minimap_evidence"], _ = save_signatures(
                        evidence_dir, f"{timestamp_s:.6f}", raw_crop, detector, minimap_session.tracker.zone)
        if minimap_session is not None and map_break.observe(observed, hud_result):
            map_tracker = MapStateTracker(args.map_confirm_frames, args.map_switch_frames)
            minimap_session.clear_map_lock()
            # The confirmed 0-0 already started a new roster. Release the old HUD
            # name too, so confirming the next map does not discard that roster.
            hud_tracker.map_name = hud_tracker.provisional_map = None
        elif tracking and tracking.get("provisional_map") and tracking["tracked"]:
            hud_tracker.provisional_map = tracking["tracking_map"]
        return observed,result,(time.perf_counter()-started)*1000,previous,hud_result,tracking,source_frame

    def publish(completed, log):
        nonlocal completed_samples, tracked_samples, pinned
        observed,result,elapsed,previous,hud_result,tracking,source_frame=completed
        completed_samples += 1
        if routes is not None:
            reset = routes.observe(tracking, hud_result)
            if reset:
                pinned = None
        if tracking and tracking['tracked']:
            tracked_samples += 1
        if args.tracks_only:
            row = compact_observation(observed, tracking, hud_result, elapsed, source_frame=source_frame,
                                      roi=result["roi"] if result is not None else None)
            if context:
                row['hud_context'] = hud_result['hud_context']
            if tracking.get('excluded_map'):
                row['excluded_map'] = tracking['excluded_map']
            log.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n')
            return observed,result,elapsed,hud_result
        if hud_result is not None:
            hud_result['analysis_ms'] = elapsed
            for player in hud_result['players']:
                if compressed:
                    player.pop('image', None)
                    continue
                player['crop_path'] = f"cards/{len(hud_frames):06d}_{player['slot']:02d}.png"
                if not cv2.imwrite(str(hud_output/player['crop_path']),player.pop('image')):
                    raise OSError('Cannot save HUD player card')
            if not compressed:
                hud_frames.append(hud_result)
            log.write(json.dumps({'type':'hud_observation',**hud_result},ensure_ascii=False,separators=(',', ':'))+'\n')
            for event in hud_result.get('events', []):
                line = format_hud_event(event) + (" [replay gap]" if event.get("crosses_replay") else "")
                if not tracker.record_event(event):
                    event_lines.append(line)
                print(line, flush=True)
                log.write(json.dumps(event,ensure_ascii=False)+'\n')
            log.flush()
        if args.show and layers.utility and tracking:
            for flag in tracking.get("utility", {}).get("flags", ()):
                label = {"slot_ready": "ready", "recall_possible": "recalled?",
                         "used_again_possible": "used again?", "redeployed_possible": "repositioned?"}.get(flag["type"])
                if label:
                    event_lines.append(f"{observed.timestamp_s:.2f}s {flag['team_id']} {flag['ability']} {label}")
        events=[tracker.update(observed)]
        if observed.map_name!=previous:
            events.append({'type':'map_changed','previous_map':previous,**asdict(observed)})
        for event in filter(None,events):
            log.write(json.dumps(event)+'\n')
            print(f"[{observed.timestamp_s:08.3f}s] {event['type']}: {observed.mode} (cards {observed.cards_present}/10)")
        record = {'type':'minimap_observation','timestamp_s':observed.timestamp_s,'mode':observed.mode,'map_name':observed.map_name,'map_candidate':observed.map_candidate,'model':None,'threshold':None,'analysis_ms':elapsed,'minimap_roi_frame_xywh':observed.minimap_roi,'input_mask_applied':result is not None and result['crop_mask'] is not None,'input_mask_kind':'png_alpha_footprint' if result is not None and result['crop_mask'] is not None else 'none','spatial_applied':False,'player_detection_applied':bool(tracking and tracking['tracked']),'regions':None}
        if tracking is not None:
            record['tracking'] = tracking
            if result is not None:
                record['minimap_roi_frame_xywh'] = result['roi']
            if args.show:
                record['preview_age_s'] = max(0., min(timestamp_s, end_s) - observed.timestamp_s)
        record["source_frame"] = source_frame
        log.write(json.dumps(record,ensure_ascii=False,separators=(',', ':'))+'\n')
        return observed,result,elapsed,hud_result

    pool=ThreadPoolExecutor(max_workers=1) if args.show else None
    pending=None;quit_requested=False
    audio = PreviewAudio(args.video, end_s, args.audio_control, args.audio) if args.show else None
    def preview_action(action):
        nonlocal routes, pinned, minimap_session, hud_jobs, pending
        nonlocal observation, minimap, analysis_ms, hud
        if action == 'tracking':
            # Finish the old sample before changing the worker's segment or overlay.
            if pending is not None:
                observation,minimap,analysis_ms,hud = publish(pending.result(),log)
                pending = None
            pinned = None
            if routes:
                routes = None
                if minimap:
                    minimap.pop('tracking', None)
            else:
                if minimap_session is None:
                    minimap_session = new_session()
                    hud_jobs = ThreadPoolExecutor(max_workers=1)
                else:
                    minimap_session.restart()
                routes = PreviewRoutes(args.sample_fps)
            print(f"Minimap tracking {'on' if routes else 'off'} at {timestamp_s:.3f}s", flush=True)
        elif action != 'panel':
            pinned = layers.toggle(action, pinned)

    def save_run():
        if hud_analyzer is not None and not args.tracks_only:
            perf = {}
            if args.show and minimap_session:
                perf["preview_performance"] = {"scheduled_samples": scheduled, "completed_samples": completed_samples,
                                               "tracked_samples": tracked_samples, "buffer_drops": 0,
                                               "displayed_frames": displayed, "skipped_repaints": skipped_repaints,
                                               "wall_s": time.monotonic()-started_at+playback_delay,
                                               "playback_delay_s": playback_delay}
            config = {"video":str(args.video.resolve()),"sample_fps":args.sample_fps, **perf,
                     **({"hud_context": True} if context else {}),
                     "agent_catalog":str(args.agent_catalog),
                     "weapon_catalog":str(args.weapon_catalog),
                     "identity_confirm_observations":4,"health_confirm_observations":2,"shield_confirm_observations":2,
                     "note":"Only completed analysis samples are recorded."}
            if compressed:
                from valo.hud_economy import round_economy
                path = hud_output / "run.json"
                config.update(event_log=args.event_log.name, samples=completed_samples)
                frames = HudFrames(hud_output.parent / args.event_log.name)
                economy = round_economy(frames, config)
                (hud_output/"round_economy.json").write_text(json.dumps(economy, ensure_ascii=False), encoding="utf-8")
                path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                path = hud_output / "hud_run.json"
                run_json(path, hud_frames, config)
            print(f"HUD run: {path}")

    def seek(delta):
        nonlocal capture, frame, timestamp_s, next_analysis_s, playback_start_s, started_at, last_display_s
        nonlocal pending, pinned, routes, observation, minimap, analysis_ms, hud
        nonlocal context, hud_tracker, tracker, map_tracker, map_break
        nonlocal log, hud_output, evidence_dir, part, scheduled, displayed
        nonlocal completed_samples, tracked_samples, skipped_repaints, playback_delay

        # Keep the working decoder until the destination actually decodes.
        target = max(args.start, min(timestamp_s+delta, end_s))
        if abs(target-timestamp_s) < .5/source_fps:
            return False
        audio.close()
        moved = cv2.VideoCapture(str(args.video))
        samples = seek_frames(moved, target, args.start, end_s, args.sample_fps, source_fps)
        if not samples or samples[-1][0] == timestamp_s:
            moved.release()
            return False
        if pending is not None:
            publish(pending.result(), log)
            pending = None
        capture.release()
        capture = moved
        timestamp_s, frame, number = samples[-1]

        # A discontinuity must never append earlier times or reuse existing card paths.
        logs.close()
        save_run()
        while True:
            part += 1
            folder = args.event_log.parent/f"seek_{part:03d}"
            if not folder.exists():
                folder.mkdir()
                break
        log = logs.enter_context(open_log(folder/args.event_log.name, 'x'))
        hud_output = folder / hud_dir
        (hud_output if compressed else hud_output/"cards").mkdir(parents=True)
        if args.minimap_evidence:
            evidence_dir = folder/(args.event_log.stem+"_minimap")
            evidence_dir.mkdir()
        print(f"Seek {timestamp_s:.3f}s | Event log: {log.name}", flush=True)

        hud_frames.clear()
        event_lines.clear()
        pinned = None
        hud_analyzer.recognizer.reset_cache()
        hud_tracker = HUDSlotTracker()
        tracker = HUDStateTracker(hud_analyzer.killfeed.roi)
        context = ContextFilter(gate, hud_analyzer) if args.hud_context else None
        map_tracker = MapStateTracker(args.map_confirm_frames, args.map_switch_frames)
        map_break = FinalScoreMapBreak()
        if minimap_session:
            minimap_session.restart()
        if routes is not None:
            routes = PreviewRoutes(args.sample_fps)
        active = minimap_session if routes is not None else None
        for pts, pixels, _ in samples[:-1]:
            analyze_frame(pixels, pts, active, warmup=True)
        scheduled = displayed = 1
        completed_samples = tracked_samples = skipped_repaints = 0
        playback_delay = 0.
        observation, minimap, analysis_ms, hud = publish(analyze_frame(frame, timestamp_s, active, number), log)
        playback_start_s = last_display_s = timestamp_s
        started_at = time.monotonic()
        next_analysis_s = timestamp_s + 1/args.sample_fps
        return True

    try:
        with ExitStack() as logs:
            log = logs.enter_context(open_log(args.event_log, 'x' if args.tracks_only or compressed else 'w'))
            while True:
                if args.stop_file is not None and args.stop_file.exists():
                    quit_requested=True
                    break
                if sampled_decode:
                    # Inter frames still decode, but materialize BGR pixels only for sampled PTS.
                    if not capture.grab():break
                else:
                    ok,frame=capture.read()
                    if not ok:break
                timestamp_s=capture.get(cv2.CAP_PROP_POS_MSEC)/1000
                if timestamp_s>end_s:break
                if sampled_decode:
                    if timestamp_s<next_analysis_s:continue
                    ok,frame=capture.retrieve()
                    if not ok:raise OSError(f"Cannot retrieve sampled frame at {timestamp_s:.3f}s")
                # Preserve scheduled tracking samples even if inference briefly falls behind.
                if pending is not None and (pending.done() or routes and timestamp_s>=next_analysis_s):
                    observation,minimap,analysis_ms,hud=publish(pending.result(),log)
                    pending=None
                    if routes:
                        delay = time.monotonic()-started_at-(timestamp_s-playback_start_s)
                        if delay > 1/source_fps:
                            playback_delay += delay
                            started_at += delay
                if timestamp_s>=next_analysis_s:
                    # The decoder can advance while preview analysis is still running.
                    number = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                    if pool is None:
                        observation,minimap,analysis_ms,hud=publish(analyze_frame(frame,timestamp_s,minimap_session,number),log)
                    elif pending is None:
                        pending=pool.submit(analyze_frame,frame.copy(),timestamp_s,minimap_session if routes else None,number)
                    while next_analysis_s<=timestamp_s:
                        next_analysis_s+=1/args.sample_fps
                        scheduled += 1
                if args.show:
                    audio.update(timestamp_s)
                    lag = (time.monotonic()-started_at) - (timestamp_s-playback_start_s)
                    # Let analysis and the source clock catch up before repainting the same HUD overlay.
                    if minimap_session and lag > 2/source_fps and last_display_s is not None and timestamp_s-last_display_s < 1/30:
                        skipped_repaints += 1
                    else:
                        show_preview()
                        if displayed == 0:
                            cv2.setMouseCallback('HUD stream preview', select_track)
                        displayed += 1
                        last_display_s = timestamp_s
                    remaining_s=(timestamp_s-playback_start_s)-(time.monotonic()-started_at)
                    paused_at = None
                    while True:
                        before_click = pinned
                        if args.stop_file is not None and args.stop_file.exists():
                            key = ord('q')
                        elif paused_at is not None:
                            key = cv2.waitKeyEx(30)
                        elif minimap_session and remaining_s <= 0:
                            key = cv2.pollKey()
                        else:
                            key = cv2.waitKeyEx(max(1, round(remaining_s*1000)))
                        if 65 <= key <= 90:
                            key += 32
                        if key == ord('q'):
                            quit_requested = True
                            break
                        if key in KEYS:
                            clicks.append(KEYS[key])
                        redraw = bool(clicks) or pinned != before_click
                        while clicks:
                            preview_action(clicks.popleft())
                        if key in LEFT or key in RIGHT:
                            if seek(-5 if key in LEFT else 5):
                                redraw = True
                                if paused_at is not None:
                                    paused_at = time.monotonic()
                        if redraw:
                            show_preview()
                        if key == ord(' '):
                            if paused_at is not None:
                                started_at += time.monotonic()-paused_at
                                break
                            audio.close()
                            paused_at = time.monotonic()
                        if paused_at is None:
                            break
                    if quit_requested:
                        break
            if pending is not None and not quit_requested:
                publish(pending.result(),log)
    finally:
        if audio is not None:audio.close()
        capture.release()
        if args.show:cv2.destroyAllWindows()
        if pool is not None:pool.shutdown(wait=bool(hud_jobs),cancel_futures=True)
        if hud_jobs is not None:hud_jobs.shutdown(wait=True,cancel_futures=True)
        save_run()
    print(f"Event log: {args.event_log}")


if __name__ == "__main__":
    main()
