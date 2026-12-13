"""Observe dark, circular smoke footprints at the calibrated broadcast minimap scale."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
from math import dist
from pathlib import Path
from statistics import median

import cv2
import numpy as np


@lru_cache(maxsize=12)
def box_supports(name, shape):
    """Project compact raised rectangles from the unobstructed map into broadcast pixels."""
    root = Path(__file__).resolve().parents[1] / "data/reference/map_png"
    alignment = root / "alignment.json"
    if not alignment.is_file():
        return ()
    fit = json.loads(alignment.read_bytes())["maps"].get(name)
    if not fit or shape != (fit["crop_height"], fit["crop_width"]):
        return ()
    path = root / fit["source_file"]
    src = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.is_file() else None
    if src is None or src.ndim != 3 or src.shape[2] != 4:
        return ()
    # The current map palette separates raised grey surfaces from the 118 floor and site tint.
    fill = cv2.inRange(src, (128, 128, 128, 255), (147, 147, 147, 255))
    boxes = []
    scale = fit["scale"]
    offset = np.float32([fit["offset_x"], fit["offset_y"]])
    for contour in cv2.findContours(fill, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        center, sides, angle = cv2.minAreaRect(contour)
        w, h = sorted(sides)
        if not (9 <= w <= 26 and h <= min(48, 3.1*w) and cv2.contourArea(contour) >= .84*w*h):
            continue
        # Include the narrow outline (0.8 broadcast px per side), never the smoke radius.
        border = tuple(side + 1.6/scale for side in sides)
        corners = cv2.boxPoints((center, border, angle))
        boxes.append((corners+.5)*scale - .5 + offset)
    return tuple(boxes)


def smoke_support(name, shape, center, observations=None):
    """A raised support is a one-way hypothesis. Visibility and direction remain unknown."""
    boxes = box_supports(name, shape)
    if not boxes:
        return {"smoke_kind": "unknown"}
    for box in boxes:
        if cv2.pointPolygonTest(box, center, False) < 0:
            continue
        samples = observations or [center]
        hits = sum(cv2.pointPolygonTest(box, p, False) >= 0 for p in samples)
        return {"smoke_kind": "one_way_candidate" if 3*hits >= 2*len(samples) else "unknown",
                "support_polygon": box.astype(float).round(3).tolist(), "support_hits": hits}
    return {"smoke_kind": "standard"}


_Y, _X = np.ogrid[-15:16, -15:16]
_DISTANCE = np.hypot(_X, _Y)
_CORE = _DISTANCE <= 8.5
_CENTER = _DISTANCE <= 4
_RIM = _CORE & (_DISTANCE >= 7)
_SURROUND = (_DISTANCE >= 12.5) & (_DISTANCE <= 15)
_ANGLES = np.arange(32) * (2 * np.pi / 32)
_DIRECTIONS = np.column_stack((np.sin(_ANGLES), np.cos(_ANGLES)))
_INNER = np.rint(8.7 * _DIRECTIONS).astype(int)
_OUTER = np.rint(13.4 * _DIRECTIONS).astype(int)
_INNER_INDEX = tuple((_INNER + 15).T)
_OUTER_INDEX = tuple((_OUTER + 15).T)
_MIDDLE_INDEX = tuple((np.rint(.67 * _INNER).astype(int) + 15).T)
_RADIUS_INDEX = tuple((15 + np.rint(
    np.arange(9, 14)[:, None, None] * _DIRECTIONS).astype(int)).transpose(2, 0, 1))


def _rectangular(disk, center, min_area=0):
    contours, _ = cv2.findContours(disk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return any(cv2.pointPolygonTest(c, center, False) >= 0
               and cv2.contourArea(c) >= min_area
               and len(cv2.approxPolyDP(c, 1, True)) <= 4 for c in contours)


def detect_smokes(image, reference):
    """Return observed disk centers and radii in crop pixels. Both inputs are aligned uint8 BGR."""
    if (image.ndim != 3 or image.shape[-1] != 3 or image.shape != reference.shape
            or image.dtype != np.uint8 or reference.dtype != np.uint8):
        raise ValueError("Expected matching uint8 BGR minimap and reference")
    height, width = image.shape[:2]
    if min(height, width) < 31:
        return []

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    baseline = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    blue, green, red = cv2.split(image)
    brightest = cv2.max(cv2.max(blue, green), red)
    chroma = cv2.subtract(brightest, cv2.min(cv2.min(blue, green), red))
    darkening = cv2.subtract(baseline, gray)
    floor = baseline >= 98
    dark = floor & (darkening >= 19) & (darkening <= 55) & (chroma <= 23)
    unchanged = floor & (cv2.absdiff(gray, baseline) <= 17)

    # Each vote needs darkened floor just inside and original floor just outside one radius.
    votes = np.zeros((height - 30, width - 30), np.uint8)
    inside, outside = dark.view(np.uint8), unchanged.view(np.uint8)
    vote = np.empty_like(votes)
    for (dy, dx), (ey, ex) in zip(_INNER, _OUTER):
        cv2.bitwise_and(inside[15+dy:height-15+dy, 15+dx:width-15+dx],
                        outside[15+ey:height-15+ey, 15+ex:width-15+ex], dst=vote)
        cv2.add(votes, vote, dst=votes)
    peaks = (votes >= 9) & (votes == cv2.dilate(votes, np.ones((13, 13), np.uint8)))
    # The observed transparent fill leaves about three quarters of the original floor luminance.
    tint = (cv2.absdiff(gray, cv2.convertScaleAbs(baseline, alpha=.735)) <= 9) & (chroma <= 18)
    result = []
    for y, x in zip(*np.nonzero(peaks)):
        cx, cy = int(x + 15), int(y + 15)
        if any((cx - s["center"][0])**2 + (cy - s["center"][1])**2 < 64 for s in result):
            continue
        patch = np.s_[y:y+31, x:x+31]
        available = floor[patch]
        interior, exterior = available & _CORE, available & _SURROUND
        disk = dark[patch]
        visible = disk & _CORE
        if (interior.sum() < 70 or exterior.sum() < 55 or visible.sum() < .28 * interior.sum()
                or disk[exterior].mean() > .20 or tint[patch][visible].mean() < .70):
            continue
        arc = disk[_INNER_INDEX] & unchanged[patch][_OUTER_INDEX]
        if tint[patch][_INNER_INDEX][arc].mean() < .50:
            continue
        center = available & _CENTER
        central_fill = (tint[patch] & center).sum() >= .5 * center.sum()
        if visible.sum() < .67 * interior.sum() or not central_fill:
            # A bright overlapping icon can hide the core. Require an exposed quadrant and fill.
            contiguous = np.convolve(np.r_[arc, arc[:7]], np.ones(8, np.uint8), mode="valid")
            if (contiguous.max() < 8 or (arc & disk[_MIDDLE_INDEX]).sum() < 7
                    or (brightest[patch][_CORE] > 156).sum() < 13):
                continue
        # A square or short rectangular strip can also vote at the nominal radius.
        if _rectangular(disk, (15, 15)):
            continue
        samples = disk[_RADIUS_INDEX][:, arc]
        radius = float(np.median(8.5 + samples.sum(axis=0)))
        # Small utility markers retain a colored central glyph, even beside a bright portrait.
        if radius < 10 and not central_fill and brightest[patch][_CENTER].max() < 170:
            continue
        result.append({"center": [cx, cy], "radius_px": radius, "team": None})
    return result


def _central_symbol(patch, reference):
    """Describe a compact colored mark on an otherwise neutral disk at broadcast scale."""
    if patch.shape[:2] != _CENTER.shape:
        return None
    residual = patch.astype(np.int16) - reference
    colored = np.ptp(residual, axis=2) >= 35
    if colored[_CENTER].mean() < .5 or colored[_RIM].mean() > .25:
        return None
    mark = colored & _CENTER
    channel = "bgr"[residual[mark].mean(axis=0).argmax()]
    y, x = np.nonzero(mark)
    return dict(channel=channel, pixels=len(x), offset=[round(float(v.mean())-15, 2) for v in (x, y)])


def smoke_visibility(image, reference, center, radius_px, players=()):
    """Inspect an existing disk without masking its crop or inferring anything from elapsed time."""
    if (image.ndim != 3 or image.shape[-1] != 3 or image.shape != reference.shape
            or image.dtype != np.uint8 or reference.dtype != np.uint8):
        raise ValueError("Expected matching uint8 BGR minimap and reference")
    if len(center) != 2 or not np.isfinite(center).all() or not 8 <= radius_px <= 14:
        raise ValueError("Expected an observed center and a calibrated smoke radius")

    # A portrait covers only the rays crossing its marker, not the entire disk.
    samples = center + np.array([radius_px - 2.5, radius_px + 2.5])[:, None, None] * _DIRECTIONS
    x, y = np.rint(samples).astype(int).transpose(2, 0, 1)
    h, w = image.shape[:2]
    if not (0 <= center[0] < w and 0 <= center[1] < h):
        raise ValueError("Smoke center outside minimap")
    inside = ((x >= 0) & (x < w) & (y >= 0) & (y < h)).all(axis=0)
    covered = np.zeros(len(_ANGLES), bool)
    center_covered = False
    for px, py in players:
        center_covered |= dist(center, (px, py)) <= 9 + 4
        covered |= ((x-px)**2 + (y-py)**2 <= 9**2).any(axis=0)
    indices = y.clip(0, h-1), x.clip(0, w-1)
    pixels = image[indices]
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY).astype(np.int16)
    original = reference[indices]
    floor = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY).astype(np.int16)
    usable = inside & ~covered & ((floor >= 98) & (floor <= 180)).all(axis=0)
    contrast = floor - gray
    unchanged = usable & (np.abs(contrast[1]) <= 14)
    dark = (unchanged & (contrast[0] >= 19) & (np.abs(gray[0] - .735*floor[0]) <= 11)
            & (np.ptp(pixels[0], axis=1) <= 23))
    # A red portrait can be as bright as the grey floor. Require its colour to match too.
    floor_colour = np.ptp(pixels[0].astype(np.int16) - original[0], axis=1) <= 35
    clear = unchanged & (np.abs(contrast[0]) <= 14) & floor_colour
    # Require a continuous arc as well as support on half of the exposed boundary.
    arc = np.any(dark & np.roll(dark, 1) & np.roll(dark, 2))
    symbol = None
    if dark.sum() >= 5 and 2*dark.sum() >= usable.sum() and arc:
        cx, cy = map(round, center)
        x0, y0 = max(cx-15, 0), max(cy-15, 0)
        region = np.s_[y0:cy+16, x0:cx+16]
        patch = image[region]
        base = cv2.cvtColor(reference[region], cv2.COLOR_BGR2GRAY)
        delta = cv2.subtract(base, cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY))
        mask = (base >= 98) & (delta >= 19) & (delta <= 55) & (np.ptp(patch, axis=2) <= 23)
        # Tiny central fragments on an overlapping portrait cannot explain the arc.
        box = _rectangular(mask, (cx-x0, cy-y0), .25*np.pi*radius_px**2)
        state = "unknown" if box else "visible"
        if not box and not center_covered:
            symbol = _central_symbol(patch, reference[region])
    elif clear.sum() >= 6 and 3*clear.sum() >= 2*usable.sum() and not dark.any():
        state = "clear"
    elif covered.sum() >= 8:
        state = "occluded"
    else:
        state = "unknown"
    return dict(state=state, central_symbol=symbol, open_rays=int(usable.sum()), covered_rays=int(covered.sum()),
                dark_rays=int(dark.sum()), clear_rays=int(clear.sum()))


@lru_cache(maxsize=1)
def _max_lock_s():
    # Only an upper bound on reusing an anchor. The minimap does not identify the caster.
    table = Path(__file__).resolve().parents[1] / "config/minimap_smoke_durations.json"
    return max(row["duration_s"] or 0 for row in json.loads(table.read_bytes())["13.08"])


class SmokePresence:
    """Track stationary disks. Only an explicit held marker may lack a current arc."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.scope = self.last_s = None
        self.anchors = []
        self.stationary = []

    def observe(self, image, reference, timestamp_s, scope, tracks=()):
        direct = detect_smokes(image, reference)
        if scope != self.scope or self.last_s is None or not 0 < timestamp_s-self.last_s <= .51:
            self.reset()
        players = [p["center"] for p in tracks if p["kind"] == "player" and p["status"] == "visible"]
        anchors = []
        circles = []
        for disk in direct:
            probe = smoke_visibility(image, reference, disk["center"], disk["radius_px"], players)
            if probe["central_symbol"]:
                continue
            # A portrait can skew the last peak. Keep a second center from two nearby detections.
            for t, previous in self.anchors:
                if timestamp_s-t <= .51 and dist(previous["center"], disk["center"]) <= 5:
                    disk["midpoint"] = [round((a+b)/2) for a, b in zip(previous["center"], disk["center"])]
                    break
            anchors.append((timestamp_s, disk))
            circles.append(dict(center=disk["center"], radius_px=disk["radius_px"]))
        # A missed detection needs a visible arc to count as a measurement.
        for t, disk in self.anchors:
            center = disk["center"]
            if timestamp_s-t > 2 or any(dist(center, d["center"]) < 8 for d in direct):
                continue
            original = smoke_visibility(image, reference, center, disk["radius_px"], players)
            probe = original
            if probe["state"] == "occluded" and "midpoint" in disk:
                center = disk["midpoint"]
                probe = smoke_visibility(image, reference, center, disk["radius_px"], players)
            if probe["state"] == "clear" or probe["central_symbol"]:
                continue
            anchors.append((t, disk))
            if probe["state"] == "visible":
                circles.append(dict(center=center, radius_px=disk["radius_px"]))
                continue
            # A clipped arc is sensitive to one pixel of centre jitter. Require
            # current evidence and never move or refresh the original anchor.
            if (original["dark_rays"] < 2 or original["clear_rays"] > 1
                    or (original["open_rays"] > 16 and original["covered_rays"] < 8)):
                continue
            x, y = disk["center"]
            for dx, dy in ((1,0), (-1,0), (0,1), (0,-1), (1,1), (1,-1), (-1,1), (-1,-1)):
                nearby = [x+dx, y+dy]
                if any(dist(nearby, other["center"]) < 8 for other in circles):
                    continue
                retry = smoke_visibility(image, reference, nearby, disk["radius_px"], players)
                if retry["state"] == "visible" and not retry["central_symbol"]:
                    circles.append(dict(center=nearby, radius_px=disk["radius_px"]))
                    break
        self._stabilize(image, reference, players, timestamp_s, circles)
        self.anchors = anchors
        self.last_s, self.scope = timestamp_s, scope
        if isinstance(scope, tuple) and scope:
            for disk in circles:
                if not disk.get("held"):
                    disk.update(smoke_support(scope[0], image.shape[:2], disk["center"]))
        return dict(present=bool(circles), circles=circles)

    def _stabilize(self, image, reference, players, now, circles):
        # Keep raw peaks for clipped arcs. Stabilize the display independently so
        # predictions cannot feed back into the detector as new measurements.
        previous, self.stationary = self.stationary, []
        for disk in circles:
            nearest = min(previous, key=lambda a: dist(a.center, disk["center"]), default=None)
            if nearest and dist(nearest.center, disk["center"]) <= 5:
                previous.remove(nearest)
                if nearest.fixed and now-nearest.start < _max_lock_s():
                    nearest.last = now
                elif not nearest.fixed and nearest.last == self.last_s and now-nearest.last <= .35:
                    nearest.record(now, disk)
                else:
                    nearest = None
            else:
                nearest = None
            if nearest is None:
                nearest = _Stationary(now, now, disk["center"], disk["radius_px"])
            elif nearest.fixed:
                disk.update(center=nearest.center.copy(), radius_px=nearest.radius)
            self.stationary.append(nearest)

        for anchor in previous:
            if not anchor.fixed or now-anchor.start >= _max_lock_s():
                continue
            if any(dist(anchor.center, d["center"]) < 8 for d in circles):
                continue
            probe = smoke_visibility(image, reference, anchor.center, anchor.radius, players)
            if probe["state"] == "clear" or probe["central_symbol"]:
                continue
            # A portrait may cover the whole disk for several seconds. Keep the
            # location for reacquisition, without reporting an invisible smoke.
            hidden = probe["state"] == "occluded" and probe["clear_rays"] <= 1
            if now-anchor.last > 2 and not hidden and probe["state"] != "visible":
                continue
            self.stationary.append(anchor)
            if probe["state"] == "visible":
                anchor.last = now
                circles.append(dict(center=anchor.center.copy(), radius_px=anchor.radius))
            elif hidden and now-anchor.last <= .51:
                # A hidden disk is an estimate for at most two 4 Hz samples. No evidence refresh.
                circles.append(dict(center=anchor.center.copy(), radius_px=anchor.radius, held=True,
                                    last_observed_s=anchor.last, smoke_kind="unknown"))


@dataclass
class _Stationary:
    start: float
    last: float
    center: list
    radius: float
    second: tuple | None = None
    fixed: bool = False

    def record(self, now, disk):
        self.last = now
        if self.second is None:
            self.second = disk["center"], disk["radius_px"]
            return
        self.center = [median(axis) for axis in zip(self.center, self.second[0], disk["center"])]
        self.radius = median((self.radius, self.second[1], disk["radius_px"]))
        self.fixed = True


def smoke_gap_decision(frames):
    """Review a gap between two confirmed detections in the same round and segment."""
    if len(frames) < 3 or frames[-1]["timestamp_s"] - frames[0]["timestamp_s"] > 2:
        return "unresolved"
    scope = ("match", "map", "map_epoch", "round", "track_segment")
    for a, b in zip(frames, frames[1:]):
        if not 0 < b["timestamp_s"] - a["timestamp_s"] <= .35 or any(a[k] != b[k] for k in scope):
            return "unresolved"
    states = [row["state"] for row in frames[1:-1]]
    if "clear" in states:
        return "separate"
    if not all(state == "visible" for state in states):
        return "unresolved"
    # A stationary utility icon can produce the same dark arc as smoke. Require the
    # compact mark to stay in place through both anchors and every intervening sample.
    symbols = [row.get("central_symbol") for row in frames]
    first = symbols[0]
    if first and all(s and s["channel"] == first["channel"] and dist(s["offset"], first["offset"]) <= 1
                     for s in symbols[1:]):
        return "unresolved"
    return "bridge"


@dataclass
class SmokeTrack:
    hits: list
    before_first_s: float | None
    first_missing: tuple[float, int] | None = None
    roster_agents: frozenset | None = None


class SmokeIntervals:
    """Link evidence for stationary smoke in a chronological minimap export."""

    def __init__(self, durations=()):
        self.tracks = []
        self.scope = None
        self.last_sample_s = None
        self.durations = durations

    def _timing(self, track, start_s, last_s, loss_window):
        earliest = track.before_first_s
        matches = []
        for item in self.durations:
            if track.roster_agents is not None and item["agent"] not in track.roster_agents:
                continue
            duration = item["duration_s"]
            status, window = "variable_duration", None
            if duration is not None:
                if last_s - start_s > duration + .5:
                    status = "shorter_than_observed_span"
                elif earliest is None:
                    status = "first_appearance_unobserved"
                else:
                    lower, upper = earliest + duration - .5, start_s + duration + .5
                    window = [round(lower, 3), round(upper, 3)]
                    if loss_window is not None:
                        consistent = last_s <= upper and loss_window[1] >= lower
                        status = "timing_compatible" if consistent else "loss_outside_expected_window"
                        if item.get("can_end_early") and loss_window[1] < lower:
                            status = "early_loss_possible"
                    else:
                        status = "end_unobserved"
            matches.append({**item, "review_window_s": window, "timing_status": status})
        return sorted(matches, key=lambda match: match["timing_status"] != "timing_compatible")

    def _end(self, tracks, reason):
        for track in tracks:
            hits = track.hits
            if len(hits) < 3:
                continue
            start_s, end_s = hits[0][0], hits[-1][0]
            missing_s, missing_frame = track.first_missing or (None, None)
            loss_window = [end_s, missing_s] if reason == "no_recent_detection" and missing_s is not None else None
            centers = [point["center"] for _, _, point in hits]
            center = [median(axis) for axis in zip(*centers)]
            shape = self.scope.get("height_px"), self.scope.get("width_px")
            zones = Counter(point.get("zone") for _, _, point in hits).most_common(1)
            teams = {point["team"] for _, _, point in hits if point.get("team") is not None}
            yield {
                **self.scope,
                "first_observed_s": start_s, "last_observed_s": end_s,
                "confirmed_s": hits[2][0], "previous_sample_s": track.before_first_s,
                "first_missing_s": missing_s, "first_missing_source_frame": missing_frame,
                "loss_window_s": loss_window,
                "roster_complete": track.roster_agents is not None,
                "source_frames": [frame for _, frame, _ in hits],
                "center": center,
                **smoke_support(self.scope.get("map"), shape, center, centers),
                "radius_px": median(point["radius_px"] for _, _, point in hits),
                "zone": zones[0][0] if zones[0][1] > len(hits)/2 else None,
                "team": next(iter(teams)) if len(teams) == 1 else None,
                "end_reason": reason,
                "duration_candidates": self._timing(track, start_s, end_s, loss_window),
            }

    def finish(self, reason="end_of_recording"):
        finished = list(self._end(self.tracks, reason))
        self.tracks = []
        self.scope = None
        self.last_sample_s = None
        return finished

    def observe(self, scope, t, source_frame, candidates, roster_agents=None):
        candidates = [disk for disk in candidates if not disk.get("held")]
        # At 4 Hz a 0.51 s window tolerates one missed detection on a visible minimap.
        continuous = self.last_sample_s is not None and 0 < t-self.last_sample_s <= .51
        finished = []
        if scope is None or not continuous:
            finished.extend(self.finish("coverage_interrupted"))
        elif scope != self.scope:
            finished.extend(self.finish("scope_changed"))
        if scope is None:
            return finished

        self.scope = scope
        previous_s = self.last_sample_s
        self.last_sample_s = t
        active = []
        for track in self.tracks:
            last_s = track.hits[-1][0]
            confirmed = len(track.hits) >= 3
            if (confirmed and t-last_s <= .51
                    or not confirmed and last_s == previous_s and t-last_s <= .35):
                active.append(track)
            else:
                finished.extend(self._end([track], "no_recent_detection"))
        self.tracks = active

        edges = []
        for i, track in enumerate(active):
            anchor = track.hits[0][2]["center"]
            for j, candidate in enumerate(candidates):
                distance = dist(anchor, candidate["center"])
                if distance <= 5:
                    edges.append((distance, i, j))
        assigned_tracks, assigned_candidates = set(), set()
        for _, i, j in sorted(edges):
            if i not in assigned_tracks and j not in assigned_candidates:
                track = self.tracks[i]
                track.hits.append((t, source_frame, candidates[j]))
                track.first_missing = None
                if track.roster_agents is None:
                    track.roster_agents = roster_agents
                assigned_tracks.add(i)
                assigned_candidates.add(j)
        for i, track in enumerate(active):
            if i not in assigned_tracks and track.first_missing is None:
                track.first_missing = (t, source_frame)
        for j, point in enumerate(candidates):
            if j not in assigned_candidates:
                self.tracks.append(SmokeTrack([(t, source_frame, point)], previous_s, roster_agents=roster_agents))
        return finished
