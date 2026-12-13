"""Roster-gated minimap evidence. A HUD change alone never supplies coordinates."""
import json
from collections import Counter, deque
from functools import cache
from math import dist
from pathlib import Path

import cv2
import numpy as np

from valo.minimap_gatecrash import gatecrash


# Search horizons in seconds at broadcast scale, not game durations.
MOBILE = {"skye.Q": 9, "sova.C": 10, "fade.C": 5}
REVEAL = {"sova.E": 7, "fade.E": 6}
DEVICES = {"cypher.C", "cypher.E", "killjoy.Q", "killjoy.E", "chamber.C", "chamber.E"}
STATIC = DEVICES | {"viper.E", "killjoy.C", "cypher.Q"}
WINDOWS = {**MOBILE, **REVEAL, "yoru.E": 2}
COLORS = {1: "teal", 2: "red"}


def team_colors(hud, roster, tracks):
    """Team IDs survive halftime. Marker colours need a current orientation."""
    sides = (hud.get("tracking") or {}).get("team_sides") or {}
    colors = hud.get("side_colors") or {}
    if (sides.get("left") and sides.get("right") and sides["left"] != sides["right"]
            and {colors.get("left"), colors.get("right")} == {"teal", "red"}):
        return {sides[s]: colors[s] for s in ("left", "right")}
    votes = {}
    for tr in tracks:
        pid = tr.get("player_id")
        if (pid in roster and tr.get("status") == "visible" and tr.get("team") in COLORS
                and tr.get("agent") == roster[pid]["agent"]):
            votes[pid] = (roster[pid]["team_id"], COLORS[tr["team"]])
    teams = {p["team_id"] for p in roster.values()}
    mapping = {}
    for (team, color), count in Counter(votes.values()).items():
        if count >= 2 and all(t != team or c == color for t, c in votes.values()):
            mapping[team] = color
    if len(teams) == 2 and len(mapping) == 1:
        other, = teams - mapping.keys()
        mapping[other], = set(COLORS.values()) - set(mapping.values())
    if len(set(mapping.values())) != len(mapping) or any(mapping.get(t, c) != c for t, c in votes.values()):
        return {}
    return mapping


@cache
def icons():
    path = Path(__file__).resolve().parents[1] / "config/minimap_ability_icons.json"
    return {name: np.uint8([list(map(int, row)) for row in item["luma"]])
            for name, item in json.loads(path.read_bytes()).items()}


_Y, _X = np.mgrid[-10:11, -10:11]
_RADIUS = np.hypot(_X, _Y)


def marker_color(image, x, y, mobile=False):
    if not (10 <= x < image.shape[1]-10 and 10 <= y < image.shape[0]-10):
        return None
    patch = image[y-10:y+11, x-10:x+11]
    mask = (_RADIUS > 7) & (_RADIUS <= 10) if mobile else _RADIUS <= 5
    diff = patch[:, :, 1].astype(np.int16) - patch[:, :, 2]
    strength = np.median(diff[mask])
    return "teal" if strength >= 16 else "red" if strength <= -19 else None


@cache
def rotated_icons(key):
    template = np.float32(icons()[key])
    angles = sorted(range(0, 360, 15), key=lambda angle: angle % 90)
    return [cv2.warpAffine(template, cv2.getRotationMatrix2D((5, 5), angle, 1), (11, 11))
            for angle in angles]


@cache
def icon_views(key):
    views = rotated_icons(key)
    if key == "cypher.C":
        views = [icons()[key].T, *views]
    values = np.stack(views).reshape(-1, 121)
    values -= values.mean(axis=1, keepdims=True)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def icon_hits(image, gray, key):
    # Compare rotations only where a disc can occur, not on 24 whole minimaps.
    mean = cv2.blur(gray, (11, 11))
    plane = gray
    if key in MOBILE:
        center = cv2.dilate(gray, np.ones((3, 3), np.uint8))
        viable = (center >= 175) & (mean <= 105)
        limit = .56 if key == "sova.C" else .62
    else:
        _, green, red = cv2.split(image)
        chroma = np.abs(cv2.blur(cv2.subtract(green, red, dtype=cv2.CV_16S), (7, 7)))
        if key == "cypher.C":
            # A red wire can have almost the same luma as its disc on EMEA.
            plane = cv2.max(gray, red)
            contrast = cv2.subtract(cv2.blur(plane, (7, 7)), cv2.blur(plane, (11, 11)))
            viable = (chroma >= 13) & (mean <= 120) & (contrast >= 1) & (contrast <= 18)
        else:
            contrast = cv2.subtract(cv2.blur(gray, (7, 7)), mean)
            viable = (chroma >= 13) & (mean <= 120) & (contrast >= 7)
        limit = .68
    rows, cols = np.nonzero(viable[10:-10, 10:-10])
    if not len(rows):
        return []
    patches = np.lib.stride_tricks.sliding_window_view(plane, (11, 11))[rows+5, cols+5]
    values = np.float32(patches).reshape(-1, 121)
    values -= values.mean(axis=1, keepdims=True)
    values /= np.sqrt(np.maximum(1, np.einsum("ij,ij->i", values, values)))[:, None]
    corr = values @ icon_views(key).T
    # Preserve the reviewed orientations. Extra angles require a stronger match.
    primary = corr[:, :5].max(axis=1) if key == "cypher.C" else corr[:, 0]
    best = corr.max(axis=1)
    scores = np.where(best >= .80, best, primary)
    if key == "cypher.C":
        # A low-contrast or angled wire must also match its signed colour glyph.
        weak = np.flatnonzero((scores < limit) & (primary >= .58) & (best >= .62))
        scores[scores < limit] = 0
        if weak.size:
            tone = cv2.subtract(green, red, dtype=cv2.CV_16S)
            chips = np.lib.stride_tricks.sliding_window_view(tone, (11, 11))[rows[weak]+5, cols[weak]+5]
            tint = np.float32(chips).reshape(-1, 121)
            sign = np.sign(tint.mean(axis=1))
            tint -= tint.mean(axis=1, keepdims=True)
            template = icon_views(key)[corr[weak].argmax(axis=1)]
            valid = sign * np.sum(template*tint, axis=1) >= np.maximum(65, .60*np.linalg.norm(tint, axis=1))
            scores[weak[valid]] = best[weak[valid]]
        limit = .62
    hits = []
    for _ in range(6):
        i = scores.argmax()
        value = float(scores[i])
        if value < limit:
            break
        x, y = int(cols[i])+10, int(rows[i])+10
        scores[(cols-cols[i])**2 + (rows-rows[i])**2 <= 100] = 0
        color = marker_color(image, x, y, key in MOBILE)
        if color and key == "cypher.C":
            # Red wall segments can match the glyph but not the surrounding disc.
            if color == "red" and value < .75:
                chip = image[y-10:y+11, x-10:x+11][_RADIUS <= 7]
                coverage = np.mean(chip[:, 2].astype(np.int16) - chip[:, 1] >= 10)
                if coverage < (.90 if value < .68 else .75):
                    continue
            # A view cone tints the whole disc. Its bright wire glyph can still
            # have the opposite colour relative to the darker background.
            patch = image[y-5:y+6, x-5:x+6]
            tone = patch[:, :, 1].astype(np.int16) - patch[:, :, 2]
            luma = plane[y-5:y+6, x-5:x+6]
            bright = luma > luma.mean()
            contrast = tone[bright].mean() - tone[~bright].mean()
            if (color == "red" and contrast >= 16) or (color == "teal" and contrast <= -19):
                continue
        if color and key in DEVICES and np.median(gray[y-6:y+7, x-6:x+7]) > 104:
            # A bright corner of the broadcast behind a map edge can match Spycam.
            continue
        if color:
            hits.append(dict(center=[x, y], color=color, correlation=round(value, 3)))
    return hits


def recheck_devices(image, gray, key, color, prior, players):
    """Only a currently visible, confirmed, full set can replace the global scan."""
    if len(prior) != (2 if key == "cypher.C" else 1):
        return []
    hits = []
    for old in prior:
        x, y = old["center"]
        if (old["color"] != color or "confirmed_at_s" not in old
                or any(dist(p, (x, y)) < 40 for p in players)):
            return []
        left, top = max(x-14, 0), max(y-14, 0)
        roi = np.s_[top:y+15, left:x+15]
        found = icon_hits(image[roi], gray[roi], key)
        if not found or found[0]["color"] != color:
            return []
        hit = found[0]
        a, b = hit["center"]
        hit["center"] = [a+left, b+top]
        if dist(hit["center"], old["center"]) > 4:
            return []
        hits.append(hit)
    return hits


def still_present(image, gray, key, color, center):
    """Weaker evidence at a known stationary point can prevent a false loss, never move it."""
    x, y = center
    patch = gray[y-8:y+9, x-8:x+9]
    return (marker_color(image, x, y) == color and np.median(patch[2:-2, 2:-2]) < 115
            and cv2.matchTemplate(patch, icons()[key], cv2.TM_CCOEFF_NORMED).max() >= .4)


def nearby_camera(image, gray, color, origin, before):
    # A recent use and the owner's actual position justify a local search.
    # Rotation affects the glyph, never the identity of the installation.
    x, y = map(round, origin)
    left, top = max(0, x-80), max(0, y-80)
    patch = gray[top:y+81, left:x+81]
    best = np.maximum.reduce([cv2.matchTemplate(patch, np.rint(view).astype(np.uint8), cv2.TM_CCOEFF_NORMED)
                              for view in rotated_icons("cypher.E")])
    best[cv2.blur(patch, (11, 11))[5:-5, 5:-5] > 105] = 0
    local = image[top:y+81, left:x+81]
    chroma = local[:, :, 1].astype(np.float32) - local[:, :, 2]
    if color == "red":
        chroma *= -1
    best[cv2.blur(chroma, (7, 7))[5:-5, 5:-5] < 14] = 0
    for _ in range(10):
        _, score, _, (i, j) = cv2.minMaxLoc(best)
        if score < .60:
            break
        cx, cy = left+i+5, top+j+5
        if (marker_color(image, cx, cy) == color and 12 < dist(origin, [cx, cy]) <= 80
                and marker_color(before, cx, cy) != color):
            return dict(center=[cx, cy], color=color, correlation=round(score, 3), source="near_cast")
        cv2.circle(best, (i, j), 8, 0, -1)


@cache
def ring_kernel(radius):
    y, x = np.mgrid[-48:49, -48:49]
    offset = abs(np.hypot(x, y) - radius)
    mid, edge = offset < .9, abs(offset - 2.5) < .9
    return np.float32(edge / edge.sum() - mid / mid.sum())


def scan_ring(image, gray, key, color):
    # Half-scale contrast between the scan circle and the adjacent two bands.
    # On these recordings opposing pulses are dark, friendly ones are teal.
    if color == "teal":
        channel = image[:, :, 2].astype(np.float32) - image[:, :, 1]
        plane = np.clip(channel, -50, 50)
    else:
        plane = np.float32(gray.clip(60, 160)) - 105
    small = cv2.resize(plane, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    kernel = ring_kernel(43 if key == "sova.E" else 42)
    score = cv2.matchTemplate(np.pad(small, 48), kernel, cv2.TM_CCORR)
    _, value, _, (x, y) = cv2.minMaxLoc(score)
    x, y = x * 2, y * 2
    if value >= (6.5 if color == "teal" else 10) and marker_color(image, x, y) == color:
        return dict(center=[x, y], color=color, ring_contrast=round(value, 2))


def bind_wall_segments(segments):
    # Mouths in the calibrated 389 x 390 crop. Each half must point along the same cast.
    for entrance, exit_room in [((57, 162), (360, 194)), ((233, 154), (189, 166))]:
        for first in segments:
            far, near = sorted(first, key=lambda p: dist(p, entrance), reverse=True)
            if dist(near, entrance) > 11 or dist(far, near) < 52:
                continue
            for second in segments:
                if second is first:
                    continue
                start, end = sorted(second, key=lambda p: dist(p, exit_room))
                if dist(start, exit_room) > 12 or dist(start, end) < 52:
                    continue
                dot = sum((b-a)*(d-c) for a,b,c,d in zip(far,near,start,end))
                if dot >= .98 * dist(far, near) * dist(start, end):
                    return first, second


def wall_hit(lines, color, previous, map_name=None):
    segments = [c["endpoints"] for c in lines if c.get("line_color") == color
                and c.get("subtype") == "wall-like"]
    matches = [ends for ends in segments if dist(*ends) >= 80]
    if map_name == "bind":
        pair = bind_wall_segments(segments)
        if pair and (not previous or near_line(previous, pair[0])):
            return dict(endpoints=pair[0], continuation=pair[1], color=color)
        # A previously matched short section may remain visible after the exit is obscured.
        if previous:
            matches.extend(ends for ends in segments if 65 <= dist(*ends) < 80 and near_line(previous, ends))
    if not matches:
        return None
    if previous:
        matches.sort(key=lambda ends: max(dist(a, b) for a, b in zip(previous, ends)))
    else:
        matches.sort(key=lambda ends: -dist(*ends))
    return dict(endpoints=matches[0], color=color)


def near_line(a, b):
    return max(dist(p, q) for p, q in zip(a, b)) <= 14


class Device:
    """Single-slot deployable. Missing pixels never establish destruction or recall."""

    def __init__(self):
        self.center = self.last_seen = self.ready = self.spent = None
        self.lost = self.return_flag = False

    def observe(self, t, center, changes, covered=False):
        flags = []
        if "ability_charges_gained" in changes:
            self.ready, self.spent = t, None
            flags.append(dict(type="slot_ready"))
        if "ability_used_possible" in changes and self.ready is not None and self.spent is None:
            self.spent = t
            flags.append(dict(type="used_again_possible", ready_s=self.ready))
        if self.center is not None and not self.lost and not covered and t - self.last_seen >= 1.2:
            if center is None or dist(self.center, center) > 10:
                self.lost = True
                flags.append(dict(type="position_lost", center=self.center, last_seen_s=self.last_seen))
        if self.lost and self.ready is not None and self.ready >= self.last_seen - .5 and not self.return_flag:
            self.return_flag = True
            flags.append(dict(type="recall_possible", center=self.center, ready_s=self.ready))
        if center is not None:
            if self.center is None:
                flags.append(dict(type="first_seen", center=center))
            elif dist(self.center, center) > 10:
                if not self.lost:
                    return flags
                moved = self.return_flag and self.spent is not None and 0 <= t-self.spent <= 5
                flags.append(dict(type="redeployed_possible" if moved else "new_position",
                                  previous=self.center, center=center, last_seen_s=self.last_seen))
            elif self.lost:
                flags.append(dict(type="seen_again", center=center))
            if self.lost or self.center is None:
                self.ready = self.spent = None
                self.lost = self.return_flag = False
            self.center, self.last_seen = center, t
        return flags


class UtilityTracker:
    def __init__(self):
        self.scope = self.time = self.round = None
        self.windows = {}
        self.devices = {}
        self.camera_casts = {}
        self.camera_history = deque(maxlen=12)
        self.previous = {}
        self.first_scans = {}
        self.full_scans = {}
        self.sites = {}

    def observe(self, image, tracking, hud):
        t = tracking["timestamp_s"]
        clock = (hud or {}).get("tracking") or {}
        if (image is None or not tracking["tracked"] or tracking["phase"] not in ("live", "preround")
                or not hud or hud.get("status") == "rejected_hud" or clock.get("identity_suspended")
                or clock.get("locating_teams")):
            return {}
        roster = {p["player_id"]: p for p in hud.get("roster") or ()
                  if p.get("player_id") and p.get("team_id") and p.get("agent")}
        counts = Counter((p["team_id"], p["agent"]) for p in roster.values())
        roster = {k: p for k, p in roster.items() if counts[p["team_id"], p["agent"]] == 1}
        if not roster:
            return {}
        scope = tracking["tracking_map"], clock.get("map_epoch"), tracking["segment"]
        number = clock.get("round_from_score")
        if (scope != self.scope or not 0 < t-self.time <= 2
                or number is not None and self.round is not None and number != self.round):
            self.windows.clear()
            self.previous.clear()
            self.devices.clear()
            self.sites.clear()
            self.first_scans.clear()
            self.full_scans.clear()
            self.camera_casts.clear()
            self.camera_history.clear()
            self.round = None
        elif t-self.time > .51:
            self.previous.clear()
        self.scope, self.time = scope, t
        self.sites = {site: info for site, info in self.sites.items() if t-info[1] <= 2}
        if number is not None:
            self.round = number
        tracks = tracking["with_hud"]
        players = [tr["center"] for tr in tracks if tr.get("status") == "visible"
                   and tr.get("kind") == "player" and tr.get("center")]
        players.extend(c["center"] for c in tracking["candidates"]
                       if c.get("kind") == "player" and c.get("center"))
        colors = team_colors(hud, roster, tracks)
        changes = {}
        for e in hud.get("events", ()):
            pid = e.get("player_id")
            if (e.get("crosses_replay") or tracking["phase"] != "live" or pid not in roster or e.get("timestamp_s") != t
                    or e.get("agent") != roster[pid]["agent"] or e.get("team_id") != roster[pid]["team_id"]
                    or (number and e.get("round_number") and number != e["round_number"])):
                continue
            key = f"{e['agent']}.{e.get('ability_slot')}"
            changes.setdefault((pid, key), set()).add(e["type"])
            if key in WINDOWS and e["type"] == "ability_used_possible":
                self.windows[pid, key] = t
            if key == "cypher.E" and e["type"] == "ability_used_possible":
                before = next((im for at, im in reversed(self.camera_history) if .9 <= t-at <= 2), None)
                if before is None:
                    continue
                for tr in tracks:
                    if tr.get("player_id") == pid and tr.get("status") == "visible":
                        self.camera_casts[pid] = t, tr["center"], before
                        break
        if any(p["agent"] == "cypher" for p in roster.values()):
            while self.camera_history and t - self.camera_history[0][0] > 2:
                self.camera_history.popleft()
            self.camera_history.append((t, image.copy()))
        self.windows = {k: start for k, start in self.windows.items() if t-start <= WINDOWS[k[1]]}
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        actions, visible, flags, current, matches = [], [], [], {}, {}
        for pid, player in roster.items():
            team = player["team_id"]
            color = colors.get(team)
            if player["agent"] == "yoru":
                ident = pid, "yoru.E"
                if color and tracking["phase"] == "live" and player.get("state") != "dead":
                    prior = self.previous.get(ident)
                    hit = gatecrash(image, tracking["candidates"], color, prior, t, ident in self.windows)
                    if hit:
                        current[ident] = hit
                        if hit["samples"] >= 3:
                            visible.append(dict(player_id=pid, team_id=team, ability="yoru.E",
                                                **{k: v for k, v in hit.items() if k != "seen"}))
                    elif prior and prior["color"] == color and t-prior["seen"] <= 1:
                        current[ident] = prior
                continue
            keys = sorted(k for k in STATIC if k.startswith(player["agent"] + "."))
            keys.extend(k for p, k in self.windows if p == pid and k.startswith(player["agent"] + "."))
            for key in keys:
                owner = dict(player_id=pid, team_id=team, ability=key)
                ident = pid, key
                if ident in self.windows:
                    owner["hud_at_s"] = self.windows[ident]
                if key in STATIC:
                    # A device may already be down when the broadcast first shows the map.
                    # Start per owner as soon as the roster and team colour are usable.
                    if key != "viper.E" and key not in icons():
                        owner["scan"] = "unsupported"
                    elif not color:
                        owner["scan"] = "waiting_for_side"
                    else:
                        start, phase = self.first_scans.setdefault((pid, key, color), (t, tracking["phase"]))
                        owner.update(scan="full_map", scan_started_s=start, scan_started_phase=phase)
                actions.append(owner)
                prior = self.previous.get(ident, [])
                hits = []
                if color and key == "viper.E":
                    hit = wall_hit(tracking["candidates"], color, prior[0]["endpoints"] if prior else None,
                                   tracking["tracking_map"])
                    if hit:
                        hits.append(hit)
                elif color and key in REVEAL:
                    hit = scan_ring(image, gray, key, color)
                    if hit:
                        hits.append(hit)
                elif color and key in icons():
                    if (key in DEVICES and key not in matches and ident not in changes
                            and t - self.full_scans.get(ident, -1) < 1):
                        hits = recheck_devices(image, gray, key, color, prior, players)
                    if hits:
                        owner["scan"] = "local_check"
                    else:
                        if key not in matches:
                            matches[key] = icon_hits(image, gray, key)
                        if key in DEVICES:
                            self.full_scans[ident] = t
                        hits = [h for h in matches[key] if h["color"] == color]
                    if not hits and key == "cypher.E" and pid in self.camera_casts:
                        cast, origin, before = self.camera_casts[pid]
                        if t-cast <= 2:
                            hit = nearby_camera(image, gray, color, origin, before)
                            if hit:
                                hits.append(hit)
                if key in DEVICES:
                    # A passing view cone can recolour a stationary glyph. Abstain
                    # during the conflict without extending the previous sighting.
                    hits = [h for h in hits if not any(
                        kind == key and seen_color != color and dist(xy, h["center"]) <= 4
                        for (kind, xy), (seen_color, _) in self.sites.items())]
                if key != "cypher.C":
                    hits = hits[:1]
                current[ident] = hits[:2]
                stable = []
                for hit in current[ident]:
                    count = 0
                    if key in STATIC:
                        hit.update(first_seen_s=t, first_seen_phase=tracking["phase"])
                    for old in prior:
                        if old["color"] != color or old.get("hud_at_s") != owner.get("hud_at_s"):
                            continue
                        if key == "viper.E":
                            close = near_line(hit["endpoints"], old["endpoints"])
                        else:
                            close = dist(hit["center"], old["center"]) <= (20 if key in MOBILE else 4)
                        if close:
                            count = old["samples"]
                            if key in STATIC:
                                hit.update(first_seen_s=old["first_seen_s"], first_seen_phase=old["first_seen_phase"])
                                if "confirmed_at_s" in old:
                                    hit["confirmed_at_s"] = old["confirmed_at_s"]
                            break
                    hit["samples"] = count + 1
                    if "hud_at_s" in owner:
                        hit["hud_at_s"] = owner["hud_at_s"]
                    if hit["samples"] >= (2 if key in WINDOWS else 3):
                        if key in STATIC:
                            hit.setdefault("confirmed_at_s", t)
                        if key in DEVICES:
                            self.sites[key, tuple(hit["center"])] = color, t
                        stable.append(hit)
                        visible.append({**owner, **hit})
                if key in DEVICES and key != "cypher.C":
                    device = self.devices.setdefault(ident, Device())
                    covered = not color or (device.center is not None and any(
                        tr.get("kind") == "player" and tr.get("status") == "visible"
                        and dist(tr["center"], device.center) < 17 for tr in tracks))
                    center = stable[0]["center"] if stable else None
                    if (not center and not covered and device.center and not device.lost
                            and still_present(image, gray, key, color, device.center)):
                        center = device.center
                    for flag in device.observe(t, center, changes.get(ident, ()), covered):
                        if flag["type"] == "first_seen":
                            flag.update(first_seen_s=stable[0]["first_seen_s"], confirmed_at_s=t,
                                        first_seen_phase=stable[0]["first_seen_phase"])
                        flags.append({**owner, **flag})
        self.previous = current
        return dict(search=actions, candidates=visible, flags=flags)
