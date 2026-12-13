"""Optional live sight-line hypotheses for the current minimap sample."""
from collections import Counter
from functools import lru_cache

import cv2
import numpy as np

from valo.minimap_detour import obstacles, open_lines, other_smoke
from valo.minimap_overlap import current_living_ids
from valo.minimap_passage import SmokeDisk
from valo.minimap_route_graph import terrain
from valo.minimap_team_preview import line


@lru_cache(maxsize=8)
def _solid(name):
    ground = terrain(name)
    if ground is not None:
        try:
            return obstacles(name, ground[0])
        except ValueError:
            return None  # The map has no aligned transparent reference.


def _endpoint(blocked, origin, circle):
    vector = np.subtract(circle.center, origin)
    distance = np.linalg.norm(vector)
    if distance <= circle.radius:
        return None
    axis = vector / distance
    lateral = np.array([-axis[1], axis[0]])
    # Sample across the diameter, preferring longer clear rays near its middle.
    offsets = np.array([0, .2, -.2, .4, -.4, .6, -.6, .8, -.8, .95, -.95])
    through = vector + offsets[:, None] * circle.radius * lateral
    ends = origin + through * (1 + circle.radius / distance * np.array([3, 2, 1.1])[:, None, None])
    ends = np.rint(ends.reshape(-1, 2)).astype(int)
    delta = ends - origin
    length2 = (delta**2).sum(axis=1)
    dot = delta @ vector
    crosses = ((dot > 0) & (dot < length2) & (dot**2 > (distance**2-circle.radius**2)*length2)
               & (((ends-circle.center)**2).sum(axis=1) > circle.radius**2))
    ends = ends[crosses]
    clear = ends[open_lines(blocked, origin, ends)]
    if len(clear):
        return tuple(map(int, clear[0]))


@lru_cache(maxsize=32)
def sight_rays(name, shape, circles, origins):
    """Cache only geometry. A fresh HUD association is required on every draw."""
    solid = _solid(name)
    if solid is None or solid.shape != shape:
        return ()
    rays = []
    for circle in circles:
        if circle.kind != "one_way_candidate":
            continue
        blocked = solid | other_smoke(shape, circles, circle)
        for start in origins:
            end = _endpoint(blocked, start, circle)
            if end:
                rays.append((start, end))
    return tuple(rays)


def observers(tracking, hud, colors):
    t = tracking["timestamp_s"]
    if (not hud or hud.get("timestamp_s") != t or hud.get("status") == "rejected_hud"
            or tracking.get("phase") != "live"):
        return {}
    living = current_living_ids(hud, t)
    for event in hud.get("events", ()):
        if event["type"] == "killfeed_elimination":
            living.discard((event.get("victim") or {}).get("player_id"))
        elif event["type"] in ("death", "player_died"):
            living.discard(event.get("player_id") or event.get("id"))
    cards = {}
    for card in hud.get("players", ()):
        fixed = card.get("confirmed") or {}
        pid = fixed.get("player_id")
        if pid in living and card.get("player_id", pid) == pid:
            cards[pid] = fixed
    sides = (hud.get("tracking") or {}).get("team_sides") or {}
    teams = {color: sides.get(side) for side, color in (hud.get("side_colors") or {}).items()}
    team_color = {1: "teal", 2: "red"}
    visible = [p for p in tracking["with_hud"] if p["kind"] == "player" and p["status"] == "visible"
               and not p.get("end_reason") and p.get("player_id") in cards]
    counts = Counter(p["player_id"] for p in visible)
    result = {}
    for p in visible:
        pid = p["player_id"]
        if (counts[pid] != 1 or not p.get("identity_locked") or p.get("last_seen_s") != t
                or not p.get("center") or p.get("subtype") == "possible_yoru_decoy" or p.get("team") not in team_color
                or not p.get("agent") or p["agent"] != cards[pid].get("agent")
                or not cards[pid].get("team_id") or teams.get(team_color[p["team"]]) != cards[pid]["team_id"]):
            continue
        if pid in colors:
            result[tuple(map(round, p["center"]))] = colors[pid]
    return result


def draw_one_way(image, tracking, hud, colors):
    disks = [d for d in tracking.get("smoke", {}).get("circles", ()) if not d.get("held")]
    if not any(d.get("smoke_kind") == "one_way_candidate" for d in disks):
        return
    circles = tuple(SmokeDisk(tuple(d["center"]), d["radius_px"], d.get("smoke_kind"), ()) for d in disks)
    for circle in circles:
        if circle.kind == "one_way_candidate":
            cv2.circle(image, circle.center, round(circle.radius), (62, 165, 255), 1, cv2.LINE_AA)
    players = observers(tracking, hud, colors)
    if players:
        for start, end in sight_rays(tracking["tracking_map"], image.shape[:2], circles, tuple(players)):
            line(image, start, end, players[start], "gap")
            cv2.circle(image, end, 3, players[start], 1, cv2.LINE_AA)
