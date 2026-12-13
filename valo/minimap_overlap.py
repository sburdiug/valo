"""Causal location hypotheses for a living player who disappeared into a marker."""
from heapq import heappop, heappush
from math import dist, sqrt


DIAGONAL = sqrt(2)
STEPS = ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
         (1, 1, DIAGONAL), (-1, 1, DIAGONAL), (1, -1, DIAGONAL), (-1, -1, DIAGONAL))


def walking_distance(atlas, routes, origin, destination, budget, *, extra_cost=None, path=None):
    """Shortest eight-neighbour raster path within budget, respecting directed zone links."""
    x0, y0 = origin
    x1, y1 = destination
    if path is not None:
        path.clear()
    height, width = atlas.shape
    if not (0 <= x0 < width and 0 <= x1 < width and 0 <= y0 < height and 0 <= y1 < height):
        return None
    if not atlas[y0, x0] or not atlas[y1, x1]:
        return None
    # Octile distance is a lower bound for paths around walls and across directed drops.
    def remaining(x, y):
        dx, dy = abs(x1-x), abs(y1-y)
        return max(dx, dy) + (DIAGONAL - 1) * min(dx, dy)

    queue = [(remaining(x0, y0), 0., x0, y0)]
    best = {(x0, y0): 0.}
    parents = {} if path is not None else None
    while queue:
        estimate, negative_distance, x, y = heappop(queue)
        travelled = -negative_distance
        if estimate > budget:
            break
        if (x, y) == (x1, y1):
            if path is not None:
                path.append((x, y))
                while path[-1] != (x0, y0):
                    path.append(parents[path[-1]])
                path.reverse()
            return travelled
        if travelled > best[x, y]:
            continue
        zone = atlas[y, x]
        for dx, dy, cost in STEPS:
            nx, ny = x+dx, y+dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            other = atlas[ny, nx]
            if not other or not routes[zone, other]:
                continue
            if dx and dy:
                # Do not cut diagonally across a wall corner or a forbidden drop.
                sides = (atlas[ny, x], atlas[y, nx])
                if not all(s and routes[zone, s] and routes[s, other] for s in sides):
                    continue
            if extra_cost is not None:
                # Nonnegative surcharges preserve the octile lower bound.
                cost *= 1 + (extra_cost[y, x] + extra_cost[ny, nx]) * .5
            length = travelled + cost
            estimate = length + remaining(nx, ny)
            if estimate <= budget and length < best.get((nx, ny), float("inf")):
                best[nx, ny] = length
                if parents is not None:
                    parents[nx, ny] = x, y
                heappush(queue, (estimate, -length, nx, ny))
    return None


def current_living_ids(hud, timestamp):
    if not hud or hud.get("recognition_applied") is False or hud.get("tracking", {}).get("identity_suspended"):
        return set()
    if abs(hud.get("timestamp_s", timestamp) - timestamp) > .01:
        return set()
    if "players" not in hud:
        return {p["id"] for p in hud.get("roster", []) if p.get("state") == "alive"}
    living = set()
    for card in hud["players"]:
        fixed = card.get("confirmed") or {}
        if (card.get("state") == fixed.get("state") == "alive" and fixed.get("player_id")
                and card.get("agent") == fixed.get("agent")):
            living.add(fixed["player_id"])
    return living


class OverlapLocations:
    def __init__(self):
        self.previous = {}
        self.contacts = {}
        self.time = None

    def annotate(self, rows, timestamp, living, atlas, routes):
        if self.time is None or not 0 < timestamp - self.time <= .76:
            self.previous.clear()
            self.contacts.clear()
        self.time = timestamp
        players = [r for r in rows if r["kind"] == "player"]
        visible = {r["id"]: r for r in players if r["status"] in ("visible", "merged", "ambiguous")}
        areas = {}
        for r in visible.values():
            areas.setdefault(tuple(r["center"]), set()).add(r["id"])
        missing = [r for r in players if r["status"] == "missing" and r["identity_locked"]]
        self.contacts = {r["id"]: self.contacts[r["id"]] for r in missing if r["id"] in self.contacts}
        for row in missing:
            key = row["id"]
            origin = tuple(row["center"])
            prior = self.previous.get(key)
            if prior and (prior["status"] == "merged" or
                          (prior.get("members") and prior.get("position_source") in ("group_portrait", "carrier_badge"))):
                self.contacts[key] = set(prior["members"]) - {key}
            elif prior and prior["status"] == "visible":
                # A formerly shared marker can reappear with just the upper player's face.
                # A new possible host needs actual contact before the track went missing.
                self.contacts[key] = {i for i, p in self.previous.items()
                                      if i != key and dist(p["center"], origin) <= 10}
            age = timestamp - row["last_seen_s"]
            if (row.get("group_candidates") or not row.get("zone") or key not in self.contacts
                    or not (0 < age <= 6 and row.get("player_id") in living)):
                continue
            if any(p.get("player_id") == row["player_id"] or
                   (p["team"], p["agent"]) == (row["team"], row["agent"]) for p in visible.values()):
                continue
            # Use icon extent only as localization tolerance. Time always advances from
            # the last observation: an inference cannot renew itself or start a track.
            budget = 9 + 45 * age
            area = unique_area(origin, self.contacts[key], areas, visible, atlas, routes, budget, age)
            if area is None:
                continue
            center, ids, distance = area
            row["overlap_hypothesis"] = {
                "center": list(center), "zone": visible[min(ids)]["zone"], "members": sorted(ids),
                "last_observed_s": row["last_seen_s"], "group_observed_s": timestamp,
                "distance_px": round(distance, 2), "elapsed_s": round(age, 3),
            }
        self.previous = visible


def unique_area(origin, contacts, areas, visible, atlas, routes, budget, age):
    eligible = []
    for center, ids in areas.items():
        linked = bool(ids & contacts)
        if (not linked and len(ids) < 2) or dist(origin, center) > budget:
            continue
        if not visible[min(ids)].get("zone"):
            return None  # Unknown geography cannot rule out a competing area.
        distance = walking_distance(atlas, routes, origin, center, budget)
        if distance is not None:
            # A distant group without entry evidence still competes with a
            # previous partner, but cannot by itself locate the missing player.
            supported = linked or (age <= 1 and distance <= 18)
            eligible.append((center, ids, distance) if supported else None)
    if len(eligible) != 1 or eligible[0] is None:
        return None
    center, ids, distance = eligible[0]
    for other, other_ids in areas.items():
        if other == center or min(dist(other, center), dist(other, origin)) > 17 or dist(other, origin) > budget:
            continue
        if not visible[min(other_ids)].get("zone") or walking_distance(atlas, routes, origin, other, budget) is not None:
            return None
    return center, ids, distance
