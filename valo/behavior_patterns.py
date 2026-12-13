"""Repeated observations across rounds of a single map in a match export."""

from collections import Counter, defaultdict
import csv
from itertools import groupby, islice
import json
from math import hypot, isfinite
from pathlib import Path
from typing import NamedTuple

from valo.local_files import safe_child
from valo.log_limits import checked_lines
from valo.minimap_route_graph import route_graph


class Player(NamedTuple):
    team: str
    side: str
    name: str
    agent: str


class Point(NamedTuple):
    t: float
    track: str
    zone: str
    x: float
    y: float


def _csv(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


def _key(row):
    return row.get("match_id"), str(row["map_epoch"]), row.get("hud_player_id") or row.get("player_id")


def _player(row, roster, info):
    card = roster.get(_key(row))
    if not card or not card["name"] or not card["agent"] or row["team_id"] != card["team_id"]:
        return None
    teams = info["teams"]
    team = teams.get(card["team_id"])
    if not team:
        return None
    attack = info.get("attack")
    side = "unknown" if attack not in teams.values() else "attack" if attack == team else "defense"
    return Player(team, side, card["name"], card["agent"])


def _lane(zone):
    parts = zone.split(":")[1].split("_")
    if parts[0] in ("a", "b", "c"):
        return parts[0].upper()
    if "mid" in parts:
        return "Центр"
    return None


def _label(zones):
    labels = {"ct": "CT", "deff": "Def", "entracne": "Entrance", "enctrance": "Entrance",
              "entrence": "Entrance", "looby": "Lobby", "tp": "TP", "entr": "Entrance"}
    return " → ".join(" ".join(labels.get(word, word.title()) for word in z.split(":")[1].split("_"))
                      for z in zones)


def _paths(points, graph):
    """4 Hz. Never bridge a missing sample, a changed identity or a non-walkable jump."""
    path = []
    for p in points:
        if path:
            prev = path[-1]
            dt = p.t - prev.t
            if (not 0 < dt <= .31 or prev.track != p.track or
                    hypot(p.x - prev.x, p.y - prev.y) > 55 * dt + 3 or
                    (p.zone != prev.zone and p.zone not in graph[prev.zone]["adjacent"])):
                yield path
                path = []
        path.append(p)
    if path:
        yield path


def _waypoints(path):
    """Keep actual samples at both ends of a crossing, corners and ~0.75 s intervals."""
    kept = [path[0]]
    for i in range(1, len(path) - 1):
        a, b, c = kept[-1], path[i], path[i + 1]
        # Extra distance via b retains turns even if the player doubles back.
        extra = (hypot(a.x - b.x, a.y - b.y) + hypot(b.x - c.x, b.y - c.y)
                 - hypot(a.x - c.x, a.y - c.y))
        if b.t - a.t >= .70 or a.zone != b.zone or b.zone != c.zone or extra >= .5:
            kept.append(b)
    kept.append(path[-1])
    return [[p.t, p.x, p.y, p.zone] for p in kept]


def _positions(directory, map_name, rounds, roster, graph, coverage):
    rows = (r for r in _csv(safe_child(directory, "positions.csv"))
            if r["map"] == map_name and r["phase"] == "live" and r["round"])
    for scope, segment in groupby(rows, lambda r: (int(r["round"]), r["map_epoch"], r["track_segment"])):
        n = scope[0]
        if n not in rounds:
            continue
        info = rounds[n]
        tracks = defaultdict(list)
        for t, frame in groupby(segment, lambda r: float(r["timestamp_s"])):
            if not info["start_s"] <= t <= info["end_s"]:
                continue
            frame = list(frame)
            ids = Counter(r["hud_player_id"] for r in frame)
            names = Counter((r["team_id"], r["match_player_key"]) for r in frame)
            coverage["live_positions"] += len(frame)
            for r in frame:
                if (r["position_status"] != "visible" or r["hud_state"] != "alive" or r.get("relocation")
                        or r["position_source"] not in ("marker", "locked_portrait", "carrier_badge")
                        or not r["track_id"] or not r["hud_player_id"] or ids[r["hud_player_id"]] != 1
                        or names[r["team_id"], r["match_player_key"]] != 1 or r["zone"] not in graph):
                    continue
                player = _player(r, roster, info)
                if not player or player.agent != r["agent"] or player.name.casefold() != r["match_player_key"]:
                    continue
                x, y = float(r["x_px"]), float(r["y_px"])
                if isfinite(x) and isfinite(y):
                    tracks[player].append(Point(t, r["track_id"], r["zone"], x, y))
                    coverage["accepted_positions"] += 1
        if tracks:
            yield n, tracks


def _together(crossings):
    """First group of distinct players whose departures and arrivals agree within five seconds."""
    crossings.sort()
    for i, (start, end, _, first_zones) in enumerate(crossings):
        selected = {}
        low = high = end
        for a, b, player, _ in crossings[i:]:
            if a - start > 5:
                break
            if player not in selected and max(high, b) - min(low, b) <= 5:
                selected[player] = b
                low, high = min(low, b), max(high, b)
        if len(selected) >= 2:
            return start, high, sorted(selected), first_zones


def _crossings(path, name, edges, turns):
    """A rotation hypothesis requires sustained flank sightings by the same continuous track."""
    previous = None
    for lane, consecutive in groupby(path, lambda p: _lane(p.zone)):
        if lane not in ("A", "B", "C"):
            continue
        span = list(consecutive)
        if span[-1].t - span[0].t < .70:
            continue
        if previous and lane != _lane(previous.zone) and 2 <= span[0].t - previous.t <= 40:
            turns[_lane(previous.zone), lane].append(
                (previous.t, span[0].t, name, (previous.zone, span[0].zone)))
        previous = span[-1]

    spans = [list(points) for _, points in groupby(path, lambda p: p.zone)]
    for i in range(1, len(spans)):
        a, b = spans[i-1:i+1]
        if min(len(a), len(b)) >= 2:
            edge = (a[-1].zone, b[0].zone)
            edges[edge].append((a[-1].t, b[0].t, name, edge))
            if i >= 2 and len(spans[i-2]) >= 2:
                origin = spans[i-2][-2]
                if origin.zone != b[0].zone and b[1].t - origin.t <= 25:
                    yield origin.t, b[1].t, (origin.zone, *edge)


def _flank(point):
    if not any(word in point.zone for word in ("lobby", "looby", "spawn")):
        lane = _lane(point.zone)
        if lane in ("A", "B", "C"):
            return lane


def _pivot(frames, plant, team, n):
    """Two group sightings in one segment. No path, plant site or intent is inferred."""
    groups = sorted((key, players) for key, players in frames.items() if len(players) >= 3)
    near = [(t, lane, players) for (t, lane), players in frames.items()
            if plant - 2 <= t and len(players) >= 2]
    for (end, b), last in reversed(groups):
        if end < plant - 20:
            break
        if not any(t >= end and lane == b and len(players.keys() & last.keys()) >= 2
                   for t, lane, players in near):
            continue
        for (start, a), first in reversed(groups):
            if a == b or end - start < 5:
                continue
            shared = sorted(first.keys() & last.keys())
            if len(shared) >= 2:
                zones = [Counter(group.values()).most_common(1)[0][0] for group in (first, last)]
                return dict(team=team, side="attack", round=n, start_s=start, end_s=end,
                            from_lane=a, to_lane=b, players=shared, zones=zones,
                            first_players=sorted(first), last_players=sorted(last), plant_s=plant,
                            label=f"{a} раньше → {b} перед установкой", hypothesis=True)


def _abilities(directory, map_name, rounds, roster, graph):
    source = safe_child(directory, "abilities.jsonl")
    if not source.is_file():
        return
    with source.open("rb") as stream:
        for line in checked_lines(stream):
            row = json.loads(line)
            if (row["map"] != map_name or row["type"] != "ability_candidate" or row["phase"] != "live"
                    or row["round"] not in rounds or row.get("held")):
                continue
            info = rounds[row["round"]]
            t = row["timestamp_s"]
            if not info["start_s"] <= t <= info["end_s"]:
                continue
            player = _player(row, roster, info)
            if not player or not row["ability"].startswith(player.agent + "."):
                continue
            hud = row.get("hud_at_s")
            if row.get("samples", 0) < (2 if hud is not None and info["start_s"] <= hud <= t else 3):
                continue
            zones = row.get("endpoint_zones") or [row.get("zone")]
            if all(z in graph for z in zones):
                yield row["round"], player, t, row["ability"], tuple(sorted(zones))


def analyze(directory: Path, map_name: str, rounds: dict[int, dict], plants: dict[int, float] | None = None) -> dict:
    """Return one observation per pattern per actual round, without mixing sides."""
    graph = (route_graph(map_name) or {}).get("zones", {})
    roster = {_key(r): r for r in _csv(safe_child(directory, "rosters.csv")) if r["map"] == map_name}
    coverage = dict(rounds=len(rounds), live_positions=0, accepted_positions=0, graph_available=bool(graph))
    result = dict(map=map_name, player_routes=[], team_routes=[], formations=[], abilities=[],
                  rotations=[], pivots=[], per_round=[], paths=[], coverage=coverage)
    eligible, patterns = defaultdict(set), defaultdict(dict)
    openings, rotations, pivots, paths = {}, {}, {}, defaultdict(list)

    def record(kind, owner, n, label, zones, start, end, names, ability=None):
        team, side, player, agent = owner
        if side != "unknown":
            key = kind, team, side, player, agent, label, zones, ability
            example = dict(round=n, start_s=start, end_s=end, players=names)
            if n not in patterns[key] or start < patterns[key][n]["start_s"]:
                patterns[key][n] = example

    for n, tracks in _positions(directory, map_name, rounds, roster, graph, coverage):
        for (team, side), members in groupby(sorted(tracks), lambda p: p[:2]):
            owner = (team, side, None, None)
            edges, turns, frames = defaultdict(list), defaultdict(list), defaultdict(dict)
            plant = (plants or {}).get(n) if side == "attack" else None
            sightings = defaultdict(dict)
            watch = plant is not None and rounds[n]["start_s"] <= plant <= rounds[n]["end_s"]
            for player in members:
                eligible[player].add(n)
                for path in _paths(tracks[player], graph):
                    if len(path) < 2:
                        continue
                    paths[n, player].append(_waypoints(path))
                    if watch:
                        for lane, run in groupby(path, _flank):
                            if lane:
                                # Each player needs four consecutive live samples on this flank.
                                for point in islice(run, 3, None):
                                    if point.t < plant:
                                        sightings[point.t, lane][player.name] = point.zone
                    for start, end, zones in _crossings(path, player.name, edges, turns):
                        record("player_routes", player, n, _label(zones), zones, start, end, [player.name])
                    for a, b in zip(path, path[1:]):
                        if a.zone == b.zone:
                            frames[b.t][player.name] = (a.t, b.zone)
            if sightings:
                candidate = _pivot(sightings, plant, team, n)
                if candidate:
                    pivots[team, n] = candidate
            for t, visible in sorted(frames.items()):
                if len(visible) >= 2:
                    eligible[owner].add(n)
                if ((team, n) in openings or not rounds[n].get("start_known", True)
                        or t - rounds[n]["start_s"] > 15):
                    continue
                names = sorted(k for k, (_, zone) in visible.items() if _lane(zone))
                if not 4 <= len(names) <= 5:
                    continue
                zones = [visible[k][1] for k in names]
                lanes = Counter(map(_lane, zones))
                label = " · ".join(f"{k} {lanes[k]}" for k in ("A", "Центр", "B", "C") if lanes[k])
                if len(names) < 5:
                    label += " · видно 4/5"
                start = max(visible[k][0] for k in names)
                openings[team, n] = dict(round=n, team=team, side=side, opening=label, players=names,
                                         zones=zones, start_s=start, end_s=t)
                record("formations", owner, n, label, (), start, t, names)
            for edge, crossings in edges.items():
                group = _together(crossings)
                if group:
                    start, end, names, _ = group
                    eligible[owner].add(n)
                    record("team_routes", owner, n, _label(edge), edge, start, end, names)
            for (a, b), candidates in turns.items():
                group = _together(candidates)
                if group:
                    start, end, names, zones = group
                    rotations.setdefault((team, n, a, b), dict(team=team, side=side, round=n, start_s=start,
                        end_s=end, from_lane=a, to_lane=b, players=names, zones=list(zones),
                        label=f"{a} → {b} · возможная смена направления", hypothesis=True))

    for n, player, t, ability, zones in _abilities(directory, map_name, rounds, roster, graph):
        eligible[player].add(n)
        record("abilities", player, n, f"{ability} · {_label(zones)}", zones, t, t, [player.name], ability)

    result["paths"] = [dict(round=n, team=p.team, player=p.name, agent=p.agent, segments=paths[n, p])
                       for n, p in sorted(paths)]
    result["per_round"] = sorted(openings.values(), key=lambda o: (o["round"], o["team"]))
    result["rotations"] = sorted(rotations.values(), key=lambda o: o["start_s"])
    result["pivots"] = sorted(pivots.values(), key=lambda o: o["start_s"])
    for (kind, team, side, player, agent, label, zones, ability), observations in patterns.items():
        if len(observations) < 2:
            continue
        wins = [rounds[n].get("winner") for n in observations]
        denominator = len(eligible[team, side, player, agent])
        if kind == "formations":
            denominator = sum(o["team"] == team and o["side"] == side for o in openings.values())
        result[kind].append(dict(team=team, side=side, player=player, agent=agent, label=label,
            zones=list(zones), ability=ability, count=len(observations), eligible_rounds=denominator,
            wins=wins.count(team), decided=sum(bool(w) for w in wins),
            examples=[observations[n] for n in sorted(observations)]))
    for kind in ("player_routes", "team_routes", "formations", "abilities"):
        result[kind].sort(key=lambda entry: (-entry["count"], entry["team"], entry["label"]))
    return result
