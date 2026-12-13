"""Observed HUD and killfeed totals for one map. No inference of unseen eliminations."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import NamedTuple

from valo.behavior_patterns import _csv
from valo.local_files import safe_child
from valo.log_limits import checked_lines


class Actor(NamedTuple):
    team: str
    player: str | None = None
    agent: str | None = None


FEED = ("kills", "deaths", "assists", "first_kills", "first_seen")
USES = ("ability_candidates", "ultimate_candidates")
FEED_EVENTS = {"killfeed_elimination", "killfeed_assists_updated"}
TYPES = {"round_started", "spike_planted", *FEED_EVENTS,
         "player_died", "ability_used_possible", "ultimate_used_possible"}


def _key(row):
    return row.get("match_id"), str(row.get("map_epoch"))


def _resolve(person, event, roster, info):
    if not person or not person.get("player_id"):
        return None
    player = roster.get((_key(event), person["player_id"]))
    if not player or not player["name"] or not player["agent"]:
        return None
    team = info["teams"].get(player["team_id"])
    if (not team or player["team_id"] != person.get("team_id") or player["agent"] != person.get("agent")
            or (person.get("name") and person["name"].casefold() != player["name"].casefold())):
        return None
    return Actor(team, player["name"], player["agent"])


def _events(path, map_name, rounds, rejected):
    if not path.is_file():
        return
    with path.open("rb") as stream:
        for line in checked_lines(stream):
            event = json.loads(line)
            if event["map"] != map_name or event["type"] not in TYPES:
                continue
            n = event.get("round") or event.get("round_number")
            if (n not in rounds or event.get("round_number") not in (n, None)
                    or event.get("map_name") not in (map_name, None) or event.get("crosses_replay")
                    or event["phase"] not in ("live", "postround")):
                rejected["context"] += 1
                continue
            t = event["timestamp_s"]
            when = event.get("first_observed_at_s", t)
            end = rounds[n]["end_s"]
            # At 4 Hz the feed can need six frames to confirm a row already on screen.
            if (when is None or not rounds[n]["start_s"] <= when <= end or not when <= t
                    or (t > end and (event["type"] not in FEED_EVENTS or t > when + 1.5))):
                rejected["outside_live_window"] += 1
                continue
            yield n, when, event


def _opening(info, samples, events):
    """Return end of continuous 4 Hz coverage from a verified live transition."""
    if not info.get("start_known", True):
        return None
    start = info["start_s"]
    anchor = any(e["type"] == "round_started" and abs(t - start) <= .31 for t, e in events)
    previous = end = epoch = None
    for t, phase, key in samples:
        if phase == "preround" and end is None:
            previous = t
            continue
        if phase != "live" or t < start - .01:
            continue
        if end is None:
            if t - start > .31 or not (anchor or previous is not None and 0 < t - previous <= .31):
                break
        elif key != epoch or not 0 < t - end <= .31:
            break
        end, epoch = t, key
    return end


def _close_timings(examples, side):
    """Largest five-second window on this side, one example per distinct round."""
    best = []
    rows = sorted((e for e in examples if e["elapsed_s"] is not None and e["side"] == side),
                  key=lambda e: e["elapsed_s"])
    for i, first in enumerate(rows):
        seen = {}
        for row in rows[i:]:
            if row["elapsed_s"] - first["elapsed_s"] > 5:
                break
            seen.setdefault(row["round"], row)
        if len(seen) > max(1, len(best)):
            best = list(seen.values())
    return best


def _match_feed(events, roster, info, rejected):
    """Reconcile later assist updates and redisplayed feed rows, preserving later deaths."""
    rows, by_id, latest = [], {}, {}
    hud = defaultdict(list)
    uncertain = []
    for t, e in events:
        kind = e["type"]
        if kind == "player_died":
            victim = _resolve(e, e, roster, info)
            if not victim:
                rejected["death_identity"] += 1
                uncertain.append(t)
            elif not hud[victim] or t - hud[victim][-1] > 5:
                hud[victim].append(t)
            continue
        if kind not in FEED_EVENTS:
            continue
        killer = _resolve(e.get("killer"), e, roster, info)
        victim = _resolve(e.get("victim"), e, roster, info)
        ident = _key(e), e.get("event_id")
        if not victim or not ident[1]:
            rejected["feed_identity"] += 1
            uncertain.append(t)
            continue
        if e.get("self_inflicted") or e.get("damage_source") == "spike":
            killer = None
        elif not killer or killer.team == victim.team:
            rejected["feed_identity"] += 1
            uncertain.append(t)
            continue
        entry = by_id.get(ident)
        if entry is None and kind == "killfeed_assists_updated":
            rejected["orphan_update"] += 1
            continue
        if entry is None:
            prior = latest.get(victim)
            if prior and t - prior["t"] <= 5:
                entry = prior
                rejected["redisplay"] += 1
            else:
                entry = dict(t=t, killer=killer, victim=victim, assists=set(), phase=e["phase"])
                rows.append(entry)
                latest[victim] = entry
            by_id[ident] = entry
        if (killer, victim) != (entry["killer"], entry["victim"]):
            rejected["conflicting_update"] += 1
            continue
        for person in e.get("assists", []):
            helper = _resolve(person, e, roster, info)
            if killer and helper and helper.team == killer.team and helper != killer:
                entry["assists"].add(helper)
            else:
                rejected["assist_identity"] += 1
    return rows, hud, uncertain


def summarize(directory: Path, map_name: str, rounds: dict[int, dict]) -> dict:
    roster = {(_key(row), row["hud_player_id"]): row for row in _csv(safe_child(directory, "rosters.csv"))
              if row["map"] == map_name}
    samples, timeline = defaultdict(list), defaultdict(list)
    for row in _csv(safe_child(directory, "samples.csv")):
        if row["map"] != map_name or row.get("skip_reason") or not row["round"]:
            continue
        n, t = int(row["round"]), float(row["timestamp_s"])
        if n in rounds and rounds[n].get("first_s", rounds[n]["start_s"]) <= t <= rounds[n]["end_s"]:
            samples[n].append((t, row["phase"], _key(row)))
    rejected = Counter()
    for n, t, e in _events(safe_child(directory, "events.jsonl"), map_name, rounds, rejected):
        timeline[n].append((t, e))

    counts, seen, activations = defaultdict(Counter), defaultdict(set), defaultdict(list)
    coverage = Counter(rounds=len(rounds), starts_covered=0, rounds_seen=0, rounds_with_kill=0,
                       kills=0, deaths=0, assists=0, hud_deaths=0, matched_deaths=0, first_seen=0, first_kills=0,
                       plants=0, ability_candidates=0, ultimate_candidates=0)
    per_round = []
    for n, info in sorted(rounds.items()):
        events = sorted(timeline.get(n, ()), key=lambda pair: (pair[0], pair[1]["timestamp_s"]))
        keys = {key for _, phase, key in samples[n] if phase == "live"} | {_key(e) for _, e in events}
        for (key, _), card in roster.items():
            team = info["teams"].get(card["team_id"])
            if key in keys and team and card["name"] and card["agent"]:
                seen[Actor(team, card["name"], card["agent"])].add(n)
                seen[Actor(team)].add(n)
        coverage["rounds_seen"] += bool(keys)
        end = _opening(info, samples[n], events)
        coverage["starts_covered"] += end is not None
        local = Counter()

        def add(actor, field):
            counts[actor][field] += 1
            if actor.player:
                counts[Actor(actor.team)][field] += 1
            coverage[field] += 1
            local[field] += 1

        feed, hud, uncertain = _match_feed(events, roster, info, rejected)
        for victim, times in hud.items():
            for _ in times:
                add(victim, "hud_deaths")
        first = None
        for row in feed:
            victim, killer, t = row["victim"], row["killer"], row["t"]
            add(victim, "deaths")
            coverage["matched_deaths"] += any(abs(d - t) <= 2.5 for d in hud[victim])
            if not killer:
                uncertain.append(t)
                continue
            add(killer, "kills")
            for helper in row["assists"]:
                add(helper, "assists")
            if not first and row["phase"] == "live":
                tied = sum(item["t"] == t for item in feed) > 1
                earlier = any(d < t and (v != victim or t - d > 2.5) for v, times in hud.items() for d in times)
                covered = end is not None and end >= t - .01 and not tied and not earlier and not any(u <= t for u in uncertain)
                first = dict(killer=killer.player, team=killer.team, victim=victim.player, victim_team=victim.team,
                             timestamp_s=t, covered=covered, tied=tied)
                add(killer, "first_seen")
                if covered:
                    add(killer, "first_kills")
        coverage["rounds_with_kill"] += bool(local["kills"])
        attack, winner = info.get("attack"), info.get("winner")
        plant = None
        previous = {}
        for t, e in events:
            kind = e["type"]
            if e["phase"] != "live":
                continue
            if kind == "spike_planted" and plant is None:
                plant = t
                coverage["plants"] += 1
                if attack in info["teams"].values():
                    team_counts = counts[Actor(attack)]
                    team_counts["plants"] += 1
                    team_counts["postplant_decided"] += winner in info["teams"].values()
                    team_counts["postplant_wins"] += winner == attack
            if kind not in ("ability_used_possible", "ultimate_used_possible"):
                continue
            player = _resolve(e, e, roster, info)
            ult = kind == "ultimate_used_possible"
            slot = e.get("ability_slot")
            change = e.get("changes", {}).get("points" if ult else "charges", {})
            old, new = change.get("old"), change.get("new")
            before = e.get("previous_observed_at_s")
            if (not player or slot not in (("X",) if ult else ("C", "Q", "E"))
                    or not isinstance(old, int) or not isinstance(new, int) or not 0 <= new < old
                    or before is None or not 0 < t - before <= 2 or before < info["start_s"] - .31):
                rejected["ability_evidence"] += 1
                continue
            key = player, slot, old, new
            if t - previous.get(key, -1) <= .51:
                rejected["ability_duplicate"] += 1
                continue
            previous[key] = t
            add(player, "ultimate_candidates" if ult else "ability_candidates")
            side = "unknown" if attack not in info["teams"].values() else "attack" if player.team == attack else "defense"
            elapsed = round(t - info["start_s"], 3) if info.get("start_known", True) else None
            activations[player, slot, e.get("ability_name") or slot, ult].append(
                dict(round=n, timestamp_s=t, elapsed_s=elapsed, side=side))
        per_round.append(dict(round=n, attack=attack, winner=winner, start_covered=end is not None, first=first,
                              plant_s=plant, kills=local["kills"] or None, abilities=local["ability_candidates"] or None,
                              ultimates=local["ultimate_candidates"] or None, hud_deaths=local["hud_deaths"] or None))

    abilities = []
    for (actor, slot, name, ult), examples in activations.items():
        by_side = {side: _close_timings(examples, side) for side in ("attack", "defense")}
        abilities.append(dict(**actor._asdict(), ability=name, slot=slot, ultimate=ult, count=len(examples),
                              rounds=len({e["round"] for e in examples}), examples=examples,
                              similar=max(by_side.values(), key=len), similar_by_side=by_side))
    abilities.sort(key=lambda r: (-len(r["similar"]), -r["count"], r["player"], r["slot"]))
    players, teams = [], []
    for actor in sorted(seen.keys() | counts.keys(), key=lambda a: (a.team, a.player or "")):
        stats = dict(**actor._asdict(), rounds_seen=len(seen[actor]))
        for field in (*FEED, "hud_deaths", *USES, "plants", "postplant_wins", "postplant_decided"):
            available = coverage["deaths"] if field in FEED else coverage["plants"] if field.startswith("postplant") else coverage[field]
            stats[field] = counts[actor][field] if available else None
            if actor.player and (field == "plants" or field.startswith("postplant")):
                stats[field] = None
        (players if actor.player else teams).append(stats)
    coverage["events_available"] = bool(timeline)
    coverage["feed_available"] = bool(coverage["deaths"])
    if not coverage["feed_available"]:
        for field in (*FEED, "matched_deaths"):
            coverage[field] = None
    if not timeline:
        for field in (*USES, "hud_deaths", "plants"):
            coverage[field] = None
    return dict(map=map_name, players=players, teams=teams, per_round=per_round, abilities=abilities,
                coverage=dict(coverage, rejected=sum(rejected.values()), reasons=dict(rejected)))
