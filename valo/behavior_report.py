"""Join the four evidence streams for a map, preserving unknown outcomes and partial rounds."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from valo import behavior_economy, behavior_events, behavior_patterns
from valo.local_files import safe_child
from valo.log_limits import checked_lines
from valo.minimap_export import HudFrames


MAX_SAMPLE_GAP = .31  # 4 Hz plus one source-frame interval and timestamp jitter.


def _consensus(counts):
    top = counts.most_common(1)
    if top and top[0][1] >= 2 and top[0][1] * 2 > sum(counts.values()):
        return top[0][0]


def scoreboard(frames, openings=None):
    """Count only fresh readings. A score carried over a replay cannot award a point."""
    scores, sides = defaultdict(Counter), defaultdict(Counter)
    labels = defaultdict(Counter)
    for frame in frames:
        tracking = frame.get("tracking") or {}
        if frame.get("status") == "rejected_hud" or not tracking.get("score_current"):
            continue
        score = tracking.get("confirmed_score")
        if not score or len(score) != 2 or not all(type(v) is int and v >= 0 for v in score):
            continue
        name = tracking.get("map_name") or frame.get("map_name")
        epoch = tracking.get("map_epoch", 0)
        mapping = tracking.get("team_sides") or {"left": "team_a", "right": "team_b"}
        if (set(mapping.values()) != {"team_a", "team_b"} or tracking.get("identity_suspended")
                or tracking.get("locating_teams")):
            continue
        pair = tuple(score if mapping["left"] == "team_a" else reversed(score))
        key = name, epoch, sum(pair)
        scores[key][pair] += 1
        for team in frame.get("teams") or []:
            if team.get("name"):
                labels[name, epoch, team["team_id"]][team["name"]] += 1
        # A point can already be visible while the broadcast still shows the previous round.
        board = frame.get("scoreboard") or {}
        clock = frame.get("round_clock") or {}
        if (frame.get("mode") != "live_hud" or clock.get("phase") not in (None, "active", "spike")
                or any(r.get("round_number") not in (None, key[2]+1) for r in (clock, board))):
            continue
        if openings is not None and board.get("round_timer") in ("1:39", "1:40"):
            openings.setdefault(key, []).append(frame["timestamp_s"])
        colors = frame.get("side_colors") or {}
        if set(colors.values()) == {"red", "teal"}:
            sides[key][mapping["left" if colors["left"] == "red" else "right"]] += 1
    return scores, sides, labels


def _point(before, after, teams):
    if before and after:
        delta = tuple(b-a for a, b in zip(before, after))
        if delta in ((1, 0), (0, 1)):
            return teams[delta.index(1)]
    return None


def check_reference(item):
    """Verify order, point changes, map and time bounds before associating manual readings."""
    teams = item["teams"]
    if len(teams) != 2 or len(set(teams)) != 2 or not all(teams):
        raise ValueError("Expected two different teams in broadcast order")
    score, last = [0, 0], item["window_s"][0] - .01
    for i, row in enumerate(item["rounds"], 1):
        after = row["score_after"]
        if (row["round"] != i or score != row["score_before"] or len(after) != 2
                or row["attack"] not in teams or row["winner"] not in teams
                or _point(score, after, teams) != row["winner"]
                or not last < row["anchor_s"] <= item["window_s"][1]
                or row["evidence_s"] < row["anchor_s"]):
            raise ValueError(f"Inconsistent reference at {item['map']} R{i}")
        last, score = row["anchor_s"], after
    if score != item["final_score"] or score[0] == score[1] or teams[score.index(max(score))] != item["winner"]:
        raise ValueError("Reference final score and rounds disagree")


def _live_windows(directory, name, epochs):
    windows, prerounds = defaultdict(list), defaultdict(list)
    with safe_child(directory, "samples.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if (row["map"] == name and row["round"] and not row["skip_reason"]
                    and row["phase"] in ("live", "preround") and int(row["map_epoch"]) in epochs):
                samples = windows if row["phase"] == "live" else prerounds
                samples[int(row["round"])].append(float(row["timestamp_s"]))
    return windows, prerounds


def _expected_start(anchor):
    if anchor.get("anchor_timer"):
        minutes, seconds = map(int, anchor["anchor_timer"].split(":"))
        return anchor["anchor_s"] - (100-60*minutes-seconds)


def _round_window(times, control, n):
    """Keep the live part of a reviewed round even when the point appears after a break."""
    anchor = control[n]
    expected = _expected_start(anchor)
    earliest = expected - 3 if expected is not None else anchor["anchor_s"] - 100
    # 100 s of regulation, up to 45 s after a plant and a short outcome overlay.
    latest = (expected if expected is not None else anchor["anchor_s"]) + 150
    if n+1 in control:
        following = control[n+1]
        next_start = _expected_start(following)
        latest = min(latest, next_start if next_start is not None else following["anchor_s"])
    return [t for t in times if earliest <= t < latest], expected


def round_index(directory, group, readings, reference=None, openings=None):
    """Use accepted source timestamps, not the inferred timer or the next point's timestamp."""
    name = group[0]["map"] if group else reference["map"]
    scores, sides, labels = readings
    epochs = {r["map_epoch"] for r in group}
    tids = ("team_a", "team_b")

    def vote(stream, index):
        return _consensus(sum((stream[name, e, index] for e in epochs), Counter()))

    if reference:
        check_reference(reference)
        if reference["map"] != name:
            raise ValueError("Different maps in reference and export")
        # A whole epoch can have a readable HUD without one accepted minimap sample.
        epochs.update(e for m, e, _ in scores if m == name)
        names = reference["teams"]
    else:
        names = [vote(labels, tid) for tid in tids]
        if not all(names) or len(set(names)) != 2:
            names = ["Команда 1", "Команда 2"]
    live, prerounds = _live_windows(directory, name, epochs)
    teams = dict(zip(tids, names))
    observed = defaultdict(list)
    for row in group:
        observed[row["round"]].append(row)
    control = {r["round"]: r for r in reference["rounds"]} if reference else {}
    rounds, missing = {}, []
    if not control and max(observed) - min(observed) > 198:
        raise ValueError("Round gap exceeds the two-digit scores on the HUD")
    for n in control or range(min(observed), max(observed)+1):
        anchor = control.get(n, {})
        times = live.get(n, [])
        times, expected = _round_window(times, control, n) if anchor else (times, None)
        start = end = first = event = None
        known = False
        if not times:
            missing.append(n)
        else:
            start, end = times[0], times[-1]
            previous = control.get(n-1, {}).get("anchor_s", -1)
            pre = [t for t in prerounds[n] if previous < t < start]
            first = pre[0] if pre else start
            event = next((r["live_start_event_s"] for r in observed[n] if r.get("live_start_event_s") is not None
                          and start-MAX_SAMPLE_GAP <= r["live_start_event_s"] <= end), None)
            if expected is not None:
                known = abs(expected-start) <= 3
            else:
                transition = (event is not None and abs(start-event) <= MAX_SAMPLE_GAP
                              and bool(pre) and start-pre[-1] <= MAX_SAMPLE_GAP)
                known = transition or any(abs(t-start) <= MAX_SAMPLE_GAP for e in epochs
                                          for t in (openings or {}).get((name, e, n-1), ()))
        before, after = vote(scores, n-1), vote(scores, n)
        hud_winner = _point(before, after, names)
        hud_attack = teams.get(vote(sides, n-1))
        rounds[n] = dict(round=n, teams=teams, first_s=first, start_s=start, end_s=end, start_known=known,
                         samples=len(times), live_gaps=sum(b-a > MAX_SAMPLE_GAP for a, b in zip(times, times[1:])),
                         live_start_event_s=event, anchor_s=anchor.get("anchor_s"),
                         anchor_seen=any(abs(t-anchor["anchor_s"]) <= .5 for t in times) if anchor else None,
                         attack=anchor.get("attack", hud_attack), hud_attack=hud_attack,
                         winner=anchor.get("winner", hud_winner), hud_winner=hud_winner,
                         score_before=anchor.get("score_before", before), score_after=anchor.get("score_after", after),
                         hud_before=before, hud_after=after, evidence_s=anchor.get("evidence_s"),
                         evidence_type=anchor.get("evidence_type", "hud" if hud_winner else None))
    return rounds, missing, teams


def _smokes(directory, name, rounds):
    intervals = []
    with safe_child(directory, "smoke_intervals.jsonl").open("rb") as stream:
        for line in checked_lines(stream):
            row = json.loads(line)
            r = rounds.get(row["round"])
            if r and row["map"] == name and r["start_s"] <= row["first_observed_s"] <= r["end_s"]:
                intervals.append({k: row.get(k) for k in ("round", "first_observed_s", "last_observed_s", "center",
                                                          "radius_px", "zone", "smoke_kind", "end_reason")})
    return intervals


def _team_record(team, rows):
    known = [r for r in rows if r["winner"]]
    attack = [r for r in known if r["attack"] == team]
    defense = [r for r in known if r["attack"] and r["attack"] != team]
    streak, best = [], []
    for r in rows:
        if streak and r["round"] != streak[-1]+1:
            streak = []
        streak = streak+[r["round"]] if r["winner"] == team else []
        if len(streak) > len(best):
            best = streak
    return dict(team=team, won=sum(r["winner"] == team for r in known), decided=len(known),
                attack_wins=sum(r["winner"] == team for r in attack), attack_rounds=len(attack),
                defense_wins=sum(r["winner"] == team for r in defense), defense_rounds=len(defense),
                streak=best, pistols=[r["round"] for r in known if r["round"] in (1, 13) and r["winner"] == team])


def analyze(directory: Path, summary, log, economy, reference=None):
    openings = {}
    readings = scoreboard(HudFrames(log), openings)
    groups = [[]] if reference else []
    for r in summary["rounds"]:
        if reference:
            if reference["map"] == r["map"]:
                groups[0].append(r)
            continue
        if (not groups or groups[-1][-1]["map"] != r["map"]
                or (r["map_epoch"] != groups[-1][-1]["map_epoch"] and "continues_epoch" not in r)):
            groups.append([])
        groups[-1].append(r)
    result = []
    for group in groups:
        name = reference["map"] if reference else group[0]["map"]
        indexed, missing, teams = round_index(directory, group, readings, reference, openings)
        rounds = {n: r for n, r in indexed.items() if r["samples"]}
        if not rounds and not reference:
            continue
        stats = behavior_events.summarize(directory, name, rounds)
        buys = behavior_economy.summarize(economy, name, rounds, frames=HudFrames(log))
        plants = {r["round"]: r["plant_s"] for r in stats["per_round"] if r["plant_s"] is not None}
        patterns = behavior_patterns.analyze(directory, name, rounds, plants)
        smokes = _smokes(directory, name, rounds)
        items = list(indexed.values())
        final = reference["final_score"] if reference else next(
            (r["score_after"] or r["score_before"] for r in reversed(items)
             if r["score_after"] or r["score_before"]), None)
        matched = winners = None
        conflicts = []
        if reference:
            matched = winners = 0
            for r in items:
                pairs = [(r["hud_before"], r["score_before"]), (r["hud_after"], r["score_after"])]
                if any(hud is not None and tuple(expected) != hud for hud, expected in pairs):
                    conflicts.append(r["round"])
                elif all(hud is not None for hud, _ in pairs):
                    matched += 1
                winners += r["winner"] == r["hud_winner"]
        coverage = dict(missing=missing, rounds_seen=len(rounds), rounds_expected=len(items) if reference else None,
                        live_samples=sum(r["samples"] for r in items),
                        starts=sum(r["start_known"] for r in items),
                        anchors=sum(bool(r["anchor_seen"]) for r in items) if reference else None,
                        hud_results=sum(bool(r["hud_winner"]) for r in items),
                        hud_matched=matched, winner_matched=winners, score_conflicts=conflicts,
                        side_conflicts=[r["round"] for r in items if r["hud_attack"] and r["attack"] != r["hud_attack"]])
        result.append(dict(map=name, teams=list(teams.values()), rounds=items, final_score=final,
                           winner=reference["winner"] if reference else None,
                           series=reference["series"] if reference else " · ".join(teams.values()),
                           source="reviewed" if reference else "hud", coverage=coverage,
                           sides=[_team_record(team, items) for team in teams.values()],
                           events=stats, economy=buys, patterns=patterns, smokes=smokes))
    return result
