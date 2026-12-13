"""Aggregate a map's HUD economy snapshots without filling unseen credits with zero."""

from bisect import bisect_right
from collections import Counter, defaultdict, deque


def _amount(field, observed_basis):
    value, basis = field.get("value"), field.get("basis")
    if type(value) is not int or not 0 <= value <= 9000:
        return None, None
    if basis == observed_basis or basis == "last_pre_round" and observed_basis == "observed_live":
        return "observed", value
    if basis == "derived_pre_round":
        return "derived", value
    if basis == "estimated":
        return "estimated", value
    return None, None


def _credits(player):
    budget = _amount(player.get("credits_before_buy", {}), "observed_pre_round")
    spent = _amount(player.get("spent_credits", {}), "observed_pre_round")
    opening = player.get("credits_at_round_start", {})
    balance = _amount(opening, "observed_live")
    live = balance[0] == "observed" and opening.get("basis") == "observed_live"
    # A last pre-round reading may still change. Confirm the final purchase at the first live HUD.
    confirmed = (live and budget[0] == "observed" and spent[0] in ("observed", "derived")
                 and player.get("round_start_loadout", {}).get("pre_round_balance_matches_live") is True
                 and budget[1] == spent[1] + balance[1])
    return {"budget": (*budget, budget[0] == "observed"), "spent": (*spent, confirmed), "balance": (*balance, live)}


def _totals(rows, expected):
    result = {}
    for field in ("budget", "spent", "balance"):
        amounts = [row[field] for row in rows if row[field][0] is not None]
        verified = sum(confirmed for _, _, confirmed in amounts)
        metric = dict(expected=expected, unknown_n=expected-len(amounts), verified_n=verified,
                      complete=sum(value for _, value, _ in amounts) if verified == expected else None)
        for basis in ("observed", "derived", "estimated"):
            values = [value for kind, value, _ in amounts if kind == basis]
            metric[basis] = sum(values) if values else None
            metric[basis + "_n"] = len(values)
        result[field] = metric
    return result


def _in_window(player, info):
    # A second series can use the same map, round number and HUD slot IDs.
    opening = player.get("credits_at_round_start", {})
    time = opening.get("observed_at_s")
    if time is None:
        return True
    start = info.get("first_s", info["start_s"] if opening.get("basis") == "observed_live" else None)
    return (start is None or start <= time) and time <= info["end_s"]


def _pre_values(frame, map_name, number):
    tracking = frame.get("tracking") or {}
    sides = tracking.get("team_sides") or {}
    clock = frame.get("round_clock") or {}
    if (frame.get("recognition_status") != "recognized" or frame.get("status") == "rejected_hud"
            or tracking.get("identity_suspended") or tracking.get("locating_teams")
            or (tracking.get("map_name") or frame.get("map_name")) != map_name
            or {clock.get("round_number"), tracking.get("round_from_score")} - {None} != {number}
            or {sides.get("left"), sides.get("right")} != {"team_a", "team_b"}):
        return {}
    # Broadcast order can change between the buy and live phases. Only compare the five amounts.
    result = {}
    for side, slots in (("left", range(5)), ("right", range(5, 10))):
        team = sides.get(side)
        cards = [p for p in frame.get("players") or [] if type(p.get("slot")) is int and p["slot"] in slots]
        if (len(cards) == 5 and len({p["slot"] for p in cards}) == 5
                and all(p.get("team_id") in (None, team) and type(p.get("spent_credits")) is int
                        and 0 <= p["spent_credits"] <= 9000 for p in cards)):
            result[team] = sorted(p["spent_credits"] for p in cards)
    return result


def _pre_spending(frames, map_name, rounds):
    by_start = {r["start_s"]: n for n, r in rounds.items() if r.get("start_known")}
    if not by_start:
        return {}
    starts = sorted(by_start)
    latest = defaultdict(lambda: deque(maxlen=2))
    for frame in frames:
        if frame.get("mode") != "pre_round_hud":
            continue
        t = frame["timestamp_s"]
        i = bisect_right(starts, t)
        if i < len(starts) and starts[i] - t <= 1.5 + .35:
            n = by_start[starts[i]]
            latest[n].append((t, (frame.get("tracking") or {}).get("map_epoch"), _pre_values(frame, map_name, n)))
    totals = {}
    for n, pair in latest.items():
        if len(pair) < 2:
            continue
        (a, epoch, first), (b, last_epoch, last) = pair
        if epoch != last_epoch or not 0 < b - a <= .35 or rounds[n]["start_s"] - b > 1.5:
            continue
        for tid, amounts in last.items():
            if first.get(tid) == amounts:
                totals[n, tid] = (sum(amounts), b)
    return totals


def _compare(comparison, amounts, winner):
    if len(amounts) != 2 or winner not in amounts or None in amounts.values():
        comparison["excluded"] += 1
        return False
    comparison["rounds"] += 1
    loser = next(team for team in amounts if team != winner)
    delta = amounts[winner] - amounts[loser]
    comparison["higher_spend_wins" if delta > 0 else "lower_spend_wins" if delta < 0 else "equal_spend"] += 1
    return True


def summarize(economy: dict, map_name: str, rounds: dict[int, dict], frames=()) -> dict:
    """One map of one series. Amounts are sums, coverage counts are player-rounds."""
    snapshots = defaultdict(list)
    for row in economy.get("rounds", []):
        number = row["round_number"]
        if row.get("map_name") == map_name and number in rounds:
            players = [p for p in row["players"] if _in_window(p, rounds[number])]
            if players:
                snapshots[number].append(players)

    comparison = dict(rounds=0, higher_spend_wins=0, lower_spend_wins=0, equal_spend=0, excluded=0)
    pre = _pre_spending(frames, map_name, rounds)
    result = dict(rounds=[], teams=[], players=[], comparison=comparison, pre_comparison=comparison.copy(),
                  patch=economy.get("weapon_balance_patch"))
    by_team, by_player, team_rounds = defaultdict(list), defaultdict(list), defaultdict(list)
    for number, info in sorted(rounds.items()):
        # Ambiguous epochs, duplicate HUD slots and excess players cannot establish a full buy.
        players = snapshots[number][0] if len(snapshots[number]) == 1 else []
        ids = Counter(p.get("player_id") for p in players)
        teams = info["teams"]
        names = Counter(teams.values())
        winner = info.get("winner") if info.get("winner") in names else None
        attack = info.get("attack") if info.get("attack") in names else None
        pair = {}
        for tid, team in teams.items():
            if not team or names[team] != 1:
                continue
            lineup = [p for p in players if p.get("team_id") == tid]
            readings = []
            if len(lineup) <= 5:
                for p in lineup:
                    pid = p.get("player_id")
                    if not pid or ids[pid] != 1:
                        continue
                    credits = _credits(p)
                    readings.append(credits)
                    by_player[team, pid, p.get("name"), p.get("agent")].append(credits)
            by_team[team].extend(readings)
            side = None if not attack else "attack" if team == attack else "defense"
            pre_spent, pre_s = pre.get((number, tid), (None, None))
            entry = dict(round=number, team=team, side=side, winner=winner, pre_spent=pre_spent, pre_s=pre_s,
                         **_totals(readings, 5))
            result["rounds"].append(entry)
            team_rounds[team].append(entry)
            pair[team] = entry
        _compare(result["pre_comparison"], {t: r["pre_spent"] for t, r in pair.items()}, winner)
        comparable = _compare(comparison, {t: r["spent"]["complete"] for t, r in pair.items()}, winner)
        for r in pair.values():
            r["comparable"] = comparable

    for team, entries in team_rounds.items():
        total = _totals(by_team[team], len(entries) * 5)
        complete = [r["spent"]["complete"] for r in entries if r["spent"]["complete"] is not None]
        total["spent"].update(complete_rounds=len(complete), avg_complete=sum(complete)/len(complete) if complete else None)
        result["teams"].append(dict(team=team, rounds=len(entries), wins=sum(r["winner"] == team for r in entries),
                                    known_results=sum(r["winner"] is not None for r in entries), **total))
    for (team, pid, name, agent), rows in by_player.items():
        expected = len(team_rounds[team])
        result["players"].append(dict(team=team, player_id=pid, name=name, agent=agent, rounds=expected,
                                      **_totals(rows, expected)))
    return result
