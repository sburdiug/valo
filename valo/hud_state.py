"""Confirm HUD identities, health and score using ordered observations."""

import json
from valo.hud_abilities import AbilityTracker
from valo.hud_killfeed import KillfeedTracker


def confirmed_tracking_round(hud):
    """Keep the round being shown when the scoreboard has already awarded its point."""
    snapshot = hud or {}
    score = snapshot.get("tracking") or {}
    if not score.get("score_current"):
        return None
    clock = snapshot.get("round_clock") or {}
    if clock.get("observed") and clock.get("phase") == "post_round" and clock.get("round_number") is not None:
        return clock["round_number"]
    return score.get("round_from_score")


class HUDSlotTracker:
    def __init__(self):
        self.slots = {}
        self.layouts = {"live_hud": self.slots, "pre_round_hud": {}}
        self.map_name = None
        self.provisional_map = None
        self.score = None
        self.score_candidate = None
        self.score_count = 0
        self.half = None
        self.epoch = 0
        self.timestamp = None
        self.roster = {}
        self.team_sides = {"left": "team_a", "right": "team_b"}
        self.side_phase = None
        self.map_epoch = 0
        self.pending = None
        self.suspended = False
        self.locate_teams = False
        self.waiting_round = False
        self.clock_start = self.spike_start = self.clock_end = None
        self.spike_seen = None
        self.clock_round = None
        self.event_players = {}
        self.health_round = self.health_pending = None
        self.health_reset = False
        self.abilities = AbilityTracker()
        self.money = {}
        self.money_round = None
        self.killfeed = KillfeedTracker()
        self.teams = {}
        self.team_candidate, self.team_count = None, 0
        self.expanded_layout = False

    @staticmethod
    def phase(score):
        completed = sum(score)
        return 0 if completed < 12 else 1 if completed < 24 else completed-22

    def prepare(self, result):
        """Apply confirmed map/score events before any player recognition."""
        timestamp = result["timestamp_s"]
        if self.timestamp is not None and timestamp <= self.timestamp:
            raise ValueError("HUD tracking requires strictly increasing source timestamps")
        self.timestamp = timestamp
        card_mode = 'live_hud' if result['mode'] == 'round_win' else result['mode']
        if card_mode in self.layouts:
            self.slots = self.layouts[card_mode]
        reasons = []
        result["events"] = []
        map_name = result.get("map_name")
        if map_name and map_name != "unknown" and map_name != self.map_name:
            if self.map_name is not None or self.provisional_map not in (None, map_name):
                reasons.append("map_changed")
                self.score = self.score_candidate = self.half = self.side_phase = None
                self.score_count = 0
            self.map_name = map_name
            self.provisional_map = None

        board = result.get("scoreboard") or {}
        a, b = board.get("left_score"), board.get("right_score")
        score_pair = (a, b) if a is not None and b is not None else None
        if score_pair is None:
            self.score_candidate, self.score_count = None, 0
        else:
            self.score_count = self.score_count+1 if score_pair == self.score_candidate else 1
            self.score_candidate = score_pair
            if self.score_count >= 2 and score_pair != self.score:
                previous = self.score
                # Ignore isolated backwards OCR readings; 0-0 is the explicit new-game signal.
                if previous is None or sum(score_pair) >= sum(previous) or score_pair == (0, 0):
                    self.score = score_pair
                    if score_pair == (0, 0) and previous is not None:
                        reasons.append("score_zero_reset")
                        self.side_phase = None
                    phase = self.phase(score_pair)
                    if self.side_phase is not None and phase > self.side_phase:
                        reasons.append("halftime" if phase == 1 else "overtime")
                        self.locate_teams = len(self.roster) == 10
                        self.waiting_round = True
                        if (phase-self.side_phase) % 2:
                            self.team_sides = {side: "team_b" if team == "team_a" else "team_a"
                                               for side, team in self.team_sides.items()}
                    self.side_phase = phase
                    self.half = min(3, phase+1)
        if "map_changed" in reasons or "score_zero_reset" in reasons:
            self.roster.clear()
            self.teams.clear()
            self.team_candidate, self.team_count = None, 0
            self.event_players.clear()
            self.abilities.states.clear()
            self.health_round = self.health_pending = None
            self.team_sides = {"left": "team_a", "right": "team_b"}
            self.map_epoch += 1
            self.locate_teams = self.waiting_round = False
        if reasons:
            for slots in self.layouts.values():
                slots.clear()
            self.epoch += 1
        self.suspended = (score_pair is not None and self.side_phase is not None
                          and self.phase(score_pair) > self.side_phase)
        label = board.get("round_number")
        # Wait for the new round once; later ROUND OCR errors cannot suspend frozen identities.
        if self.waiting_round:
            if label is not None and label > 0 and self.phase((label-1, 0)) >= self.side_phase:
                self.waiting_round = False
            elif label is None and result["mode"] == "pre_round_hud":
                self.waiting_round = False
            self.suspended |= self.waiting_round
        result["tracking"] = {"epoch": self.epoch, "reset_reasons": reasons, "map_name": self.map_name,
                              "map_epoch": self.map_epoch,
                              "confirmed_score": list(self.score) if self.score is not None else None,
                              "score_observations": min(2, self.score_count), "half": self.half,
                              "round_from_score": sum(self.score)+1 if self.score is not None else None,
                              "score_current": score_pair is not None and score_pair == self.score and self.score_count >= 2,
                              "side_phase": self.side_phase, "team_sides": dict(self.team_sides),
                              "identity_suspended": self.suspended}
        self.update_clock(result)
        if reasons or result['mode']=='pre_round_hud' or self.health_reset:
            self.expanded_layout=False
        if result['mode']=='1v1clutch_hud':
            self.expanded_layout=True
        money_round = (self.map_epoch, self.score)
        if money_round != self.money_round:
            if self.money_round is not None and (self.money_round[0] != self.map_epoch or self.money_round[1] is not None):
                self.money.clear()
            self.money_round = money_round
        self.pending = result
        return result

    def update_clock(self, result):
        """Keep round duration and spike time on the source-video timeline."""
        timestamp, mode = result["timestamp_s"], result["mode"]
        board = result.get("scoreboard") or {}
        completed = sum(self.score) if self.score is not None else None
        active = mode in ("live_hud", "1v1clutch_hud")
        reset = any(r in ("map_changed", "score_zero_reset") for r in result["tracking"]["reset_reasons"])
        changed = completed is not None and self.clock_round is not None and completed != self.clock_round
        new_live = active and changed and board.get("round_number") == completed+1 and not board.get("spike_detected")
        if mode == "pre_round_hud" or reset or new_live:
            self.clock_start = self.spike_start = self.clock_end = None
            self.spike_seen = None
            self.clock_round = completed
        elif self.clock_round is None and active:
            self.clock_round = completed
        if (mode == "round_win" or (changed and not new_live and mode != "pre_round_hud" and not reset)) and self.clock_end is None:
            self.clock_end = timestamp
        timer = board.get("round_timer")
        seconds = int(timer.split(":")[0])*60+int(timer.split(":")[1]) if timer else None
        self.health_reset = False
        if result["tracking"]["score_current"] and not self.suspended:
            if mode == "pre_round_hud" and completed != self.health_round:
                self.health_pending = completed
            if mode == "live_hud" and self.clock_end is None and not board.get("spike_detected"):
                self.health_reset = completed != self.health_round and (
                    self.health_pending == completed or new_live or (seconds is not None and seconds >= 99))
                if self.health_reset:
                    self.health_round, self.health_pending = completed, None
                    self.event_players = {p: {"state": "alive", "health": 100} for p in self.roster}
                    result["events"].append({"type": "round_started", "timestamp_s": timestamp,
                                             "map_name": self.map_name, "round_number": completed+1,
                                             "health": 100, "state": "alive"})
                elif self.health_round is None:
                    self.health_round = completed
        result["tracking"]["health_reset"] = self.health_reset
        if active and not self.suspended and self.clock_end is None:
            if board.get("spike_detected") and self.spike_seen is None:
                self.spike_seen = timestamp
                if self.clock_start is not None:
                    self.spike_start = timestamp
                    result["events"].append({"type": "spike_planted", "timestamp_s": timestamp,
                                             "message": "Spike has been planted",
                                             "map_name": self.map_name, "round_number": completed+1 if completed is not None else board.get("round_number"),
                                             "changes": {"spike_planted": {"old": False, "new": True}},
                                             "countdown_s": 44, "estimated": True})
            if self.clock_start is None and self.spike_seen is None:
                # The buy countdown can still show 0:00 when the live cards first appear.
                if seconds == 0 and (self.health_reset or new_live):
                    self.clock_start = timestamp
                elif seconds is not None and 0 < seconds <= 100:
                    # shortcut: this VCT mode starts at 1:40; other game modes need their own duration.
                    self.clock_start = timestamp-(100-seconds)
        now = self.clock_end if self.clock_end is not None else timestamp
        elapsed = max(0., now-self.clock_start) if self.clock_start is not None else None
        if seconds == 0 and elapsed is not None and elapsed < 1:
            seconds = None  # Use source time for this first timer tick, preserving the raw HUD reading.
        source, remaining = "unavailable", None
        if self.spike_start is not None:
            source, remaining = "spike_estimate", max(0., 44-(now-self.spike_start))
        elif self.spike_seen is not None:
            source, remaining = "unavailable", None
        elif active and seconds is not None and not self.suspended and self.clock_end is None:
            source, remaining = "hud_timer", seconds
        elif elapsed is not None:
            source, remaining = "video_clock", max(0., 100-elapsed)
        if self.clock_end is not None:
            remaining = 0.
        phase = "post_round" if self.clock_end is not None else "pre_round" if mode == "pre_round_hud" else "spike" if self.spike_seen is not None else "active" if self.clock_start is not None else "unknown"
        result["round_clock"] = {"phase": phase, "elapsed_s": round(elapsed, 3) if elapsed is not None else None,
                                 "spike_planted": self.spike_seen is not None,
                                 "round_number": self.clock_round+1 if self.clock_round is not None else None,
                                 "remaining_s": round(remaining, 3) if remaining is not None else None,
                                 "remaining_source": source, "remaining_estimated": source != "hud_timer",
                                 "round_started_at_s": self.clock_start, "spike_first_seen_at_s": self.spike_seen,
                                 "round_ended_at_s": self.clock_end, "observed": bool(board) and (active or mode in ("pre_round_hud", "round_win"))}

    def team_players(self, slot):
        team = self.team_sides["left" if slot < 5 else "right"]
        return [p for p in self.roster.values() if p["team_id"] == team]

    def locked_player(self, slot):
        if self.suspended:
            return None
        return self.roster.get(self.slots.get(slot, {}).get("player_id"))

    def update(self, result):
        if self.pending is not result:
            self.prepare(result)

        if not self.teams:
            board=result.get('scoreboard') or {}
            pair=(board.get('left_team'),board.get('right_team'))
            pair=pair if all(pair) and pair[0]!=pair[1] and result['mode'] in ('live_hud','pre_round_hud','round_win','1v1clutch_hud') else None
            self.team_count=self.team_count+1 if pair is not None and pair==self.team_candidate else int(pair is not None)
            self.team_candidate=pair
            if self.team_count>=4:
                self.teams={self.team_sides[side]:name for side,name in zip(('left','right'),pair)}
                result['events'].append(dict(type='teams_identified',timestamp_s=result['timestamp_s'],map_name=self.map_name,
                                             teams=[dict(team_id=tid,name=name) for tid,name in self.teams.items()]))
        result['teams']=[dict(team_id=tid,name=name) for tid,name in self.teams.items()]

        live = result["mode"] in ("live_hud", "round_win") and result.get("recognition_status") == "recognized"
        identities = result["mode"] in ("live_hud", "pre_round_hud", "round_win") and result.get("recognition_status") == "recognized"
        if identities and self.locate_teams and not self.suspended:
            sides = {}
            for side in ("left", "right"):
                matches = []
                for player in result["players"]:
                    if (player["slot"] < 5) != (side == "left"):
                        continue
                    known = [p for p in self.roster.values() if player.get("name") and p["name"].casefold() == player["name"].casefold()]
                    if len(known) == 1:
                        matches.append(known[0])
                for team in ("team_a", "team_b"):
                    if len({p["player_id"] for p in matches if p["team_id"] == team}) >= 3:
                        sides[side] = team
            if len(sides) == 2 and len(set(sides.values())) == 2:
                result["tracking"]["team_layout"] = "predicted" if sides == self.team_sides else "corrected_from_roster"
                self.team_sides = sides
                self.locate_teams = False
            else:
                identities = False
        present = set()
        if identities and not self.suspended:
            for player in result["players"]:
                slot = player["slot"]
                present.add(slot)
                state = self.slots.setdefault(slot, {"identity": None, "player_id": None, "candidate": None, "count": 0,
                                                      "health": None, "hp_candidate": None, "hp_count": 0,
                                                      "shield": None, "shield_candidate": None, "shield_count": 0})
                pair = (player.get("agent"), player.get("name"))
                pair = pair if all(pair) else None
                if state["identity"] is None:
                    state["count"] = state["count"]+1 if pair is not None and pair == state["candidate"] else int(pair is not None)
                    state["candidate"] = pair
                    if state["count"] >= 4:
                        team = self.team_sides["left" if slot < 5 else "right"]
                        known = next((p for p in self.team_players(slot) if (p["agent"], p["name"]) == pair), None)
                        if known is None and len(self.team_players(slot)) < 5 and not any(
                                p["agent"] == pair[0] or p["name"].casefold() == pair[1].casefold() for p in self.team_players(slot)):
                            player_id = f"map{self.map_epoch}_player{len(self.roster)}"
                            known = {"player_id": player_id, "team_id": team, "agent": pair[0], "name": pair[1]}
                            self.roster[player_id] = known
                        if known is not None and not any(s["player_id"] == known["player_id"] for s in self.slots.values()):
                            state["identity"], state["player_id"] = pair, known["player_id"]
                else:
                    state["candidate"], state["count"] = state["identity"], 4
                if live and self.health_reset:
                    player.update(health=100, health_raw="", health_text_present=None,
                                  state="alive", state_reason="round_start_reset")
                    player.setdefault("text_sources", {})["health"] = "round_start"
                    state["health"], state["hp_candidate"], state["hp_count"] = 100, None, 0
                elif not live or not player.get("health_text_present"):
                    state["health"], state["hp_candidate"], state["hp_count"] = None, None, 0
                else:
                    hp = player.get("health")
                    state["hp_count"] = state["hp_count"]+1 if hp is not None and hp == state["hp_candidate"] else int(hp is not None)
                    state["hp_candidate"] = hp
                    if state["hp_count"] >= 2:
                        state["health"] = hp
                previous = self.event_players.get(state['player_id'])
                if live and not self.health_reset and previous and previous['state'] == 'dead' and state['hp_count'] < 2:
                    player.update(state='dead', state_reason='death_held_until_confirmed_hp')
                    state['health'] = None
                if self.health_reset or not live or player["state"] == "dead":
                    state.update(shield=None, shield_candidate=None, shield_count=0)
                shield = player.get("shield") if live and player["state"] != "dead" else None
                state["shield_count"] = state["shield_count"]+1 if shield is not None and shield == state["shield_candidate"] else int(shield is not None)
                state["shield_candidate"] = shield
                if state["shield_count"] >= 2:
                    state["shield"] = shield
                pair = state["identity"]
                identity = self.roster.get(state["player_id"], {})
                player["player_id"], player["team_id"] = state["player_id"], identity.get("team_id")
                player["confirmed"] = {"agent": pair[0] if pair else None, "name": pair[1] if pair else None,
                                       "player_id": state["player_id"], "team_id": identity.get("team_id"),
                                       "health": state["health"], "state": player["state"],
                                       "health_current": live and (self.health_reset or (player.get("health") is not None and state["hp_count"] >= 2)),
                                       "shield": state["shield"], "shield_current": shield is not None and state["shield_count"] >= 2,
                                       "identity_status": "confirmed" if pair else "pending"}
                pair = state["candidate"]
                player["confirmation"] = {"agent": pair[0] if pair else None, "name": pair[1] if pair else None,
                                          "observations": min(4, state["count"]), "required": 4,
                                          "health_observations": min(2, state["hp_count"]), "health_required": 2,
                                          "shield_observations": min(2, state["shield_count"]), "shield_required": 2}
        for mode, slots in self.layouts.items():
            for slot, state in slots.items():
                if mode != ('live_hud' if result['mode'] == 'round_win' else result['mode']) or slot not in present:
                    state.update(candidate=None, count=0, health=None, hp_candidate=None, hp_count=0,
                                 shield=None, shield_candidate=None, shield_count=0)
        result["tracking"].update(live_observation=live, locked_slots=sum(s["identity"] is not None for s in self.slots.values()),
                                  roster_size=len(self.roster), team_sides=dict(self.team_sides),
                                  locating_teams=self.locate_teams,
                                  layout_locked_slots={mode: sum(s["identity"] is not None for s in slots.values())
                                                       for mode, slots in self.layouts.items()})
        result["roster"] = [dict(p) for p in self.roster.values()]
        result["retained_identities"] = [{"slot": slot, **self.roster[s["player_id"]]}
                                         for slot, s in sorted(self.slots.items()) if s["identity"]]
        if live and not self.suspended:
            self.player_events(result)
        self.abilities.update(result, self.clock_round)
        seen_money = set()
        for player in result['players'] if live and not self.suspended and self.clock_end is None else []:
            fixed = player.get('confirmed', {})
            slot = player['slot']
            if 'confirmation' not in player:
                continue
            seen_money.add(slot)
            state = self.money.setdefault(slot, dict(value=None, candidate=None, count=0, observed_at_s=None))
            value = player.get('credits')
            if state['value'] is None:
                if value != state['candidate']:
                    state['observed_at_s'] = result['timestamp_s']
                state['count'] = state['count']+1 if value is not None and value == state['candidate'] else int(value is not None)
                state['candidate'] = value
                if state['count'] >= 4 and self.score is not None:
                    state['value'] = value
            fixed.update(credits=state['value'], credits_locked=state['value'] is not None,
                         credits_observed_at_s=state['observed_at_s'] if state['value'] is not None else None)
            player['confirmation'].update(credits_observations=min(4, state['count']), credits_required=4)
        for slot, state in self.money.items():
            if slot not in seen_money and state['value'] is None:
                state.update(candidate=None, count=0)
        self.pending = None
        return result

    def player_events(self, result):
        for player in result["players"]:
            fixed = player.get("confirmed", {})
            player_id = fixed.get("player_id")
            if player_id is None:
                continue
            previous = self.event_players.get(player_id)
            state = fixed["state"]
            current_hp = fixed["health_current"] or state == "dead"
            health = fixed["health"] if current_hp else previous["health"] if previous else None
            current_shield = fixed["shield_current"] or state == "dead"
            shield = fixed["shield"] if current_shield else previous.get("shield") if previous else None
            if previous is not None:
                changes = {}
                died = state == "dead" and previous["state"] == "alive"
                if died:
                    changes["state"] = {"old": "alive", "new": "dead"}
                if current_hp and health != previous["health"]:
                    changes["health"] = {"old": previous["health"], "new": health}
                if current_shield and shield != previous.get("shield"):
                    changes["shield"] = {"old": previous.get("shield"), "new": shield}
                if changes:
                    result["events"].append({"type": "player_died" if died else "hp_changed" if "health" in changes else "shield_changed",
                                             "timestamp_s": result["timestamp_s"], "map_name": self.map_name,
                                             "round_number": self.clock_round+1 if self.clock_round is not None else None,
                                             "player_id": player_id, "team_id": fixed["team_id"],
                                             "slot": player["slot"], "name": fixed["name"], "agent": fixed["agent"],
                                             "changes": changes})
            self.event_players[player_id] = {"state": state, "health": health, "shield": shield}


def format_hud_event(event):
    prefix = f"[{event['timestamp_s']:09.3f}s]"
    if event['type'] in ('killfeed_elimination', 'killfeed_assists_updated'):
        killer,victim = event['killer'],event['victim']
        assists = ', '.join(a.get('name') or a['agent'] for a in event['assists']) or '--'
        action = 'ASSISTS UPDATED' if event['type'] == 'killfeed_assists_updated' else 'SELF ELIMINATION' if event['self_inflicted'] else 'ELIMINATION'
        return f"{prefix} {action} | {killer.get('name') or killer['agent']} -> {victim.get('name') or victim['agent']} | {event.get('weapon') or event['damage_source']} | assists: {assists}"
    if event["type"] == "spike_planted":
        return f"{prefix} SPIKE PLANTED | countdown {event['countdown_s']}s (estimate)"
    if event["type"] == "round_started":
        return f"{prefix} ROUND {event['round_number']} STARTED | all players alive | HP 100"
    if event['type']=='teams_identified':
        return f"{prefix} MATCH | "+' vs '.join(t['name'] for t in event['teams'])
    changes = []
    for field, values in event["changes"].items():
        label = {"health": "HP", "shield": "Shield"}.get(field, field)
        old, new = ("--" if v is None else v for v in (values["old"], values["new"]))
        changes.append(f"{label} {old} -> {new}")
    action = {"player_died": "DIED", "hp_changed": "HP CHANGED", "shield_changed": "SHIELD CHANGED",
              "ability_used_possible": "ABILITY USE?", "ability_charges_gained": "CHARGES GAINED",
              "ability_inventory_changed": "BUY PHASE INVENTORY",
              "ultimate_ready": "ULT READY", "ultimate_used_possible": "ULT USED?",
              "ultimate_points_changed": "ULT POINTS"}[event["type"]]
    if "ability_name" in event:
        action += f" {event['ability_slot']} {event['ability_name']}"
    return f"{prefix} #{event['slot']} {event['name']} ({event['agent']}) | {action} | "+"; ".join(changes)


def run_json(path, observations, config):
    """Export the same snapshots retained by the debug caller."""
    path.write_text(json.dumps({"config": config, "frames": observations}, ensure_ascii=False, indent=2), encoding="utf-8")
    from valo.hud_economy import round_economy
    path.with_name('round_economy.json').write_text(json.dumps(round_economy(observations, config), ensure_ascii=False, indent=2), encoding='utf-8')
