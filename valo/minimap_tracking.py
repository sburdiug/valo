"""Causal minimap tracking. Both modes consume the same foreground candidates."""
from dataclasses import dataclass, field
from collections import Counter
from colorsys import hsv_to_rgb
from functools import lru_cache
import json
from math import hypot, isfinite
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from valo.hud_state import confirmed_tracking_round
from valo.local_files import identifier, safe_child
from valo.minimap_difference import clear_team_portrait, detector_factory
from valo.minimap_continuity import LOCAL_PORTRAITS, PortraitContinuity, YoruPair
from valo.minimap_confirmation import PlayerConfirmation
from valo.minimap_carrier import CarrierEvidence, locate_badge
from valo.minimap_overlap import OverlapLocations, current_living_ids
from valo.minimap_residual import residual_portraits

METHODS = ("motion", "nearest", "global")

# Search windows in video seconds. A charge can mark placement, not arrival.
RELOCATION_WINDOWS = {("omen", "C"): 2, ("omen", "X"): 6, ("chamber", "E"): 5,
                      ("veto", "C"): 5, ("yoru", "E"): 5, ("waylay", "E"): 5,
                      ("phoenix", "X"): 12}


@lru_cache(maxsize=256)
def track_color(track_id):
    rgb = hsv_to_rgb((track_id * .61803398875) % 1, .6, 1)
    return "#" + "".join(f"{round(channel*255):02x}" for channel in rgb)


def distance(a, b):
    return hypot(a[0]-b[0], a[1]-b[1])


def visible_group_member(candidate, members, t):
    """Identify a single locked participant from the face visible on the shared marker."""
    team, agent = candidate["team"], candidate.get("agent")
    owners = [tr for tr in members if tr.identity_locked and tr.team == team and tr.agent == agent]
    if len(owners) != 1:
        return None
    owner = owners[0]
    if clear_team_portrait(candidate):
        return owner.id
    # A partial face cannot disambiguate a group with an unidentified member.
    if any(not tr.identity_locked for tr in members):
        return None
    # The spike covers part of the face. Wait for a second matching portrait on that marker.
    previous = owner.partial_face_s
    if (candidate.get("appearance_method") == "carrier_badge" and candidate.get("heatmap_team", team) == team
            and candidate.get("agent_scores", {}).get(agent, 0) >= .58 and "original_team" not in candidate):
        owner.partial_face_s = t
    elif candidate.get("source") not in ("locked_portrait", "temporal_portrait"):
        return None
    if (previous is not None and 0 < t-previous <= .51 and owner.status == "merged"
            and distance(owner.center, candidate["center"]) <= 8):
        return owner.id
    return None


def associate(costs, global_assignment=False):
    """Associate feasible pairs, with unit-mass optimal transport for global assignment."""
    if not costs:
        return {}
    if global_assignment:
        tracks = sorted({key for _,key,_ in costs})
        detections = sorted({i for _,_,i in costs})
        ti = {key:j for j,key in enumerate(tracks)}
        di = {key:j for j,key in enumerate(detections)}
        size = max(len(tracks), len(detections))
        # A forbidden/dummy edge costs more than every possible valid edge combined.
        missing = (size + 1) * (1 + max(cost for cost,_,_ in costs))
        matrix = np.full((size, size), missing, np.float32)
        for cost,key,i in costs:
            matrix[ti[key],di[i]] = cost
        weight = np.ones((size,1), np.float32)
        _, _, flow = cv2.EMD(weight, weight, cv2.DIST_USER, matrix)
        return {key:i for _,key,i in costs if flow[ti[key],di[i]] > .5}
    matches, used = {}, set()
    for _, key, i in sorted(costs):
        if key not in matches and i not in used:
            matches[key] = i
            used.add(i)
    return matches


class HUDContext:
    def __init__(self):
        self.roster = {}
        self.dead = set()
        self.orientation = {}
        self.side_for_team = {}
        self.current_ids = set()
        self.side_color_read = self.confirmed_left_color = None

    def update(self, hud, candidates):
        self.current_ids.clear()
        if not hud:
            return
        if "players" in hud:
            clock = hud.get("tracking") or {}
            if clock.get("identity_suspended") or clock.get("locating_teams"):
                if self.confirmed_left_color is not None:
                    self.side_for_team.clear()
                self.side_color_read = self.confirmed_left_color = None
            if clock.get("identity_suspended"):
                return
            locked = hud.get("roster") or ()
            side_for_id = {team: side for side, team in (clock.get("team_sides") or {}).items()}
            if (len(locked) == 10 and set(side_for_id.values()) == {"left", "right"}
                    and not clock.get("locating_teams")
                    and Counter(p.get("team_id") for p in locked) == Counter({team: 5 for team in side_for_id})
                    and all(p.get("player_id") and p.get("agent") for p in locked)):
                # Slots can lag a layout change. Keep roster membership while life still needs a current read.
                for player in locked:
                    ident = player["player_id"]
                    self.roster[ident] = dict(self.roster.get(ident, {}), id=ident, agent=player["agent"],
                                              team=None, side=side_for_id[player["team_id"]])
            rows = []
            for card in hud["players"]:
                fixed = card.get("confirmed", {})
                if fixed.get("player_id") and fixed.get("agent"):
                    rows.append({"id": fixed["player_id"], "agent": fixed["agent"],
                                 "team": None, "side": card.get("side"), "state": fixed.get("state"),
                                 "abilities": [a["name"] for a in card.get("abilities", []) if a.get("name")]})
        else:
            rows = hud.get("roster", [])
        for row in rows:
            self.roster[row["id"]] = row
            if row.get("state") in ("alive", "dead"):
                self.current_ids.add(row["id"])
            if row.get("state") == "dead":
                self.dead.add(row["id"])
            elif row.get("state") == "alive":
                self.dead.discard(row["id"])
        for event in hud.get("events", []):
            ident = None
            if event["type"] in ("death", "player_died"):
                ident = event.get("player_id") or event.get("id")
            elif event["type"] == "killfeed_elimination":
                ident = (event.get("victim") or {}).get("player_id")
            if ident:
                self.dead.add(ident)

        if len(self.roster) == 10 and "players" in hud:
            left = {p["agent"] for p in self.roster.values() if p.get("side") == "left"}
            right = {p["agent"] for p in self.roster.values() if p.get("side") == "right"}
            if len(left) == 5 and left == right:
                if clock.get("locating_teams"):
                    self.side_for_team.clear()
                else:
                    self.update_mirrored_sides(hud)
                return

        # Infer broadcast colours from unique agents. Left/right can swap at halftime.
        for c in candidates:
            agent, team = c.get("agent"), c.get("team")
            if not agent or team not in (1, 2) or c.get("agent_scores", {}).get(agent, 0) < .70:
                continue
            sides = {p.get("side") for p in self.roster.values() if p["agent"] == agent}
            if len(sides) == 1 and None not in sides:
                left_teal = (sides == {"left"}) == (team == 1)
                self.orientation[agent] = left_teal
        votes = sum(1 if vote else -1 for vote in self.orientation.values())
        if abs(votes) >= 2:
            self.side_for_team = {1: "left" if votes > 0 else "right", 2: "right" if votes > 0 else "left"}

    def update_mirrored_sides(self, hud):
        colors = hud.get("side_colors") or {}
        left, right = colors.get("left"), colors.get("right")
        t = hud.get("timestamp_s")
        previous, self.side_color_read = self.side_color_read, None
        if {left, right} == {"red", "teal"} and t is not None:
            self.side_color_read = (t, left)
            if left != self.confirmed_left_color:
                self.confirmed_left_color = None
                if previous and previous[1] == left and 0 < t-previous[0] <= .51:
                    self.confirmed_left_color = left
        if self.confirmed_left_color is None:
            self.side_for_team.clear()
        else:
            teal, red = ("left", "right") if self.confirmed_left_color == "teal" else ("right", "left")
            self.side_for_team = {1: teal, 2: red}

    def buy_return_ids(self, hud, t):
        """A current buy roster can confirm identity without asserting anyone is alive."""
        if not hud or hud.get("mode") != "pre_round_hud":
            return set()
        clock = hud.get("tracking") or {}
        colors = hud.get("side_colors") or {}
        if (hud.get("status") != "segmented" or hud.get("recognition_status") != "recognized"
                or abs(hud.get("timestamp_s", -1)-t) > .01 or confirmed_tracking_round(hud) is None
                or clock.get("identity_suspended") or clock.get("locating_teams")
                or clock.get("layout_locked_slots", {}).get("pre_round_hud") != 10
                or len(self.roster) != 10 or len(self.side_for_team) != 2
                or colors.get(self.side_for_team[1]) != "teal" or colors.get(self.side_for_team[2]) != "red"):
            return set()
        return self.roster.keys() - self.dead

    def identify(self, candidate, agent):
        side = self.side_for_team.get(candidate["team"])
        choices = [p for p in self.roster.values() if p.get("team") in (None, candidate["team"])
                   and (not side or p.get("side") in (None, side))]
        scores = candidate.get("agent_scores", {})
        ranked = sorted({p["agent"] for p in choices if p["id"] not in self.dead},
                        key=lambda a: (-scores.get(a, -1), a))
        # A complete side roster can disambiguate a weak portrait match outside that roster.
        complete = len(choices) == 5 and (side is not None or all(p.get("team") == candidate["team"] for p in choices))
        if ranked and (not agent or (complete and agent not in ranked)):
            top = scores.get(ranked[0], -1)
            agent = None
            if top >= .60 and (len(ranked) == 1 or top-scores.get(ranked[1], -1) >= .055):
                agent = ranked[0]
        matching = [p for p in choices if p["agent"] == agent]
        identity = matching[0]["id"] if len(matching) == 1 else None
        return agent, identity if identity not in self.dead else None

    def contradicts(self, candidate):
        """Only rule out a named appearance once the complete relevant roster is locked."""
        team = candidate.get("team")
        side = self.side_for_team.get(team)
        roster = [p for p in self.roster.values() if p.get("team") == team
                  or (side and p.get("side") == side)]
        if candidate["kind"] != "player" or len(roster) != 5 or not candidate.get("agent"):
            return False
        alive = [p for p in roster if p["id"] not in self.dead]
        if any(p["agent"] == candidate["agent"] for p in alive):
            return False
        scores = candidate.get("agent_scores", {})
        return all(scores.get(p["agent"], 0) < .60 for p in alive)

    def living_owners(self, tracks, hud, t):
        """Only a currently verified, team-bound player can rule out a second slot."""
        living = current_living_ids(hud, t) - self.dead
        owners = {}
        for tr in tracks:
            if (tr.player_id not in living or not tr.identity_locked or not tr.team or t-tr.seen > 1
                    or not tr.agent or tr.agent == "yoru"):
                continue
            card = self.roster[tr.player_id]
            side = self.side_for_team.get(tr.team)
            same_team = card["team"] == tr.team if card.get("team") else side and card.get("side") == side
            if (same_team and card["agent"] == tr.agent
                    and self.identify({"team": tr.team}, tr.agent)[1] == tr.player_id):
                owners[tr.team, tr.agent] = tr.id
        return owners

    def limit_players(self, candidates, tracks, t):
        """Allocate excess detections to current living slots only on a fully observed side."""
        rejected = set()
        for team in (1, 2):
            side = self.side_for_team.get(team)
            roster = [row for key,row in self.roster.items() if key in self.current_ids
                      and (row.get("team") == team or side and row.get("side") == side)]
            indices = [i for i,c in enumerate(candidates) if c["kind"] == "player" and c["team"] == team]
            alive = [p for p in roster if p["id"] not in self.dead]
            if len(roster) != 5 or len(indices) <= len(alive):
                continue
            previous = {tr.player_id:tr for tr in tracks if tr.player_id and t-tr.seen <= 1}
            costs = []
            for slot, player in enumerate(alive):
                tr = previous.get(player["id"])
                for i in indices:
                    c = candidates[i]
                    score = c.get("agent_scores", {}).get(player["agent"], 0.)
                    if c.get("agent") == player["agent"]:
                        score += .15
                    if tr:
                        delta = distance(tr.predicted(t), c["center"])
                        if c.get("source") == "locked_portrait" and tr.identity_locked and delta <= 15 and c["agent"] == player["agent"]:
                            score = max(score, c["temporal_score"])
                        score += .20 * max(0., 1-delta/24)
                    costs.append((2-score, slot, i))
            chosen = set(associate(costs, global_assignment=True).values())
            rejected.update(i for i in indices if i not in chosen)
        return [c for i,c in enumerate(candidates) if i not in rejected] if rejected else candidates


@dataclass
class Track:
    id: int
    center: list
    kind: str
    team: int | None
    seen: float
    agent: str | None = None
    player_id: str | None = None
    velocity: tuple = (0., 0.)
    status: str = "visible"
    members: list = field(default_factory=list)
    alternatives: list = field(default_factory=list)
    group_candidates: list = field(default_factory=list)
    sightings: int = 0
    last_independent_s: float | None = None
    last_visible_s: float | None = None
    last_portrait_s: float | None = None
    partial_face_s: float | None = None
    alternate_agent: str | None = None
    alternate_count: int = 0
    identity_reads: int = 0
    identity_locked: bool = False
    subtype: str | None = None

    def update_agent(self, candidate):
        observed = candidate.get("agent")
        previous = self.agent
        if self.agent is None:
            self.agent = observed
        if self.identity_locked or self.player_id or not observed or observed == self.agent:
            self.alternate_agent, self.alternate_count = None, 0
        elif candidate.get("agent_scores", {}).get(observed, 0) >= .75:
            self.alternate_count = self.alternate_count+1 if self.alternate_agent == observed else 1
            self.alternate_agent = observed
            if self.alternate_count >= 2:
                self.agent = observed
                self.alternate_agent, self.alternate_count = None, 0
        else:
            self.alternate_agent, self.alternate_count = None, 0
        if self.agent != previous:
            self.identity_reads = 0
        if observed and observed == self.agent:
            self.identity_reads = min(12, self.identity_reads + 1)
            if self.identity_reads >= 2:
                self.identity_locked = True
        elif observed:
            self.identity_reads = max(0, self.identity_reads - 1)

    def predicted(self, t):
        dt = min(t-self.seen, .65)
        return [v + speed*dt for v, speed in zip(self.center, self.velocity)]

    def cost(self, c, t, method, unique_identity=False):
        if self.kind != c["kind"] or self.team != c["team"]:
            return None
        if (self.subtype == "possible_yoru_decoy") != (c.get("subtype") == "possible_yoru_decoy"):
            return None
        if c.get("source") in LOCAL_PORTRAITS and self.agent != c.get("agent"):
            return None
        observed = c.get("agent")
        if c.get("carrier_player_id") and ((self.player_id and self.player_id != c["carrier_player_id"])
                                           or (self.agent and self.agent != observed)):
            return None
        scores = c.get("agent_scores", {})
        if self.identity_locked and observed and observed != self.agent:
            if scores.get(observed, 0) >= .7 and scores[observed] - scores.get(self.agent, 0) >= .12:
                return None
        spatial_only = method == "nearest" and self.kind == "player"
        dist = distance(self.center if spatial_only else self.predicted(t), c["center"])
        gap = t-self.seen
        limit = 17 + 45*min(gap, 1)
        if gap > 1 and not spatial_only and self.identity_reads >= 3 and unique_identity:
            if c.get("agent") == self.agent:
                # Positive identification can bridge a longer gap. Positions in it stay unknown.
                limit = min(180, 17+45*gap)
        if gap > 3 and (not unique_identity or not self.agent or self.agent != c.get("agent")):
            return None
        if dist > limit:
            return None
        appearance = 0
        if not spatial_only and self.agent and c.get("agent_scores"):
            scores = c["agent_scores"]
            appearance = 34 * (max(scores.values()) - scores.get(self.agent, 0))
        return dist + appearance

    def can_share(self, other, t, center):
        if self.agent and self.agent == other.agent:
            return False
        if other.id in self.group_candidates or (other.id in self.members and self.id in other.members):
            return True
        if self.last_independent_s is None or t-self.last_independent_s > 1:
            return False
        if other.status == "merged":
            # Individual velocities freeze at merge entry. The shared marker can still move or stop.
            if not self.seen <= other.seen < t:
                return False
            before = distance(self.predicted(other.seen), other.center)
            after = distance(self.predicted(t), center)
            return before-after > 2*(t-other.seen)
        # Two parallel tracks do not merge just because one detection disappeared.
        dx, dy = (b-a for a,b in zip(self.center, other.center))
        vx, vy = (b-a for a,b in zip(self.velocity, other.velocity))
        closing_speed = -(dx*vx + dy*vy) / max(1., hypot(dx, dy))
        return closing_speed > 2

    def snapshot(self, zone, end=None):
        return {"id": self.id, "center": list(self.center), "kind": self.kind, "team": self.team,
                "agent": self.agent, "player_id": self.player_id, "status": "ended" if end else self.status,
                "members": list(self.members), "alternatives": list(self.alternatives), "end_reason": end,
                **({"subtype": self.subtype} if self.subtype else {}),
                "identity_locked": self.identity_locked,
                "color": track_color(self.id) if self.identity_locked else None,
                "zone": zone(self.center), "last_seen_s": self.seen,
                "last_independent_s": self.last_independent_s}


class TrackSet:
    def __init__(self, with_hud, method="motion", confirm_frames=1):
        if method not in METHODS:
            raise ValueError(f"Unknown tracking method: {method}")
        self.method = method
        self.publication = PlayerConfirmation(confirm_frames)
        self.context = HUDContext() if with_hud else None
        self.overlaps = OverlapLocations() if with_hud else None
        self.confirmed_round = None
        self.hud_rejections = 0
        self.tracks = {}
        self.next_id = 1
        self.pending_relocations = {}
        self.relocation_checks = {}
        self.pending_returns = {}
        self.pending_splits = {}
        self.yoru_pairs = {}
        self.carrier = CarrierEvidence() if with_hud else None

    def visible_locks(self):
        players = [tr for tr in self.tracks.values() if tr.kind == "player" and tr.status != "missing"]
        counts = Counter((tr.team,tr.agent) for tr in players)
        return {(tr.team, tr.agent): tr.center for tr in players if tr.identity_locked and tr.status == "visible"
                and counts[tr.team,tr.agent] == 1
                and (self.publication.frames == 1 or (tr.id in self.publication.players and
                     self.publication.players[tr.id].confirmed))
                and not any(other is not tr and distance(other.center,tr.center) < 18 for other in players)}

    def resolve_team_disagreement(self, candidate, t, appearances=None):
        alternative = candidate.get("heatmap_team")
        agent, team = candidate.get("agent"), candidate["team"]
        expected_id = None
        # A nearby effect can recolour one of two opposing portraits of the same agent.
        if (alternative is None and agent and agent != "yoru" and team in (1, 2)
                and candidate.get("source") == "portrait_only" and appearances
                and appearances.get((team, agent)) == 2 and (3-team, agent) not in appearances
                and any(tr.team == team and tr.agent == agent and tr.identity_locked and tr.status == "visible"
                        and 0 < t-tr.seen <= .51 and distance(tr.center, candidate["center"]) > 30
                        for tr in self.tracks.values())):
            alternative = 3-team
        if (alternative is None and appearances and team in (1, 2) and self.context and len(self.context.roster) == 10
                and candidate.get("source") == "portrait_only" and candidate.get("agent_scores", {}).get(agent, 0) >= .75):
            other_team = 3-team
            side = self.context.side_for_team.get(other_team)
            matching = [p for p in self.context.roster.values() if p["agent"] == agent]
            if (side and len(matching) == 1 and matching[0].get("side") == side
                    and matching[0]["id"] in self.context.current_ids
                    and appearances[team, agent] == 1 and (other_team, agent) not in appearances):
                alternative, expected_id = other_team, matching[0]["id"]
        if alternative is None or alternative == candidate["team"] or not candidate.get("agent"):
            return candidate
        nearby = [tr for tr in self.tracks.values() if tr.kind == "player" and 0 < t-tr.seen <= .75
                  and not (self.context and tr.player_id in self.context.dead)
                  and distance(tr.predicted(t), candidate["center"]) <= 15]
        if any(tr.team == candidate["team"] for tr in nearby):
            return candidate
        if any(tr.team == alternative and tr.agent == agent and tr.identity_reads >= 3
               and (expected_id is None or (tr.player_id == expected_id and tr.identity_locked
                    and tr.last_independent_s is not None and 0 < t-tr.last_independent_s <= .51
                    and distance(tr.predicted(t), candidate["center"]) <= 10))
               for tr in nearby):
            return {**candidate, "team": alternative, "original_team": candidate["team"]}
        return candidate

    def update_relocation_checks(self, hud, t):
        living = current_living_ids(hud, t) - self.context.dead
        self.relocation_checks = {pid: (ability, start) for pid, (ability, start) in self.relocation_checks.items()
                                  if pid in living and 0 < t-start <= RELOCATION_WINDOWS[ability]}
        if not living or hud.get("status") == "rejected_hud" or hud.get("mode") == "pre_round_hud":
            self.relocation_checks.clear()
            return
        for event in hud.get("events", ()):
            pid = event.get("player_id")
            ability = event.get("agent"), event.get("ability_slot")
            kind = "ultimate_used_possible" if ability[1] == "X" else "ability_used_possible"
            if (not event.get("crosses_replay") and ability in RELOCATION_WINDOWS and event["type"] == kind and pid in living
                    and event.get("timestamp_s") == t and self.context.roster.get(pid, {}).get("agent") == ability[0]
                    and event.get("round_number") in (None, self.confirmed_round)):
                self.relocation_checks[pid] = (ability, t)

    def match_relocations(self, candidates, matches, uncertain, team_counts, active_names, t, owners, hud):
        # A cast prompts a global recheck. Only consecutive destination portraits can move an ID.
        previous, self.pending_relocations = self.pending_relocations, {}
        assigned = {i: key for key, i in matches.items()}
        relocated = set()
        for i, c in enumerate(candidates):
            if (c["kind"] != "player" or (not self.relocation_checks and c.get("agent") != "omen")
                    or not clear_team_portrait(c)):
                continue
            identity = c["team"], c["agent"]
            if team_counts[identity] != 1 or active_names[identity] != 1:
                continue
            tr = next(tr for tr in self.tracks.values() if (tr.team, tr.agent) == identity and tr.kind == "player")
            check = self.relocation_checks.get(tr.player_id)
            prompted = check and check[0][0] == tr.agent and self.context.identify(c, tr.agent)[1] == tr.player_id
            if tr.agent == "yoru":
                prompted = (prompted and hud.get("observer_player_id") == tr.player_id
                            and (c.get("observer_highlight") or 0) >= .5)
            if ((not prompted and tr.agent != "omen") or matches.get(tr.id, i) != i
                    or not tr.identity_locked or tr.identity_reads < 3 or tr.status == "ambiguous"
                    or not 0 < t-tr.seen <= (RELOCATION_WINDOWS[check[0]] if prompted else 1.02)
                    or (not prompted and (tr.members or tr.group_candidates) and owners.get(identity) != tr.id)):
                continue
            other = self.tracks.get(assigned.get(i))
            if other is not None and other is not tr:
                # An anonymous, unconfirmed track can absorb a remote face before this pass.
                evidence = self.publication.players.get(other.id)
                if (not prompted or other.player_id or other.agent or other.identity_locked
                        or not evidence or evidence.confirmed):
                    continue
                del matches[other.id]
            prior = previous.get(tr.id)
            if prior and 0 < t-prior[0] <= .51 and distance(prior[1], c["center"]) <= 8+45*(t-prior[0]):
                matches[tr.id] = i
                relocated.add(tr.id)
            elif tr.id not in matches:
                self.pending_relocations[tr.id] = (t, tuple(c["center"]))
                uncertain.add(i)
        return relocated

    def lone_yoru(self, candidates, team, living, names):
        """Require one marker per living teammate and no evidence of a second Yoru."""
        side = self.context.side_for_team.get(team)
        roster = [p for p in self.context.roster.values()
                  if p.get("team") == team or side and p.get("side") == side]
        if len(roster) != 5 or team in self.yoru_pairs or any(
                c.get("subtype") == "possible_yoru_decoy" and c["team"] == team for c in candidates):
            return False
        expected = [p["agent"] for p in roster if p["id"] in living]
        return (all(p["id"] in living or p["id"] in self.context.dead for p in roster)
                and all(names[team, agent] == 1 for agent in expected)
                and sum(c["kind"] == "player" and c["team"] == team for c in candidates) == len(expected))

    def match_returning_players(self, candidates, matches, uncertain, names, living, hud, t, rows, zone):
        """Check the whole candidate list for lost HUD identities, even during a short gap."""
        previous, self.pending_returns = self.pending_returns, {}
        returned = {}
        eligible = living | self.context.buy_return_ids(hud, t)
        searching = {tr.player_id: tr for tr in self.tracks.values()
                     if tr.player_id in eligible and tr.id not in matches
                     and (tr.identity_locked or tr.last_visible_s is not None)}
        if not searching:
            return returned
        assigned = {i: key for key, i in matches.items()}
        selected = [i for i, c in enumerate(candidates) if (c.get("observer_highlight") or 0) >= .5]
        for i, candidate in enumerate(candidates):
            team, agent = candidate["team"], candidate.get("agent")
            carrier = candidate.get("carrier_player_id")
            if (candidate["kind"] != "player" or names[team, agent] != 1
                    or not (carrier or clear_team_portrait(candidate))):
                continue
            _, ident = self.context.identify(candidate, agent)
            track = searching.get(ident)
            if track is None or (track.team, track.agent) != (team, agent) or track.id in self.pending_relocations:
                continue
            if carrier and carrier != ident:
                continue
            on_camera = hud.get("observer_player_id") == ident and selected == [i]
            remote_yoru = agent == "yoru" and not carrier and not on_camera
            owner = self.tracks.get(assigned.get(i))
            if owner is not None:
                # An unnamed split can absorb every new portrait while the known ID stays parked.
                anonymous_split = (not owner.agent and not owner.identity_locked and not carrier
                                   and (owner.alternatives or owner.members or owner.group_candidates))
                if owner.player_id or owner.team != team or (owner.agent != agent and not anonymous_split):
                    continue
            center = tuple(candidate["center"])
            last = previous.get(track.id)
            repeated = (last and last[3] == remote_yoru and 0 < t-last[0] <= .51
                        and distance(last[1], center) <= 8+45*(t-last[0]))
            reads = last[2]+1 if repeated else 1
            if remote_yoru:
                # Gatecrash can cross the map without a HUD charge change at arrival.
                if (i in selected or not track.identity_locked or track.identity_reads < 3
                        or candidate["agent_scores"][agent] < .70
                        or not self.lone_yoru(candidates, team, living, names)
                        or (not repeated and ident not in self.relocation_checks and
                            (track.last_visible_s is None or t-track.last_visible_s > .51
                             or distance(track.center, center) <= 17+45*(t-track.seen)))):
                    continue
            # Searching the full map does not make an instantaneous cross-map jump plausible.
            plausible = (on_camera or ident in self.relocation_checks
                         or distance(track.center, center) <= 17+45*(t-track.seen))
            # CarrierEvidence already verified the same badge on consecutive frames.
            confirmed = reads >= 3 if remote_yoru else repeated and plausible
            if carrier == ident or confirmed:
                if owner is not None:
                    del matches[owner.id]
                    rows.append(owner.snapshot(zone, "reassociated"))
                    del self.tracks[owner.id]
                matches[track.id] = i
                returned[track.id] = ("carrier_badge" if carrier else
                                      "remote_portrait_sequence" if remote_yoru else "portrait_pair")
            else:
                self.pending_returns[track.id] = (t, center, reads, remote_yoru)
                if owner is None:
                    uncertain.add(i)
        return returned

    def resolve_yoru_pairs(self, candidates, t, hud):
        """Follow both visible markers once the spectator singles out the real Yoru."""
        previous, self.yoru_pairs = self.yoru_pairs, {}
        pairs = {}
        for i, c in enumerate(candidates):
            if c["kind"] == "player" and c.get("agent") == "yoru":
                pairs.setdefault(c["team"], []).append(i)
        if not previous and not any(len(indices) == 2 for indices in pairs.values()):
            return candidates
        highlighted = [i for i,c in enumerate(candidates) if c.get("observer_highlight")]
        observer_id = (hud or {}).get("observer_player_id")
        observer = (self.context.roster.get(observer_id)
                    if self.context and observer_id and observer_id in current_living_ids(hud, t) else None)
        decoys = set()
        for team, indices in pairs.items():
            prior = previous.get(team)
            if not all(clear_team_portrait(candidates[i]) for i in indices):
                continue
            centers = [candidates[i]["center"] for i in indices]
            if len(indices) == 1 and prior and prior.confirmed and 0 < t-prior.time <= .51:
                # Time since the last complete pair bounds where its missing member can be.
                radius = 8 + 45*(t-prior.time)
                self.yoru_pairs[team] = prior
                if distance(prior.other, centers[0]) <= radius < distance(prior.player, centers[0]):
                    decoys.add(indices[0])
                continue
            if len(indices) != 2:
                continue
            continuation = prior.continuation(centers, t) if prior else None
            selected = None
            if len(highlighted) == 1 and highlighted[0] in indices and candidates[highlighted[0]]["observer_highlight"] >= .5:
                selected = indices.index(highlighted[0])
            same_observer = False
            if selected is not None and observer:
                camera_team = observer.get("team") or next((k for k, side in self.context.side_for_team.items()
                                                            if side == observer.get("side")), None)
                same_observer = observer["agent"] == "yoru" and camera_team == team
                if observer["agent"] != "yoru" or camera_team not in (team, None):
                    selected = None
            if selected is not None:
                confirmed = bool(same_observer or selected == continuation)
            elif continuation is not None and prior.confirmed:
                selected, confirmed = continuation, True
            else:
                continue
            other = 1-selected
            self.yoru_pairs[team] = YoruPair(t, tuple(centers[selected]), tuple(centers[other]), confirmed)
            if confirmed:
                decoys.add(indices[other])
        output = list(candidates)
        for i in decoys:
            output[i] = {**candidates[i], "kind": "ability", "subtype": "possible_yoru_decoy",
                         "agent": None, "agent_scores": {}}
        return output

    def bind_group_yoru_observer(self, track, hud, t):
        """Bind the visible face at a shared marker when HUD confirms the current Yoru POV."""
        observer_id = (hud or {}).get("observer_player_id")
        if (self.context is None or track.player_id or track.agent != "yoru"
                or not observer_id or observer_id in self.context.dead
                or observer_id not in current_living_ids(hud, t)):
            return
        observer = self.context.roster.get(observer_id)
        side = self.context.side_for_team.get(track.team)
        if (observer and observer["agent"] == "yoru" and observer.get("team") in (None, track.team)
                and (not side or observer.get("side") in (None, side))
                and all(o.player_id != observer_id for o in self.tracks.values())):
            track.player_id = observer_id

    def split_identity(self, track, candidate, alternatives, raw_names, active_names):
        """A previously anonymous marker cannot resolve a split by matching its old name."""
        agent = candidate.get("agent")
        key = track.team, agent
        if (not self.context or self.method == "nearest" or track.player_id or track.agent
                or not agent or agent == "yoru" or raw_names[key] != 1 or active_names[key]
                or not clear_team_portrait(candidate, allow_carrier=True)
                or not all(self.tracks[k].identity_locked for k in alternatives)):
            return None
        _, ident = self.context.identify(candidate, agent)
        if not ident or any(other.player_id == ident for other in self.tracks.values()):
            return None
        card = self.context.roster[ident]
        side = self.context.side_for_team.get(track.team)
        if card["agent"] == agent and (card.get("team") == track.team or side and card.get("side") == side):
            return ident, agent

    def step(self, candidates, t, hud, zone, carrier_badge=None):
        previous_splits, self.pending_splits = self.pending_splits, {}
        rows = []
        visible_faces = set()
        visible_carriers = set()
        if self.context is not None:
            number = confirmed_tracking_round(hud)
            if number is not None and self.confirmed_round is not None and number != self.confirmed_round:
                # Edited broadcasts sometimes omit both the round end and the buy phase.
                rows.extend(tr.snapshot(zone, "confirmed_round_change") for tr in self.tracks.values())
                self.tracks.clear()
                self.context = HUDContext()
                self.yoru_pairs.clear()
                self.pending_relocations.clear()
                self.relocation_checks.clear()
                self.pending_returns.clear()
                self.carrier = CarrierEvidence()
            if number is not None:
                self.confirmed_round = number
            self.context.update(hud, candidates)
            if self.method != "nearest":
                self.update_relocation_checks(hud, t)
        appearances = Counter((c["team"], c.get("agent")) for c in candidates if c["kind"] == "player")
        candidates = [self.resolve_team_disagreement(c, t, appearances) for c in candidates]
        # A partial split can leave several anonymous markers at equal assignment cost.
        if any(t-tr.seen <= 1 and (len(tr.members) >= 3 or tr.group_candidates) for tr in self.tracks.values()):
            slots = [i for i, c in enumerate(candidates) if c["kind"] == "player"]
            players = sorted((candidates[i] for i in slots),
                             key=lambda c: (tuple(c["center"]), c["team"] or 0, c.get("agent") or ""))
            for i, player in zip(slots, players):
                candidates[i] = player
        candidates = self.resolve_yoru_pairs(candidates, t, hud)
        if self.carrier is not None:
            candidates = self.carrier.apply(candidates, hud, t, carrier_badge, self.context, self.tracks.values())
        raw_names = Counter((c["team"], c["agent"]) for c in candidates if c["kind"] == "player" and c.get("agent"))
        if self.context is not None:
            limited = self.context.limit_players(candidates, list(self.tracks.values()), t)
            self.hud_rejections = len(candidates)-len(limited)
            candidates = limited
        living = (current_living_ids(hud, t) - self.context.dead
                  if self.context and (hud or {}).get("status") != "rejected_hud" else set())
        parked = set()
        for key, tr in list(self.tracks.items()):
            reason = None
            if t-tr.seen > 1 and tr.group_candidates and (not tr.identity_locked or tr.player_id not in living):
                tr.group_candidates = []
            if self.context and tr.player_id in self.context.dead:
                reason = "confirmed_death"
            elif t-tr.seen > (8 if tr.identity_reads >= 3 and tr.kind == "player"
                              and self.method != "nearest" else 3):
                if (self.context is not None and self.method != "nearest" and tr.kind == "player"
                        and tr.player_id and (tr.identity_locked or tr.last_visible_s is not None)):
                    parked.add(tr.player_id)
                    tr.members, tr.alternatives = [], []
                else:
                    reason = "observation_gap"
            if reason:
                rows.append(tr.snapshot(zone, reason))
                del self.tracks[key]

        costs, matches = {}, {}
        names = Counter((c["team"], c["agent"]) for c in candidates if c["kind"] == "player" and c.get("agent"))
        active_names = Counter((tr.team, tr.agent) for tr in self.tracks.values() if tr.kind == "player" and tr.agent)
        for tr in self.tracks.values():
            if tr.player_id in parked:
                continue
            identity = (tr.team, tr.agent)
            unique = names[identity] == 1 and active_names[identity] == 1
            for i, c in enumerate(candidates):
                cost = tr.cost(c, t, self.method, unique)
                if cost is not None:
                    if (self.method != "nearest" and (tr.members or tr.group_candidates) and tr.identity_locked and unique
                            and tr.agent == c.get("agent") and clear_team_portrait(c)):
                        matches[tr.id] = i
                    costs.setdefault((tr.kind, tr.team), []).append((cost, tr.id, i))
        anchored = set(matches.values())
        for (kind,_), edges in costs.items():
            if anchored:
                edges = [edge for edge in edges if edge[1] not in matches and edge[2] not in anchored]
            matches.update(associate(edges, global_assignment=kind == "player" and self.method == "global"))

        # A selected portrait can temporarily lose its team-coloured ring.
        # Resolve this only after all direct same-team matches have been assigned.
        uncertain = set()
        used = set(matches.values())
        neutral_edges = []
        for i,c in enumerate(candidates):
            if i in used or c["kind"] != "player" or not c.get("agent"):
                continue
            possible = []
            for key,tr in self.tracks.items():
                if key in matches or tr.kind != "player" or tr.agent != c["agent"] or t-tr.seen > 1:
                    continue
                if tr.team == c["team"] or None not in (tr.team, c["team"]):
                    continue
                delta = distance(tr.predicted(t), c["center"])
                if delta <= 10+28*(t-tr.seen):
                    possible.append((delta, key, i))
            possible.sort()
            if len(possible) > 1 and possible[1][0]-possible[0][0] < 6:
                uncertain.add(i)
            elif possible:
                neutral_edges.append(possible[0])
        matches.update(associate(neutral_edges))
        owners = self.context.living_owners(self.tracks.values(), hud, t) if self.context else {}
        relocated = (self.match_relocations(candidates, matches, uncertain, raw_names, active_names, t, owners, hud)
                     if self.method != "nearest" else set())
        returned = (self.match_returning_players(candidates, matches, uncertain, raw_names, living, hud, t, rows, zone)
                    if self.context is not None and self.method != "nearest" else {})

        # Only a missing, previously identified teammate may claim a suppressed peak.
        peaks = [p for key, i in matches.items() for p in candidates[i].get("overlap_peaks", ())
                 if clear_team_portrait(candidates[i]) and self.tracks[key].agent == candidates[i]["agent"]]
        for peak in peaks:
            identity = peak["team"], peak["agent"]
            if (active_names[identity] != 1 or names[identity]
                    or sum((p["team"], p["agent"]) == identity for p in peaks) != 1
                    or any(c["kind"] == "player" and distance(c["center"], peak["center"]) < 6 for c in candidates)
                    or (self.context and self.context.contradicts(peak))):
                continue
            tr = next(tr for tr in self.tracks.values() if tr.kind == "player" and (tr.team, tr.agent) == identity)
            if (tr.id in matches or not tr.identity_locked or tr.last_portrait_s is None
                    or not 0 < t-tr.last_portrait_s <= .51 or distance(tr.center, peak["center"]) > 10):
                continue
            matches[tr.id] = len(candidates)
            candidates.append(peak)

        # A missing player may share an occupied detection with an approaching teammate.
        groups = {}
        for key, i in matches.items():
            groups[i] = [key]
        direct = {(self.tracks[k].team, self.tracks[k].agent) for k in matches}
        unresolved = {}
        pending = []
        for tr in self.tracks.values():
            if tr.id in matches or tr.kind != "player" or tr.sightings < 2:
                continue
            if t-tr.seen > 1:
                # Preserve a compact set of prior contacts without moving or refreshing a hidden player.
                if tr.group_candidates:
                    contacts = {}
                    for k in tr.group_candidates:
                        if k not in matches or k in relocated or k in returned:
                            continue
                        host = self.tracks[k]
                        point = candidates[matches[k]]["center"]
                        dt = t-host.seen
                        if (host.team == tr.team and 0 < dt <= .51
                                and distance(host.center, point) <= 8+45*dt):
                            contacts[k] = point
                    close = [k for k, point in contacts.items()
                             if any(k != other and distance(point, q) <= 28 for other, q in contacts.items())]
                    if len(close) >= 2:
                        unresolved[tr.id] = tr.group_candidates = close
                    else:
                        tr.group_candidates = []
                continue
            identity = tr.team, tr.agent
            if identity in owners and (owners[identity] != tr.id or identity in direct):
                tr.members = []
                continue
            near = [(distance(tr.predicted(t), candidates[i]["center"]), i) for i, member_ids in groups.items()
                    if candidates[i]["kind"] == "player" and tr.team == candidates[i]["team"]
                    and tr.can_share(self.tracks[member_ids[0]], t, candidates[i]["center"])]
            if not near:
                continue
            best = min(d for d, _ in near)
            if best > 18:
                continue
            close = [i for d, i in near if d <= 18 and d-best < 6]
            # Prefer continued contact over a different teammate merely passing nearby.
            close = [i for i in close if groups[i][0] in tr.members] or close
            if len(close) > 1:
                # Neither marker localizes the player. Keep both contacts for the next sample.
                unresolved[tr.id] = tr.group_candidates = sorted(groups[i][0] for i in close)
                tr.members = []
                continue
            group = groups[close[0]]
            if tr.group_candidates:
                pending.append((tr, group))
            else:
                group.append(tr.id)
        # A previous contact may itself have joined this group. A lost contact alone proves nothing.
        for tr, group in pending:
            if all(k in matches or k in group or k not in self.tracks for k in tr.group_candidates):
                group.append(tr.id)

        formerly_grouped = {k: list(v.members or v.alternatives or v.group_candidates) for k,v in self.tracks.items()}
        grouped = {key for group in groups.values() if len(group) > 1 for key in group}
        grouped.update(key for key, prior in formerly_grouped.items() if prior and key in matches)
        grouped.update(unresolved)
        highlighted = [i for i, c in enumerate(candidates) if (c.get("observer_highlight") or 0) >= .5]
        for i, c in enumerate(candidates):
            members = groups.get(i, [])
            if not members:
                if i in uncertain or c.get("source") in LOCAL_PORTRAITS:
                    continue
                if self.context and self.context.contradicts(c):
                    continue
                if c["kind"] == "player" and owners.get((c["team"], c.get("agent"))) in grouped:
                    continue
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = Track(key, c["center"], c["kind"], c["team"], t, subtype=c.get("subtype"))
                members = [key]
            if len(members) > 1:
                owner = visible_group_member(c, [self.tracks[key] for key in members], t)
                if owner is not None:
                    visible_faces.add(owner)
                    tr = self.tracks[owner]
                    if (self.context and not tr.player_id and c.get("appearance_method") == "carrier_badge"
                            and names[tr.team, tr.agent] == 1):
                        agent, identity = self.context.identify(c, tr.agent)
                        if agent == tr.agent and identity and all(o.player_id != identity for o in self.tracks.values()):
                            tr.player_id = identity
                    if highlighted == [i]:
                        self.bind_group_yoru_observer(self.tracks[owner], hud, t)
                if c.get("carrier_player_id"):
                    visible_carriers.update(key for key in members
                                            if self.tracks[key].player_id == c["carrier_player_id"])
            for key in members:
                tr = self.tracks[key]
                gap = t-tr.seen if tr.status == "missing" or key in relocated or key in returned else None
                merged = len(members) > 1
                tr.members = members.copy() if merged else []
                tr.group_candidates = []
                tr.status = "merged" if merged else "visible"
                if not merged:
                    if tr.team is None and c["team"] is not None:
                        tr.team = c["team"]
                    if c.get("source") not in LOCAL_PORTRAITS:
                        tr.sightings += 1
                        tr.last_independent_s = t
                    prior = formerly_grouped.get(key, [])
                    alternatives = [k for k in prior if k != key and k in self.tracks]
                    resolved = tr.agent and c.get("agent") == tr.agent and all(
                        self.tracks[k].agent != tr.agent for k in alternatives)
                    if alternatives and not resolved:
                        split = self.split_identity(tr, c, alternatives, raw_names, active_names)
                        if split:
                            if (previous_splits.get(key) == split and 0 < t-tr.seen <= .51
                                    and distance(tr.center, c["center"]) <= 8+45*(t-tr.seen)):
                                tr.agent, tr.identity_reads = split[1], 1
                                resolved = True
                            else:
                                self.pending_splits[key] = split
                    if alternatives and not resolved:
                        tr.status = "ambiguous"
                        tr.alternatives = sorted({key, *alternatives})
                    else:
                        tr.alternatives = []
                    dt = t-tr.seen
                    # A local face match across one dropped sample still measures approach to a group.
                    short_return = (gap is not None and gap <= .51 and tr.identity_locked
                                    and c.get("source") in LOCAL_PORTRAITS and distance(tr.center, c["center"]) <= 10)
                    if dt > 0 and not prior and (gap is None or short_return):
                        tr.velocity = tuple(max(-55, min(55, .4*v + .6*(b-a)/dt))
                                            for a,b,v in zip(tr.center, c["center"], tr.velocity))
                    elif gap is not None:
                        tr.velocity = (0., 0.)
                    if tr.status != "ambiguous":
                        if c.get("source") not in LOCAL_PORTRAITS:
                            tr.update_agent(c)
                            if tr.identity_locked and tr.agent == c.get("agent"):
                                tr.last_portrait_s = t
                        if self.context and tr.kind == "player":
                            agent, identity = self.context.identify(c, tr.agent)
                            if not tr.player_id and not tr.identity_locked:
                                tr.agent = agent
                            unique_yoru = agent != "yoru" or raw_names[(tr.team, agent)] == 1
                            if identity and unique_yoru and agent == tr.agent and all(o.player_id != identity for o in self.tracks.values() if o is not tr):
                                tr.player_id = identity
                tr.center = c["center"]
                if key in relocated or key in returned:
                    tr.velocity = (0., 0.)
                tr.subtype = c.get("subtype")
                tr.seen = t
                row = tr.snapshot(zone)
                if c.get("carrier_player_id") and tr.player_id == c["carrier_player_id"]:
                    row["position_source"] = "carrier_badge"
                if key in relocated:
                    row["position_source"] = "relocated_portrait"
                if key in returned:
                    row["reacquisition_source"] = returned[key]
                if c.get("source") in LOCAL_PORTRAITS:
                    row["position_source"] = c["source"]
                if gap is not None:
                    row["reacquired_after_s"] = gap
                if tr.subtype == "possible_yoru_decoy":
                    row["possible_abilities"] = ["FAKEOUT"]
                rows.append(row)
        for tr in self.tracks.values():
            if tr.seen < t:
                tr.status = "missing"
                rows.append(tr.snapshot(zone))
        published = self.publication.apply(rows, candidates, t)
        observed = {r["id"] for r in published if r["status"] not in ("missing", "ended")}
        # A visible face inside a group cannot confirm a new track or move its hidden teammates.
        for row in published:
            check = self.relocation_checks.get(row.get("player_id"))
            if check and row["status"] != "ended":
                key = row["id"]
                state = "matched" if key in relocated else "candidate" if key in self.pending_relocations else "searching"
                row["relocation_check"] = dict(slot=check[0][1], event_s=check[1], state=state)
                # The observed shade can still return to the cast location after cancellation.
                if key in relocated and check[0] != ("omen", "X"):
                    del self.relocation_checks[row["player_id"]]
            if row["id"] in unresolved:
                choices = [k for k in unresolved[row["id"]] if k in observed]
                if len(choices) > 1:
                    row["group_candidates"] = choices
            if row["id"] in visible_carriers and row["status"] == "merged":
                row.update(status="visible", position_source="carrier_badge")
            elif row["id"] in visible_faces and row["status"] == "merged":
                row.update(status="visible", position_source="group_portrait")
            if self.context and row.get("player_id") and row["status"] != "ended":
                tr = self.tracks[row["id"]]
                if row["status"] == "visible":
                    tr.last_visible_s = t
                else:
                    row["player_search"] = dict(
                        live_confirmed=tr.player_id in living, last_visible_s=tr.last_visible_s,
                        awaiting_repeat=tr.id in self.pending_returns or tr.id in self.pending_relocations,
                        candidate_tracks=[p["id"] for p in published if p["kind"] == "player"
                                          and not p.get("player_id") and p["status"] == "visible"
                                          and (p["team"], p["agent"]) == (tr.team, tr.agent)])
        return published


class MinimapTracking:
    def __init__(self, method="motion", compare_trackers=False, confirm_frames=1, player_detector="classical"):
        if method not in METHODS:
            raise ValueError(f"Unknown tracking method: {method}")
        self.method = method
        self.confirm_frames = confirm_frames
        self.player_detector = player_detector
        self.make_detector = detector_factory(player_detector)
        self.experiments = [m for m in METHODS if m != method] if compare_trackers else []
        self.other_modes = {}
        self.detector = self.difference_mask = None
        self.continuity = PortraitContinuity()
        self.map_name = self.round_key = self.last_time = None
        self.modes = {}
        self.atlas = None
        self.zones = []
        self.routes = None

    def zone(self, center):
        if self.atlas is None:
            return None
        x,y = map(round, center)
        if 0 <= y < self.atlas.shape[0] and 0 <= x < self.atlas.shape[1]:
            return self.zones[int(self.atlas[y,x])]
        return None

    def observe(self, image, map_name, timestamp_s, hud=None, round_key=None):
        start = perf_counter()
        if not isfinite(timestamp_s):
            raise ValueError("Non-finite video time")
        diagnostics = []
        changed_map = map_name not in (None, "unknown", self.map_name)
        reset = (not self.modes or changed_map or
                 (round_key is not None and self.round_key is not None and round_key != self.round_key) or
                 (self.last_time is not None and timestamp_s <= self.last_time))
        if reset:
            self.continuity = PortraitContinuity()
            self.modes = {k: TrackSet(k == "with_hud", self.method, self.confirm_frames)
                          for k in ("without_hud", "with_hud")}
            self.other_modes = {m: {k: TrackSet(k == "with_hud", m, self.confirm_frames) for k in self.modes}
                                for m in self.experiments}
            diagnostics.append("tracking_reset")
        if changed_map:
            self.map_name = identifier(map_name)
            self.detector = None
            self.atlas = None
            self.routes = None
            try:
                self.detector = self.make_detector(map_name)
            except (ValueError, FileNotFoundError) as error:
                diagnostics.append(str(error))
            root = Path("data/reference/minimap_tracking_zones")
            atlas = safe_child(root, f"{map_name}.png")
            if atlas.exists() and self.detector:
                self.atlas = cv2.imread(str(atlas), cv2.IMREAD_UNCHANGED)
                self.zones = json.loads(safe_child(root, f"{map_name}.json").read_bytes())
                links = safe_child(root, f"{map_name}.neighbors.json")
                if links.is_file():
                    self.routes = np.identity(len(self.zones), dtype=bool)
                    self.routes[:,0] = True
                    for index, adjacent in enumerate(json.loads(links.read_bytes())):
                        self.routes[index, adjacent] = True
        self.round_key = round_key if round_key is not None else self.round_key
        self.last_time = timestamp_s
        self.difference_mask = None
        candidates = []
        if image is None:
            diagnostics.append("missing_minimap")
        elif not self.detector or self.map_name != map_name:
            diagnostics.append("no_confirmed_reference")
        else:
            def local_search(pixels, changed):
                locks = self.modes["without_hud"].visible_locks()
                return self.continuity.observe(pixels, changed, [], timestamp_s, self.atlas, self.routes, locked_ids=locks)
            candidates, self.difference_mask = self.detector.detect(image, local_search)
            candidates.extend(residual_portraits(image, self.detector.mask, self.difference_mask, candidates,
                                                 self.continuity.recent, self.modes["without_hud"].tracks.values(), timestamp_s))
            candidates = self.continuity.observe(image, self.difference_mask, candidates, timestamp_s, self.atlas, self.routes)
            for window in self.continuity.windows.values():
                index = window["zone_index"]
                if index:
                    x,y,w,h = window["bbox"]
                    window["zones"] = [self.zones[i] for i in np.unique(self.atlas[y:y+h,x:x+w])
                                       if i and self.routes[index,i]]
        now = perf_counter()
        timing = {"detection": (now-start)*1000}
        result = {"timestamp_s": timestamp_s, "method": self.method, "confirm_frames": self.confirm_frames,
                  "candidates": candidates, "player_detector": self.player_detector,
                  "diagnostics": diagnostics, "timing_ms": timing}
        def run_modes(modes, target):
            nonlocal hud
            for mode, tracker in modes.items():
                if tracker.context is not None and callable(hud):
                    waiting = perf_counter()
                    hud = hud()
                    timing["hud_wait"] = (perf_counter()-waiting)*1000
                before = perf_counter()
                if (tracker.context is not None and image is not None and self.difference_mask is not None
                        and (hud or {}).get("spike_carrier_player_id") and "carrier_badge" not in result):
                    result["carrier_badge"] = locate_badge(image)
                target[mode] = tracker.step(candidates, timestamp_s, hud if tracker.context is not None else None,
                                            self.zone, result.get("carrier_badge"))
                if tracker.overlaps is not None:
                    if self.difference_mask is None or self.routes is None:
                        tracker.overlaps = OverlapLocations()
                    else:
                        living = current_living_ids(hud, timestamp_s) - tracker.context.dead
                        tracker.overlaps.annotate(target[mode], timestamp_s, living, self.atlas, self.routes)
                for track in target[mode]:
                    window = self.continuity.windows.get((track["team"], track["agent"]))
                    if image is not None and window and track["identity_locked"] and not track["end_reason"]:
                        track["local_search"] = window
                target["timing_ms"][mode] = (perf_counter()-before)*1000
            target["excess_hud_player_candidates"] = modes["with_hud"].hud_rejections
        run_modes(self.modes, result)
        timing["total"] = (perf_counter()-start)*1000 - timing.get("hud_wait", 0.)
        if self.experiments:
            result["alternatives"] = {}
            for method, modes in self.other_modes.items():
                target = {"timing_ms": {}}
                run_modes(modes, target)
                result["alternatives"][method] = target
        return result
