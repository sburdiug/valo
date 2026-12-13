"""Calibrated live-card indicators and ordered ability-change observations."""

import hashlib
import json
from functools import cache
from pathlib import Path

import cv2
import numpy as np

DEFAULT_CATALOG = Path("data/reference/agent_abilities/13.08/agents.json")
SLOTS = ("C", "Q", "E")


def load_catalog(path):
    data = Path(path).read_bytes()
    catalog = json.loads(data)
    for name, agent in catalog["agents"].items():
        if [a["slot"] for a in agent["abilities"]] != list(SLOTS):
            raise ValueError(f"Expected ordered C/Q/E abilities: {name}")
        for ability in agent["abilities"]:
            maximum = ability["max_charges"]
            if maximum is not None and (type(maximum) is not int or maximum < 1):
                raise ValueError(f"Invalid ability capacity: {name}/{ability['slot']}")
            cost = ability["cost_credits"]
            if cost is not None and (type(cost) is not int or cost < 0):
                raise ValueError(f"Invalid ability price: {name}/{ability['slot']}")
            free = ability.get("free_charges_per_round")
            if free is not None and (type(free) is not int or free < 0 or (maximum is not None and free > maximum)):
                raise ValueError(f"Invalid free ability grant: {name}/{ability['slot']}")
            if ability["indicator"] not in ("pips", "resource", "shared_resource", "ammo", "icon_charges"):
                raise ValueError(f"Unknown ability indicator: {name}/{ability['slot']}")
        points = agent["ultimate"]["points_required"]
        if points is not None and (type(points) is not int or not 5 <= points <= 12):
            raise ValueError(f"Invalid ultimate capacity: {name}")
    return catalog["agents"], {"path": str(Path(path)), "sha256": hashlib.sha256(data).hexdigest(),
                               "balance_patch": catalog["balance_patch"]}


def charges(card, side, slot, maximum, mode="live_hud"):
    centers = ((202, 246, 290) if side == "left" else (651, 695, 739)) if mode == "pre_round_hud" else ((80, 122, 164) if side == "left" else (150, 192, 234))
    center = centers[SLOTS.index(slot)]
    # shortcut: 1080p VCT rectangular charge marks; resource gauges need separate calibration.
    region = card[34 if maximum > 2 else 36:49, center-19:center+20] if mode == "pre_round_hud" else card[74:84, center-19:center+20]
    icon = cv2.cvtColor(card[5:34, center-14:center+15] if mode == "pre_round_hud" else card[49:73, center-14:center+15], cv2.COLOR_BGR2GRAY)
    if icon.std() < 12 or np.count_nonzero(icon > 80) < 12:
        return None
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    mask = np.uint8((hsv[:, :, 2] > 180) & (hsv[:, :, 1] < 100))*255
    _, _, parts, _ = cv2.connectedComponentsWithStats(mask)
    marks = [p for p in parts[1:] if 4 <= p[2] <= 10 and 2 <= p[3] <= 5 and p[4] >= 8]
    if sum(p[4] for p in marks) != np.count_nonzero(mask) or len(marks) > maximum:
        return None
    return len(marks)


@cache
def ring_samples(side, total):
    samples = []
    for x in (24, 25, 26) if side == "left" else (287, 288, 289):
        for y in (64, 65, 66, 67):
            for radius in (20, 21):
                angles = -np.pi/2+(np.arange(total)+.5)*2*np.pi/total
                xx, yy = [], []
                for dr in (-.5, 0, .5):
                    for da in (-.06, 0, .06):
                        xx.append(np.rint(x+(radius+dr)*np.cos(angles+da)).astype(int))
                        yy.append(np.rint(y+(radius+dr)*np.sin(angles+da)).astype(int))
                samples.append((xx, yy))
    return np.array([s[0] for s in samples]), np.array([s[1] for s in samples])


def ultimate_points(card, side, total):
    if total is None:
        return None, None
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    center = 25 if side == "left" else 288
    icon = gray[54:76, center-11:center+12]
    if icon.std() < 15 or np.count_nonzero(icon > 110) < 12:
        return None, None
    xx, yy = ring_samples(side, total)
    values = gray[yy, xx].astype(float)
    bright = np.median(values, axis=1) >= 160
    # Filled segments start at twelve o'clock and advance clockwise on both columns.
    models = np.arange(total)[None, :] < np.arange(total+1)[:, None]
    error = np.where(models[:, None, None, :], np.clip((180-values)/180, 0, 1),
                     np.clip((values-25)/100, 0, 1)).mean(axis=(2, 3))
    points, geometry = np.unravel_index(error.argmin(), error.shape)
    if error[points, geometry] > .10 or (points == 0 and bright.any()):
        return None, None
    return int(points), bool(points == total)


def read_loadout(card, side, agent, alive, catalog, mode="live_hud"):
    entry = catalog.get(agent)
    shape = (55, 938, 3) if mode == "pre_round_hud" else (93, 313, 3)
    if entry is None or card.shape != shape:
        return [], {"name": None, "points_required": None, "points": None, "ready": None, "status": "unsupported"}
    abilities = []
    for ability in entry["abilities"]:
        supported = ability["indicator"] in ("pips", "ammo") and ability["max_charges"] is not None
        value = charges(card, side, ability["slot"], ability["max_charges"], mode) if alive and supported else None
        abilities.append({"slot": ability["slot"], "name": ability["name"], "max_charges": ability["max_charges"],
                          "cost_credits": ability["cost_credits"], "charges": value,
                          "free_charges_per_round": ability.get("free_charges_per_round"),
                          "status": "skipped_dead" if not alive else "observed" if value is not None else "unreadable" if supported else "unsupported_resource"})
    ult = entry["ultimate"]
    points, ready = ultimate_points(card, side, ult["points_required"]) if alive and mode == "live_hud" else (None, None)
    return abilities, {"name": ult["name"], "points_required": ult["points_required"], "points": points,
                       "ready": ready,
                       "status": "skipped_dead" if not alive else "ready" if ready else "charging" if ready is False else "unknown"}


class AbilityTracker:
    def __init__(self):
        self.states = {}

    def update(self, result, round_id):
        live = result["mode"] in ("live_hud", "pre_round_hud", "round_win") and result.get("recognition_status") == "recognized" and not result["tracking"]["identity_suspended"]
        seen = set()
        for player in result["players"] if live else []:
            fixed = player.get("confirmed", {})
            pid = fixed.get("player_id")
            if pid is None:
                continue
            fixed["abilities"] = []
            alive = player.get("state") != "dead"
            fields = [(a["slot"], a, a["charges"] if alive else None) for a in player.get("abilities", [])]
            ult = player.get("ultimate", {})
            if ult:
                value = (ult["points"], ult["ready"]) if alive and ult["points"] is not None else None
                fields.append(("X", ult, value))
            for key, raw, value in fields:
                token = (pid, key)
                seen.add(token)
                initial = token not in self.states
                state = self.states.setdefault(token, dict(value=None, candidate=None, count=0, round=round_id, last_seen=None, round_baseline=False,
                                                          carried=None, baseline=None))
                changed_round = state["round"] != round_id
                if changed_round or initial:
                    previous_round = state["round"]
                    state.update(candidate=None, count=0, round=round_id, round_baseline=True)
                    if key != "X":
                        supported = state["value"] is not None or value is not None or raw.get("status") == "unreadable"
                        reset = round_id in (0, 12) or (round_id is not None and round_id >= 24)
                        carried = 0 if reset else state["value"] if not initial and previous_round is not None and round_id == previous_round+1 else None
                        free = raw.get("free_charges_per_round")
                        if free is None and raw.get("cost_credits") == 0:
                            free = raw["max_charges"]
                        if not supported:
                            carried = free = None
                        baseline = max(carried, free or 0) if carried is not None else free if free == raw["max_charges"] else None
                        state.update(value=baseline if baseline is not None else state["value"], carried=carried, baseline=baseline)
                if value is not None and value != state["candidate"]:
                    state["candidate_at_s"] = result["timestamp_s"]
                state["count"] = state["count"]+1 if value is not None and value == state["candidate"] else int(value is not None)
                state["candidate"] = value
                if state["count"] >= 2:
                    old = state["value"]
                    if old is not None and state['last_seen'] is not None and value != old and (key == "X" or not state["round_baseline"]):
                        if key == "X":
                            if value[1]:
                                kind = "ultimate_ready"
                            elif old[1] and not state["round_baseline"]:
                                kind = "ultimate_used_possible"
                            else:
                                kind = "ultimate_points_changed"
                        else:
                            kind = "ability_inventory_changed" if result["mode"] == "pre_round_hud" else "ability_used_possible" if value < old else "ability_charges_gained"
                        result["events"].append({"type": kind, "timestamp_s": result["timestamp_s"],
                                                 "player_id": pid, "team_id": fixed["team_id"], "slot": player["slot"],
                                                 "name": fixed["name"], "agent": fixed["agent"], "ability_slot": key,
                                                 "ability_name": raw["name"], "changes": {"points" if key == "X" else "charges": {"old": old[0] if key == "X" else old, "new": value[0] if key == "X" else value}},
                                                 "inferred": kind.endswith("_possible"), "previous_observed_at_s": state["last_seen"],
                                                 "first_observed_at_s": state["candidate_at_s"],
                                                 "round_number": round_id+1 if round_id is not None else None,
                                                 "round_elapsed_s": result["round_clock"]["elapsed_s"]})
                    state["value"], state["last_seen"], state["round_baseline"] = value, result["timestamp_s"], False
                current = value is not None and state["count"] >= 2
                saved = {"name": raw["name"], "current": current, "observations": min(2, state["count"]), "observed_at_s": state["last_seen"]}
                if key == "X":
                    confirmed = state["value"]
                    saved.update(points=confirmed[0] if confirmed else None, ready=confirmed[1] if confirmed else None,
                                 points_required=raw["points_required"])
                    fixed["ultimate"] = saved
                else:
                    saved.update(slot=key, charges=state["value"], max_charges=raw["max_charges"],
                                 carried_charges=state["carried"], round_baseline=state["baseline"],
                                 cost_credits=raw.get("cost_credits"))
                    fixed["abilities"].append(saved)
        for key, state in self.states.items():
            if key not in seen:
                state.update(candidate=None, count=0)
