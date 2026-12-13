"""Localize the carried Spike from its minimap glyph and a current HUD card."""
from functools import lru_cache
from math import dist

import cv2
import numpy as np

from valo.minimap_overlap import current_living_ids
from valo.minimap_difference import clear_team_portrait


def _channels(image):
    blue, green, red = cv2.split(image)
    return cv2.subtract(cv2.min(green, red), blue), cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


@lru_cache(maxsize=1)
def _template():
    path = "data/reference/hud_spike/carrier_minimap_1080p.png"
    image = cv2.imread(path)
    if image is None or image.shape != (12, 13, 3):
        raise ValueError(f"Missing or incompatible carried Spike template: {path}")
    return _channels(image)


def locate_badge(image):
    """Compare the dark inner glyph and its yellow-green outline around colour islands."""
    if image.shape != (390, 389, 3):
        return None
    chroma, gray = _channels(image)
    _, _, stats, centers = cv2.connectedComponentsWithStats(np.uint8(chroma >= 65))
    matches = []
    for (_, _, w, h, area), center in zip(stats[1:], centers[1:]):
        if not (12 <= area <= 225 and 4 <= w <= 22 and 4 <= h <= 22):
            continue
        x, y = np.rint(center).astype(int)
        if not (11 <= x < image.shape[1]-11 and 11 <= y < image.shape[0]-11):
            continue
        window = np.s_[y-10:y+12, x-10:x+12]
        colour, luminance = _template()
        response = (cv2.matchTemplate(chroma[window], colour, cv2.TM_CCOEFF_NORMED)
                    + cv2.matchTemplate(gray[window], luminance, cv2.TM_CCOEFF_NORMED)) * .5
        _, score, _, (dx, dy) = cv2.minMaxLoc(response)
        # In this crop the player's centre lies 12 px right of the template's top left.
        matches.append((score, [int(x-10+dx+12), int(y-10+dy)]))
    if not matches:
        return None
    matches.sort(key=lambda hit: hit[0], reverse=True)
    score, center = matches[0]
    return {"center": center, "score": score, "runner_up": matches[1][0] if len(matches) > 1 else 0.}


class CarrierEvidence:
    def __init__(self):
        self.previous = None

    def apply(self, candidates, hud, t, badge, context, tracks):
        previous, self.previous = self.previous, None
        ident = (hud or {}).get("spike_carrier_player_id")
        if not badge or not ident or ident not in current_living_ids(hud, t) or ident in context.dead:
            return candidates
        owner = context.roster.get(ident)
        if not owner:
            return candidates
        team = owner.get("team") or next((k for k, side in context.side_for_team.items()
                                          if side == owner.get("side")), None)
        if team not in (1, 2):
            return candidates
        center, score = badge["center"], badge["score"]
        consecutive = previous and previous[1] == ident and 0 < t - previous[0] <= .51
        nearby = consecutive and dist(center, previous[2]) < 10 and previous[3] >= .55
        if score < (.46 if nearby else .55) or score - badge["runner_up"] < .10:
            return candidates
        self.previous = (t, ident, center, score)
        if not consecutive or dist(center, previous[2]) > 8+42*(t-previous[0]):
            return candidates
        agent = owner["agent"]
        players = [(i, c) for i, c in enumerate(candidates)
                   if c["kind"] == "player" and c.get("team") in (None, team)]
        neighbors = sorted((dist(c["center"], center), i) for i, c in players)
        named = [(delta, i) for delta, i in neighbors if delta <= 19 and candidates[i].get("agent") == agent]
        if named:
            if len(named) != 1 or named[0][0] > 8 or candidates[named[0][1]].get("team") != team:
                return candidates
            result = list(candidates)
            index = named[0][1]
            result[index] = {**result[index], "carrier_player_id": ident}
            return result
        if any(c.get("team") == team and c.get("agent") == agent and clear_team_portrait(c) for _, c in players):
            return candidates
        roster = [row["agent"] for key, row in context.roster.items() if key in context.current_ids
                  and (row.get("team") == team or owner.get("side") and row.get("side") == owner["side"])]
        compatible = None
        for delta, i in neighbors:
            c = candidates[i]
            if delta > 7:
                break
            if (not c.get("agent") or (len(roster) == 5 and c.get("appearance_method") == "carrier_badge"
                                       and c["agent"] not in roster)):
                compatible = i
                break
        if compatible is not None and dist(center, candidates[compatible]["center"]) >= 5:
            point = candidates[compatible]["center"]
            if any(tr.team == team and tr.identity_locked and tr.player_id and tr.player_id != ident
                   and tr.status == "visible" and dist(tr.predicted(t), point) <= 5 for tr in tracks):
                # The unnamed centre still supports a different, established player's trajectory.
                neighbors = [(delta, i) for delta, i in neighbors if i != compatible]
                compatible = None
        if compatible is None and (any(delta < 6 for delta, _ in neighbors)
                                or any(tr.player_id == ident and tr.status == "merged" and dist(center, tr.center) < 13
                                       and not (tr.partial_face_s is not None and 0 < t-tr.partial_face_s <= .76
                                                and dist(center, tr.center) <= 8)
                                       for tr in tracks)):
            return candidates
        x, y = center
        measurement = dict(kind="player", center=center, bbox=[x-8, y-8, 17, 17], team=team,
                           agent=agent, source="hud_carrier_badge", carrier_player_id=ident, agent_scores={})
        result = list(candidates)
        if compatible is None:
            result.append(measurement)
        else:
            result[compatible] = {**candidates[compatible], **measurement}
        return result
