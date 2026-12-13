"""Recover a current partial minimap portrait near its last independent read."""

from collections import Counter
from functools import lru_cache
from math import dist

import cv2
import numpy as np

from valo.minimap_difference import portrait_detail
from valo.minimap_synthetic import agent_portraits


fy, fx = np.mgrid[-5:6, -5:6]
FACE = fx**2 + fy**2 <= 5**2
ry, rx = np.mgrid[-9:10, -9:10]
RING = (rx**2 + ry**2 >= 6**2) & (rx**2 + ry**2 <= 9**2) & (ry - rx < 3)
ox, oy = np.mgrid[-8:9, -8:9]
SEARCH = ox**2 + oy**2 <= 9**2
OFFSETS = np.stack((ox[SEARCH], oy[SEARCH]), axis=1)


@lru_cache(maxsize=1)
def _banks():
    rosters = agent_portraits()
    banks = {}
    for team, entries in rosters.items():
        raw, detail = [], []
        for entry in entries:
            sprite = entry["sprite"][:, :, :3]
            patch = sprite[3:14, 3:14]
            texture = portrait_detail(sprite)[3:14, 3:14]
            raw.extend((patch, cv2.flip(patch, 1)))
            detail.extend((texture, cv2.flip(texture, 1)))
        banks[team] = np.stack(raw), np.stack(detail)
    return [entry["agent"] for entry in rosters[1]], banks


def _anchors(recent, tracks, visible_names, timestamp):
    locked = Counter((tr.team, tr.agent) for tr in tracks if tr.identity_locked and tr.kind == "player"
                     and tr.last_independent_s is not None and 0 < timestamp - tr.last_independent_s <= .76)
    anchors = {}
    for identity, portrait in recent.items():
        age = timestamp - portrait.time
        if identity not in visible_names and locked[identity] == 1 and portrait.reads >= 2 and 0 < age <= .76:
            # At 4 Hz, the eligible anchor is at most three samples old.
            anchors[identity] = (portrait.center, 9 + 16 * age)
    return anchors


def _bank_scores(image, px, py, visible, templates):
    sample = image[py, px].astype(np.float32)
    mask = visible.astype(np.float32)
    count = mask.sum(axis=1)[:, None, None]
    centered = (sample - (sample * mask[..., None]).sum(axis=1, keepdims=True) / count) * mask[..., None]
    references = templates[:, FACE].astype(np.float32)
    # Normalize each reference over exactly the same surviving pixels as the current face.
    sums = np.einsum("np,apc->nac", mask, references, optimize=True)
    squares = mask @ (references**2).sum(axis=2).T
    ref_norm = np.sqrt(np.maximum(squares - (sums**2).sum(axis=2) / count[:, :, 0], 1))
    sample_norm = np.sqrt(np.maximum((centered**2).sum(axis=(1, 2)), 1))
    products = centered.reshape(len(sample), -1) @ references.reshape(len(references), -1).T
    scores = products / (sample_norm[:, None] * ref_norm)
    return scores.reshape(len(sample), -1, 2).max(axis=2)


def residual_portraits(image, map_mask, changed, objects, recent, tracks, timestamp):
    seeds = [p["center"] for p in objects if p["kind"] == "unknown" and max(p["bbox"][2:]) <= 32]
    if not seeds:
        return []
    players = [p for p in objects if p["kind"] == "player"]
    visible_names = {(p["team"], p.get("agent")) for p in players}
    anchors = _anchors(recent, tracks, visible_names, timestamp)
    searches = []
    for seed in seeds:
        reachable = {identity: anchor for identity, anchor in anchors.items() if dist(seed, anchor[0]) <= anchor[1] + 9}
        if reachable:
            searches.append((seed, reachable))
    if not searches:
        return []

    centers = np.asarray([p["center"] for p in players], dtype=int).reshape(-1, 2)
    hue, sat, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    vivid = (sat >= 32) & (value >= 60) & (changed != 0)
    lime = (hue >= 22) & (hue <= 45) & (sat >= 145) & (value >= 110)
    red = (hue <= 11) | (hue >= 165)
    teal = (hue >= 65) & (hue <= 107)
    detail = portrait_detail(image)
    names, banks = _banks()
    height, width = map_mask.shape
    fits = []
    for seed, reachable in searches:
        nearby = centers[((centers - seed)**2).sum(axis=1) <= 27**2]
        points = OFFSETS + seed
        x, y = points.T
        points = points[(x >= 9) & (x < width - 9) & (y >= 9) & (y < height - 9)]
        x, y = points.T
        separate = (((points[:, None] - nearby[None, :])**2).sum(axis=2) >= 8**2).all(axis=1)
        reachable_pixel = np.stack([((points - center)**2).sum(axis=1) <= radius**2
                                    for center, radius in reachable.values()]).any(axis=0)
        points = points[separate & reachable_pixel & map_mask[y, x]]
        x, y = points.T
        px, py = x[:, None] + fx[FACE], y[:, None] + fy[FACE]
        tx, ty = x[:, None] + rx[RING], y[:, None] + ry[RING]
        visible = ~lime[py, px]
        ring = vivid[ty, tx] & ~lime[ty, tx]
        for nx, ny in nearby:
            visible &= (px - nx)**2 + (py - ny)**2 >= 7**2
            ring &= (tx - nx)**2 + (ty - ny)**2 >= 8**2
        red_pixels, teal_pixels = (red[ty, tx] & ring).sum(axis=1), (teal[ty, tx] & ring).sum(axis=1)
        enough_face = (visible.sum(axis=1) >= 32) & ((visible & (changed[py, px] != 0)).sum(axis=1) >= 12)
        strongest = np.maximum(red_pixels, teal_pixels)
        clear_team = (strongest >= 7) & (strongest >= 1.25 * np.minimum(red_pixels, teal_pixels) + 1)
        for team, ring_matches in ((1, teal_pixels >= red_pixels), (2, red_pixels > teal_pixels)):
            group = np.flatnonzero(enough_face & clear_team & ring_matches)
            if not len(group):
                continue
            raw_bank, detail_bank = banks[team]
            raw = _bank_scores(image, px[group], py[group], visible[group], raw_bank)
            best = raw.argmax(axis=1)
            strength = raw[np.arange(len(raw)), best]
            margin = strength - np.partition(raw, -2, axis=1)[:, -2]
            passing = (strength >= .64) & (margin >= .13)
            if not passing.any():
                continue
            group, best, strength, margin = group[passing], best[passing], strength[passing], margin[passing]
            texture = _bank_scores(detail, px[group], py[group], visible[group], detail_bank)
            precision = texture[np.arange(len(texture)), best].copy()
            texture[np.arange(len(texture)), best] = -1
            detail_margin = precision - texture.max(axis=1)
            for i in np.flatnonzero((precision >= .56) & (detail_margin >= .10)):
                agent = names[best[i]]
                center = points[group[i]].tolist()
                anchor = reachable.get((team, agent))
                if anchor is None or dist(center, anchor[0]) > anchor[1]:
                    continue
                x, y = center
                fits.append((strength[i] + precision[i] - .015 * dist(center, seed), {
                    "kind": "player", "center": center, "bbox": [x-8, y-8, 17, 17], "team": team, "agent": agent,
                    "source": "residual_portrait", "appearance_method": "residual_portrait",
                    "agent_scores": {agent: float(strength[i])}, "residual_seed": seed,
                    "evidence": [float(strength[i]), float(margin[i]), float(precision[i]), float(detail_margin[i])],
                }))

    ranked = sorted(fits, key=lambda fit: fit[0], reverse=True)
    recovered, used_identities, used_seeds = [], set(), set()
    for rank, (score, candidate) in enumerate(ranked):
        identity = candidate["team"], candidate["agent"]
        seed = tuple(candidate["residual_seed"])
        if identity in used_identities or seed in used_seeds or any(dist(candidate["center"], p["center"]) < 10 for p in recovered):
            continue
        used_identities.add(identity)
        # Two separated face locations can both pass the same identity checks.
        # Leave the existing track unresolved when neither clearly wins.
        if any(other["team"] == identity[0] and other["agent"] == identity[1]
               and score-next_score <= .10 and dist(other["center"], candidate["center"]) >= 10
               for next_score, other in ranked[rank+1:]):
            continue
        used_seeds.add(seed)
        recovered.append(candidate)
    return recovered
