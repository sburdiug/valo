"""Recheck recent, independently recognized portraits against current minimap pixels."""
from collections import Counter
from dataclasses import dataclass
from math import dist

import cv2
import numpy as np


LOCAL_PORTRAITS = {"locked_portrait", "temporal_portrait", "exposed_portrait", "residual_portrait",
                   "face_core_portrait", "overlap_peak"}


@dataclass(frozen=True)
class YoruPair:
    time: float
    player: tuple
    other: tuple
    confirmed: bool

    def continuation(self, centers, timestamp):
        elapsed = timestamp - self.time
        if not 0 < elapsed <= .51:
            return None
        radius = 8 + 45*elapsed
        feasible = [i for i in (0, 1) if dist(self.player, centers[i]) <= radius
                    and dist(self.other, centers[1-i]) <= radius]
        return feasible[0] if len(feasible) == 1 else None


def exposed_match(image, changed, last, window, covers, atlas=None, routes=None):
    """Compare only face pixels that lie outside the neighbouring marker discs."""
    bx, by, w, h = window["bbox"]
    yy, xx = np.mgrid[by:by+h, bx:bx+w]
    distance_sq = np.full(xx.shape, np.inf)
    for player in covers:
        x, y = player["center"]
        distance_sq = np.minimum(distance_sq, (xx-x)**2 + (yy-y)**2)
    allowed = (distance_sq >= 5**2) & (distance_sq <= 12**2)
    if window["zone_index"]:
        allowed &= routes[window["zone_index"]][atlas[by:by+h, bx:bx+w]]
    cy, cx = yy[allowed], xx[allowed]
    if not len(cx):
        return None
    dy, dx = np.mgrid[-5:6, -5:6]
    face = dx**2 + dy**2 <= 5**2
    px, py = cx[:, None] + dx[face], cy[:, None] + dy[face]
    clear = np.ones(px.shape, bool)
    for player in covers:
        x, y = player["center"]
        clear &= (px-x)**2 + (py-y)**2 >= 9**2
    visible = clear.sum(axis=1)
    foreground = np.count_nonzero(clear & (changed[py, px] != 0), axis=1)
    strict = (visible >= 24) & (foreground >= 12)
    ox, oy = last.center
    displaced = ((last.scene is not None) & (visible >= 30) & (foreground < 12)
                 & (np.abs(cx-ox) <= 13) & (np.abs(cy-oy) <= 13)
                 & ((cx-ox)**2 + (cy-oy)**2 >= 4))
    keep = strict | displaced
    if not keep.any():
        return None
    cx, cy, visible = cx[keep], cy[keep], visible[keep]
    pixels = image[py[keep], px[keep]].astype(np.float32)
    template = last.image[face].astype(np.float32)
    mask = clear[keep, :, None]
    count = visible[:, None, None]
    # Subtract each channel's mean over the same surviving pixels in both faces.
    obs = (pixels - (pixels * mask).sum(axis=1, keepdims=True) / count) * mask
    ref = (template - (template * mask).sum(axis=1, keepdims=True) / count) * mask
    obs_energy = (obs * obs).sum(axis=(1, 2))
    ref_energy = (ref * ref).sum(axis=(1, 2))
    score = (obs * ref).sum(axis=(1, 2)) / np.sqrt(np.maximum(obs_energy * ref_energy, 1.))
    error = (np.abs(pixels - template) * mask).sum(axis=(1, 2)) / (3 * visible)
    def peak(eligible, min_score, margin):
        scores = np.where(eligible, score, -1.)
        i = scores.argmax()
        distant = (cx-cx[i])**2 + (cy-cy[i])**2 > 4**2
        if scores[i] >= min_score and scores[i]-scores[distant].max(initial=-1) >= margin:
            return i

    i = peak(strict[keep] & (ref_energy >= 3 * visible * 15**2) & (error <= 20), .92, .08)
    if i is not None:
        return [int(cx[i]), int(cy[i])], float(score[i]), int(visible[i])
    if not displaced.any():
        return None
    i = peak(displaced[keep] & (ref_energy >= 3 * visible * 18**2) & (error <= 14), .94, .12)
    if i is None:
        return None
    # A translated face must explain these pixels better than the old scene at this location.
    seen = mask[i, :, 0]
    current = pixels[i, seen]
    stationary = last.scene[cy[i]-oy+18+dy[face][seen], cx[i]-ox+18+dx[face][seen]].astype(np.float32)
    if np.abs(current - stationary).mean() < 22:
        return None
    current = current - current.mean(axis=0)
    stationary -= stationary.mean(axis=0)
    static_score = (current * stationary).sum() / max(1., np.linalg.norm(current) * np.linalg.norm(stationary))
    if score[i]-static_score < .25:
        return None
    return [int(cx[i]), int(cy[i])], float(score[i]), int(visible[i])


def face_core_match(image, changed, last, covers, atlas, routes):
    """Recheck a small, unoccluded face core close to its last independent read."""
    x, y = last.center
    if not (8 <= x < image.shape[1]-8 and 8 <= y < image.shape[0]-8):
        return None
    template = last.image[2:9, 2:9]
    if np.std(template, axis=(0, 1)).max() < 18:
        return None
    search = image[y-8:y+9, x-8:x+9]
    response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(response)
    cx, cy = x+u-5, y+v-5
    if score < .86 or dist((x, y), (cx, cy)) > 5 or any(dist((cx, cy), p["center"]) < 13 for p in covers):
        return None
    response[max(0,v-2):v+3, max(0,u-2):u+3] = -1
    if score - response.max() < .18:
        return None
    if atlas is not None and routes is not None and atlas[y,x] and not routes[atlas[y,x], atlas[cy,cx]]:
        return None
    observed = search[v:v+7, u:u+7]
    if (cv2.countNonZero(changed[cy-3:cy+4, cx-3:cx+4]) < 22
            or cv2.absdiff(observed, template).mean() > 12):
        return None
    return [cx, cy], score, 49


@dataclass
class Portrait:
    image: np.ndarray
    center: tuple
    time: float
    reads: int
    recovered_time: float | None = None
    recovered_center: tuple | None = None
    scene: np.ndarray | None = None


class PortraitContinuity:
    def __init__(self):
        self.recent = {}
        self.windows = {}

    def observe(self, image, changed, objects, timestamp, atlas=None, routes=None, *, locked_ids=None):
        players = [obj for obj in objects if obj["kind"] == "player"]
        named = [p for p in players if p.get("agent") and p.get("source") not in LOCAL_PORTRAITS]
        # A second lookalike elsewhere must not replace a recently anchored portrait.
        eligible = []
        for player in named:
            last = self.recent.get((player["team"],player["agent"]))
            if last and last.reads >= 2 and 0 < timestamp-last.time <= 1.25:
                since = last.recovered_time if last.recovered_time is not None else last.time
                origin = last.recovered_center or last.center
                if dist(player["center"],origin) > 8+45*(timestamp-since):
                    continue
            eligible.append(player)
        named = eligible
        counts = Counter((p["team"], p["agent"]) for p in named)
        proposals = []
        first_pass = locked_ids is not None
        if first_pass:
            self.windows.clear()
        for identity, last in list(self.recent.items()):
            age = timestamp-last.time
            extended = (1.25 < age <= 4 and last.recovered_time is not None
                        and 0 < timestamp-last.recovered_time <= .51)
            if (age > 1.25 and not extended) or age <= 0 or counts[identity] > 1:
                del self.recent[identity]
                continue
            if counts[identity] or last.reads < 2:
                continue
            if first_pass and (identity not in locked_ids or age > .75):
                continue
            if not first_pass and any((p["team"], p.get("agent")) == identity and p.get("source") == "locked_portrait" for p in players):
                continue
            radius = round(8+45*(timestamp-last.recovered_time if extended else age))
            x, y = last.recovered_center if extended else last.center
            if first_pass:
                if dist((x,y),locked_ids[identity]) > radius:
                    continue
                x, y = locked_ids[identity]
            x0, y0 = max(0, x-radius-5), max(0, y-radius-5)
            search = image[y0:y+radius+6, x0:x+radius+6]
            scores = cv2.matchTemplate(search, last.image, cv2.TM_CCOEFF_NORMED)
            zone = int(atlas[y,x]) if atlas is not None and routes is not None else 0
            if zone:
                local_zones = atlas[y0+5:y0+5+scores.shape[0], x0+5:x0+5+scores.shape[1]]
                scores[~routes[zone][local_zones]] = -1
            self.windows[identity] = {"center": [x,y], "radius_px": radius, "zone_index": zone,
                                      "bbox": [x0+5,y0+5,scores.shape[1],scores.shape[0]]}
            _, best, _, (u,v) = cv2.minMaxLoc(scores)
            cx,cy = x0+u+5,y0+v+5
            if best < (.94 if first_pass else .9 if extended else .82):
                # Recheck a stationary face across one sample of subpixel jitter near a teammate.
                if (first_pass or age > .30 or best < .75 or (cx, cy) != last.center
                        or not any(p["team"] == identity[0] and p.get("agent") != identity[1]
                                   and 10 <= dist(p["center"], last.center) <= 16 for p in players)):
                    continue
                ref = cv2.GaussianBlur(last.image, (5, 5), 1)
                now = cv2.GaussianBlur(image[cy-5:cy+6, cx-5:cx+6], (5, 5), 1)
                if cv2.absdiff(now, ref).mean() > 10 or cv2.matchTemplate(now, ref, cv2.TM_CCOEFF_NORMED)[0,0] < .88:
                    continue
            scores[max(0,v-6):v+7, max(0,u-6):u+7] = -1
            if best - float(scores.max()) < .08:
                continue
            if cv2.countNonZero(changed[cy-5:cy+6,cx-5:cx+6]) < 12:
                continue
            icon = image[max(0,cy-8):cy+9, max(0,cx-8):cx+9]
            _, spread = cv2.meanStdDev(cv2.cvtColor(icon, cv2.COLOR_BGR2YCrCb))
            if max(spread[1,0], spread[2,0]) < 7:
                # Geometry corners can match themselves perfectly across many frames.
                continue
            proposals.append((best, identity, [cx,cy]))

        output = list(objects)
        for best, (team,agent), center in sorted(proposals, key=lambda proposal: -proposal[0]):
            if any(dist(p["center"],center) < 10 for p in players):
                continue
            cx, cy = center
            result = {"kind": "player", "team": team, "agent": agent, "center": center,
                      "bbox": [cx-8,cy-8,17,17], "source": "locked_portrait" if first_pass else "temporal_portrait",
                      "temporal_score": best, "agent_scores": {}}
            # Replace a small residual at the same marker; preserve nearby effects and walls.
            output = [obj for obj in output if not (
                obj["kind"] == "unknown" and max(obj["bbox"][2:]) <= 20 and dist(obj["center"], center) <= 5)]
            output.append(result)
            players.append(result)
            if best >= .9:
                portrait = self.recent[team,agent]
                portrait.recovered_time, portrait.recovered_center = timestamp, tuple(center)
        if first_pass:
            return output
        direct = [p for p in players if p.get("source") not in ("temporal_portrait", "exposed_portrait")]
        known = {(p["team"], p.get("agent")) for p in players}
        for identity, last in self.recent.items():
            window = self.windows.get(identity)
            if identity in known or not window or last.reads < 2:
                continue
            covers = [p for p in direct if dist(p["center"], window["center"]) <= window["radius_px"] + 12]
            if not any(p.get("agent") and p["agent"] != identity[1] and p["team"] == identity[0] for p in covers):
                continue
            hit = exposed_match(image, changed, last, window, covers, atlas, routes)
            source = "exposed_portrait"
            if hit is None and 0 < timestamp - last.time <= .51:
                hit = face_core_match(image, changed, last, covers, atlas, routes)
                source = "face_core_portrait"
            if hit is None:
                continue
            center, score, area = hit
            if any(dist(p["center"], center) < 5 for p in players):
                continue
            cx, cy = center
            player = dict(kind="player", team=identity[0], agent=identity[1], center=center,
                          bbox=[cx-8,cy-8,17,17], source=source, temporal_score=score,
                          covering_centers=[p["center"] for p in covers if dist(p["center"], center) < 14],
                          visible_template_pixels=area, agent_scores={})
            output.append(player)
            players.append(player)
            last.recovered_center, last.recovered_time = tuple(center), timestamp
        for p in named:
            identity = (p["team"], p["agent"])
            if counts[identity] != 1:
                continue
            x,y = p["center"]
            patch = image[y-5:y+6, x-5:x+6]
            if patch.shape != (11,11,3) or np.max(np.std(patch,axis=(0,1))) < 14:
                continue
            last = self.recent.get(identity)
            reads = last.reads+1 if last and dist(last.center,(x,y)) <= 55 else 1
            scene = image[y-18:y+19, x-18:x+19]
            self.recent[identity] = Portrait(patch.copy(), (x,y), timestamp, min(3,reads),
                                             scene=scene.copy() if scene.shape == (37,37,3) else None)
        return output
