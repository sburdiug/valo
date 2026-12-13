"""Local visual evidence for Yoru's tether. A marker never moves a player."""
from functools import cache
from math import dist

import cv2
import numpy as np


@cache
def gate_views():
    # Quantized glyph from Sunset 6869.761 (168,158), in the brighter team channel.
    glyph = np.float32([list(map(int, row)) for row in (
        "0000000000000", "0000124224100", "0000049768510", "0012388424882",
        "0014795001871", "0010487302850", "0000179536730", "0000586687200",
        "0004652145000", "0123410004200", "0010000003200", "0000000000000",
        "0000000000000")])
    views = np.stack([cv2.warpAffine(glyph, cv2.getRotationMatrix2D((6, 6), a, 1), (13, 13))
                      for a in range(0, 360, 15)]).reshape(-1, 169)
    views -= views.mean(axis=1, keepdims=True)
    return views / np.linalg.norm(views, axis=1, keepdims=True)


def _find(image, color, origin, radius, portraits, threshold):
    x, y = map(round, origin)
    left, top = max(0, x-radius-6), max(0, y-radius-6)
    patch = image[top:y+radius+7, left:x+radius+7]
    if min(patch.shape[:2]) < 13:
        return None
    _, green, red = cv2.split(patch)
    bright, other = (green, red) if color == "teal" else (red, green)
    chroma = cv2.blur(cv2.subtract(bright, other, dtype=cv2.CV_16S), (7, 7))
    low, high = (15, 50) if color == "teal" else (25, 105)
    # Compute normalized correlations only at coloured peaks on dark discs.
    plane = np.minimum(bright, 160)
    mean = cv2.blur(plane, (13, 13))
    inner = cv2.blur(plane, (5, 5))
    # Equal-luma red discs have a brighter dominant channel than teal ones
    # by about (0.587 - 0.299) / (0.587 + 0.299) of the G-R separation.
    limit = 107 if color == "teal" else 107 + np.minimum(chroma // 3, 14)
    mask = (chroma >= low) & (chroma <= high) & (mean < limit) & (inner > mean+12) & (inner >= 88)
    rows, cols = np.nonzero(mask[6:-6, 6:-6])
    if not len(rows):
        return None
    patches = np.lib.stride_tricks.sliding_window_view(plane, (13, 13))[rows, cols]
    values = np.float32(patches).reshape(-1, 169)
    values -= values.mean(axis=1, keepdims=True)
    scores = cv2.gemm(values, gate_views(), 1, None, 0, flags=cv2.GEMM_2_T).max(axis=1)
    scores /= np.maximum(1, np.linalg.norm(values, axis=1))
    for k in np.argsort(scores)[::-1]:
        if scores[k] < threshold:
            break
        # A brighter red patch needs a stronger shape match even on an existing track.
        if mean[rows[k]+6, cols[k]+6] >= 107 and scores[k] < .68:
            continue
        point = [left+6+int(cols[k]), top+6+int(rows[k])]
        if dist(point, origin) <= radius and all(dist(point, p) >= 10 for p in portraits):
            return dict(center=point, color=color, correlation=round(float(scores[k]), 3))


def gatecrash(image, candidates, color, prior, t, recent_cast):
    portraits = [p["center"] for p in candidates if p.get("kind") == "player"]
    team = 1 if color == "teal" else 2
    owners = [p["center"] for p in candidates if p.get("agent") == "yoru" and p.get("team") == team]
    if prior and prior["color"] == color and t-prior["seen"] <= 1:
        # A portrait on the tether hides it. Its bright directional rim is not a moving tether.
        if any(dist(p, prior["center"]) <= 6 for p in owners):
            return None
        hit = _find(image, color, prior["center"], 13, portraits, .55)
        if hit:
            return dict(hit, samples=prior["samples"] + 1, seen=t)
    for center in owners:
        hit = _find(image, color, center, 70 if recent_cast else 32, portraits, .64 if recent_cast else .73)
        if hit:
            return dict(hit, samples=1, seen=t)
