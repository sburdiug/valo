"""Hypothetical minimap walks at one VOD instant. No changes to player identities or observations."""
from math import dist, isfinite
from pathlib import Path

import cv2
import numpy as np

from valo.minimap_overlap import walking_distance
from valo.minimap_passage import smoke_mask
from valo.minimap_smoke import box_supports


def obstacles(name, atlas):
    # Zone polygons can have raster seams across an open doorway. Use the PNG for sight.
    if not name or not name.isalnum():
        raise ValueError("Invalid map name")
    path = Path(__file__).resolve().parents[1] / "data/reference/map_png/aligned" / f"{name}.png"
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.is_file() else None
    if image is None or image.shape != (*atlas.shape, 4):
        raise ValueError("A calibrated transparent map is required to estimate sight lines")
    solid = np.uint8(image[:, :, 3] < 128)
    for box in box_supports(name, atlas.shape):
        cv2.fillConvexPoly(solid, np.rint(box).astype(np.int32), 1)
    return solid.astype(bool)


def open_lines(solid, starts, ends):
    """Check independent 2D segments against walls, boxes and unrelated smoke."""
    starts, ends = np.broadcast_arrays(starts, ends)
    height, width = solid.shape
    clear = np.zeros(len(starts), bool)
    for i in range(0, len(starts), 512):
        a, b = starts[i:i+512], ends[i:i+512]
        n = max(2, int(np.ceil(2*np.abs(a-b).max()))+1)
        x, y = np.rint(np.linspace(a, b, n)).astype(int).T
        clear[i:i+len(a)] = ~((x < 0) | (x >= width) | (y < 0) | (y >= height)
                               | solid[y.clip(0, height-1), x.clip(0, width-1)]).any(axis=1)
    return clear


def other_smoke(shape, circles, target):
    return smoke_mask(shape, [(c.center, c.radius) for c in circles if c != target])


def exposure_zones(solid, circles, observers):
    """Possible sight *beyond* a raised smoke. No inference about actual aim, height or damage."""
    zones = {}
    yy, xx = np.ogrid[:solid.shape[0], :solid.shape[1]]
    for smoke in circles:
        if smoke.kind != "one_way_candidate" or not observers:
            continue
        blocked = solid | other_smoke(solid.shape, circles, smoke)
        cx, cy = smoke.center
        r2 = smoke.radius**2
        outside = ~blocked & ((xx-cx)**2+(yy-cy)**2 > r2)
        for label, (x, y) in observers.items():
            if not (0 <= y < solid.shape[0] and 0 <= x < solid.shape[1]) or blocked[y, x]:
                continue
            u, v = cx-x, cy-y
            if u*u+v*v <= r2:
                continue
            dx, dy = xx-x, yy-y
            length2 = dx*dx + dy*dy
            dot = dx*u + dy*v
            # The closest point on the ray must lie between observer and endpoint.
            through = (dot > 0) & (dot < length2) & ((dx*v-dy*u)**2 < r2*length2)
            points = np.argwhere(outside & through)[:, ::-1]
            seen = points[open_lines(blocked, (x, y), points)]
            if len(seen):
                zones.setdefault(label, np.zeros_like(solid))[seen[:, 1], seen[:, 0]] = True
    return zones


def rim_targets(blocked, smoke, points):
    """Nearest visible portion of the near arc, or NaN if all tested directions are hidden."""
    delta = points - np.asarray(smoke.center)
    distance = np.linalg.norm(delta, axis=1)
    targets = np.full(points.shape, np.nan)
    for angle in (0, 25, -25, 50, -50, 65, -65):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        ids = np.flatnonzero(np.isnan(targets[:, 0]) & (distance*c > smoke.radius))
        if not len(ids):
            break
        rim = smoke.center + (delta[ids] @ [[c, s], [-s, c]]) * (smoke.radius/distance[ids, None])
        ok = open_lines(blocked, points[ids], rim)
        targets[ids[ok]] = rim[ok]
    return targets


def gap(path, smoke):
    """Minimum edge clearance, including the interior of diagonal steps."""
    p = np.asarray(path, float)
    if len(p) == 1:
        return dist(p[0], smoke.center)-smoke.radius
    delta = np.diff(p, axis=0)
    rel = smoke.center-p[:-1]
    t = ((rel*delta).sum(axis=1) / np.maximum((delta**2).sum(axis=1), 1e-12)).clip(0, 1)
    return float(np.linalg.norm(rel-t[:, None]*delta, axis=1).min())-smoke.radius


def smooth_walk(path, floor, routes, danger):
    """Round raster turns only when the new walk still respects every directed transition."""
    raw = np.asarray(path, float)
    rounded = raw.copy()
    for _ in range(24):
        rounded[1:-1] = (rounded[:-2] + 2*rounded[1:-1] + rounded[2:]) / 4
    # Keep both endpoints. Check each pixel change on the interpolated segments.
    samples = np.linspace(rounded[:-1], rounded[1:], 5, axis=1).reshape(-1, 2)
    last = tuple(path[0])
    for point in np.rint(samples).astype(int).tolist():
        here = tuple(point)
        if here == last:
            continue
        if walking_distance(floor, routes, last, here, dist(last, here)+1e-8) is None:
            return raw
        last = here
    if not any(danger[y, x] for x, y in path):
        x, y = np.rint(samples).astype(int).T
        if danger[y, x].any():
            return raw
    return rounded


def smoke_detour(atlas, routes, origin, destination, circles, solid, *, clearance=.8, zones=None):
    """Plan a walk outside all disks. Clearance is a preferred fraction of each smoke radius."""
    if not circles or not isfinite(clearance) or clearance <= 0:
        raise ValueError("A smoke and a positive finite clearance are required")
    if any(not isfinite(c.radius) or c.radius <= 0 for c in circles):
        raise ValueError("Invalid smoke radius")
    focus = min(circles, key=lambda c: gap([origin, destination], c))
    yy, xx = np.ogrid[:atlas.shape[0], :atlas.shape[1]]
    floor = atlas.copy()
    floor[solid] = 0
    penalty = np.zeros(atlas.shape)
    for disk in circles:
        d = np.hypot(xx-disk.center[0], yy-disk.center[1]) / disk.radius - 1
        floor[d < .15] = 0
        # A soft shoulder lets a fixed endpoint approach the smoke in a narrow corridor.
        np.maximum(penalty, 10*np.maximum(0, 1-d/clearance)**2, out=penalty)
    blind = solid | other_smoke(atlas.shape, circles, focus)
    near = np.hypot(xx-focus.center[0], yy-focus.center[1]) <= 3.5*focus.radius
    cells = np.argwhere(near & (floor > 0))[:, ::-1]
    hidden = cells[np.isnan(rim_targets(blind, focus, cells)[:, 0])]
    penalty[hidden[:, 1], hidden[:, 0]] += 1
    danger = np.zeros(atlas.shape, bool)
    for region in (zones or {}).values():
        danger |= region
    penalty[danger] += 2
    path = []
    cost = walking_distance(floor, routes, origin, destination, float("inf"), extra_cost=penalty, path=path)
    if cost is None:
        return None
    walk = smooth_walk(path, floor, routes, danger)
    if any(gap(walk, disk) < .15*disk.radius for disk in circles):
        walk = np.asarray(path, float)
    face = rim_targets(blind, focus, walk)
    x, y = np.rint(walk).astype(int).T
    lengths = np.linalg.norm(np.diff(walk, axis=0), axis=1)
    weights = np.zeros(len(walk))
    weights[1:] += lengths / 2
    weights[:-1] += lengths / 2
    watchers = [[] for _ in walk]
    angles = []
    for name, mask in (zones or {}).items():
        hits = np.flatnonzero(mask[y, x])
        if not len(hits):
            continue
        angles.append(dict(name=name, first=int(hits[0]), length_px=float(weights[hits].sum())))
        for i in hits:
            watchers[i].append(name)
    counts = np.array(list(map(len, watchers)))
    return dict(path=walk.tolist(), focus=focus.center, radius=focus.radius,
                gap_px=min(gap(walk, disk) for disk in circles),
                watchers=watchers, angles=sorted(angles, key=lambda a: a["first"]),
                length_px=float(lengths.sum()), exposed=(counts > 0).tolist(),
                exposed_px=float(weights[counts > 0].sum()), shared_px=float(weights[counts > 1].sum()),
                face=[None if np.isnan(v[0]) else v.tolist() for v in face])
