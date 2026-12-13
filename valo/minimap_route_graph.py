"""Directed zone connections and outlines registered to the broadcast minimap."""
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np


ZONE_DIR = Path(__file__).resolve().parents[1] / "data/reference/minimap_tracking_zones"


@lru_cache(maxsize=8)
def terrain(name):
    if not name or not name.isalnum():
        return None
    links = ZONE_DIR / f"{name}.neighbors.json"
    if not links.is_file():
        return None
    atlas = cv2.imread(str(ZONE_DIR / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    if atlas is None:
        return None
    adjacent = json.loads(links.read_bytes())
    routes = np.eye(len(adjacent), dtype=bool)
    for i, targets in enumerate(adjacent):
        routes[i, targets] = True
    return atlas, routes


@lru_cache(maxsize=16)
def route_graph(map_name):
    if not isinstance(map_name, str) or not map_name.isalnum():
        return None
    names_path = ZONE_DIR / f"{map_name}.json"
    links_path = ZONE_DIR / f"{map_name}.neighbors.json"
    atlas_path = ZONE_DIR / f"{map_name}.png"
    if not all(path.is_file() for path in (names_path, links_path, atlas_path)):
        return None
    names = json.loads(names_path.read_bytes())
    links = json.loads(links_path.read_bytes())
    atlas = cv2.imread(str(atlas_path), cv2.IMREAD_UNCHANGED)
    if atlas is None or atlas.ndim != 2 or len(links) != len(names) or atlas.max() >= len(names):
        raise ValueError(f"{map_name}: route graph and zone raster disagree")
    zones = {}
    for index, name in enumerate(names):
        if not name:
            continue
        mask = np.uint8(atlas == index)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        outlines = [cv2.approxPolyDP(c, .7, True).reshape(-1, 2).tolist() for c in contours]
        zones[name] = {"adjacent": [names[i] for i in links[index]],
                       "outlines": [points for points in outlines if len(points) >= 3]}
    height, width = atlas.shape
    return {"size": [width, height], "zones": zones}
