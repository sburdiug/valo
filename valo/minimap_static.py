"""Exclude calibrated broadcast artwork while retaining objects drawn over it."""
from pathlib import Path

import cv2
import numpy as np


# Centers of the A/B/C glyphs in each broadcast edge template, in crop pixels.
SITE_CENTERS = {
    "abyss": [(57,146), (367,146)], "ascent": [(72,93), (322,120)],
    "bind": [(105,97), (274,115)], "corrode": [(90,151), (310,149)],
    "haven": [(70,134), (194,132), (336,136)],
    "lotus": [(54,173), (176,165), (329,112)], "split": [(74,121), (349,106)],
    "summit": [(50,114), (343,175)], "sunset": [(38,152), (315,142)],
}


class BroadcastOverlay:
    def __init__(self, map_name, png):
        path = Path("data/reference/map_identifier") / f"{map_name}.png"
        edges = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if edges is None or edges.shape != png.shape[:2]:
            raise ValueError(f"Missing or incompatible broadcast edges: {path}")
        self.artwork = cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0
        alpha = np.uint8(png[:, :, 3] >= 128)
        self.teleport_lines = None
        if map_name == "bind":
            # The teal links drawn on Bind can look like much longer Viper walls.
            links = alpha & (cv2.subtract(png[:, :, 1], png[:, :, 2]) >= 50)
            self.teleport_lines = cv2.dilate(links, np.ones((5, 5), np.uint8)) > 0
        boundary = cv2.morphologyEx(alpha, cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
        self.artwork |= boundary != 0
        self.glyphs = []
        for x,y in SITE_CENTERS[map_name]:
            roi = (slice(y-10,y+11), slice(x-9,x+10))
            stroke_edges = edges[roi]
            artwork = cv2.dilate(stroke_edges, np.ones((5, 5), np.uint8)) > 0
            self.glyphs.append((roi, stroke_edges, artwork))

    def clean(self, image, changed):
        # Broadcast outlines are almost achromatic relative to the adjacent floor.
        # Local colour contrast protects team rings and long coloured effects.
        ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        local = cv2.absdiff(ycc, cv2.medianBlur(ycc, 5))
        chroma = cv2.max(local[:, :, 1], local[:, :, 2])
        saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
        keep_colour = (chroma >= 13) | (saturation >= 80)
        changed[self.artwork & ~keep_colour] = 0
        for roi, template, artwork in self.glyphs:
            patch = ycc[roi]
            drawn = cv2.Canny(patch[:, :, 0], 28, 62)
            nearby = cv2.dilate(drawn, np.ones((3,3), np.uint8))
            # Suppress a letter only when its strokes are visible in this frame.
            if cv2.mean(nearby, mask=template)[0] >= 165:
                # The letter and the tinted site floor share chroma, even on vivid broadcasts.
                tint = np.median(patch[:, :, 1:], axis=(0, 1))
                local_colour = np.abs(patch[:, :, 1:]-tint).max(axis=2)
                changed[roi][artwork & (local_colour < 16)] = 0
        return changed
