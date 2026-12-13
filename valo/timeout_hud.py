"""Stable lower-panel templates for the two reviewed timeout modes."""

from pathlib import Path

import cv2
import numpy as np

from valo.detect_hud_presence import edge_crop


TIMEOUT_MODES = ("timeout_hud", "timeout_hud_alt")
TIMEOUT_ROI = {"x": 0, "y": 730, "width": 1920, "height": 330}


def timeout_scores(frame, templates: list[np.ndarray]) -> list[float]:
    edges = edge_crop(frame, TIMEOUT_ROI).ravel()
    # Every masked template pixel is 255: CCORR_NORMED = sqrt(matches / pixels).
    return [float(np.sqrt(np.count_nonzero(edges[indices]) / len(indices))) for indices in templates]


def load_timeout_templates(directory: Path) -> list[np.ndarray]:
    images = [cv2.imread(str(directory / f"{mode}.png"), 0) for mode in TIMEOUT_MODES]
    masks = [cv2.imread(str(directory / f"{mode}_mask.png"), 0) for mode in TIMEOUT_MODES]
    if any(image is None for image in images + masks):
        raise RuntimeError(f"cannot read timeout templates in {directory}")
    indices = []
    for mode, image, mask in zip(TIMEOUT_MODES, images, masks):
        if image.shape != (TIMEOUT_ROI["height"], TIMEOUT_ROI["width"]) or mask.shape != image.shape:
            raise ValueError(f"invalid timeout template dimensions: {mode}")
        selected = np.flatnonzero(mask)
        if not len(selected) or not np.all(image.ravel()[selected] == 255):
            raise ValueError(f"timeout mask must select only white edge pixels: {mode}")
        indices.append(selected)
    return indices
