"""Foreground evidence shared by all object classes on an aligned minimap."""
import cv2
import numpy as np

from valo.minimap_smoke import detect_smokes


def extract_signatures(crop, detector, foreground):
    """Return colour difference, candidate pixel mask and unclassified connected regions."""
    valid = detector.footprint
    difference = cv2.absdiff(crop, detector.reference)
    difference[~valid] = 0
    # A flat smoke interior can differ from the floor but have little local texture.
    # Estimate the broadcast colour offset on the interior, away from calibrated strokes.
    delta = crop.astype(np.int16) - detector.reference
    floor = valid & ~detector.broadcast.artwork & (detector.static_edges == 0)
    sample = delta[::4, ::4][floor[::4, ::4]]
    offset = np.median(sample, axis=0).astype(np.int16) if sample.size else 0
    amplitude = np.max(np.abs(delta - offset), axis=2)
    # Anchor faint or boundary pixels to a stronger interior change or a sharp local feature.
    strong = ((foreground != 0) | (floor & (amplitude >= 30))) & valid
    weak = ((foreground != 0) | (valid & (amplitude >= 14)))
    weak = detector.broadcast.clean(crop, weak.astype(np.uint8)) != 0
    strong &= weak
    mask, regions = _regions(strong, weak)
    return difference, mask, regions


def crop_signatures(crop, footprint, static_edges):
    """Return two candidate masks from one crop, with and without a static artwork veto."""
    sample = crop[::4, ::4][footprint[::4, ::4]]
    if not sample.size:
        empty = np.zeros(crop.shape[:2], np.uint8)
        return (empty, []), (empty.copy(), [])
    bounded = crop.copy()
    bounded[~footprint] = np.median(sample, axis=0).astype(np.uint8)
    background = cv2.medianBlur(bounded, 31)
    contrast = cv2.absdiff(bounded, background).max(axis=2)
    strong = footprint & (contrast >= 30)
    weak = footprint & (contrast >= 14)
    plain = _regions(strong, weak)
    # A coloured ridge across a known wall can still be a player rim or an ability.
    ycc = cv2.cvtColor(bounded, cv2.COLOR_BGR2YCrCb)
    local = cv2.absdiff(ycc, cv2.medianBlur(ycc, 7))
    strong &= ~static_edges | (cv2.max(local[:, :, 1], local[:, :, 2]) >= 15)
    return plain, _regions(strong, weak)


def _regions(strong, weak):
    near = cv2.dilate(strong.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    support = (weak & (near != 0)).astype(np.uint8)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(support)
    anchors = np.bincount(labels[strong], minlength=len(stats))
    accepted = (stats[:, cv2.CC_STAT_AREA] >= 7) & (anchors >= 3)
    accepted[0] = False
    regions = []
    for i in np.flatnonzero(accepted):
        x, y, width, height, area = map(int, stats[i])
        regions.append({"bbox": [x, y, width, height], "center": centers[i].round(1).tolist(),
                        "pixels": area})
    return accepted[labels].astype(np.uint8) * 255, regions


def save_signatures(directory, stem, crop, detector, zone):
    """Keep the original crop, aligned inputs, measurements and mask for later classification."""
    difference, mask, regions = extract_signatures(crop, detector, detector.foreground(crop))
    (plain, plain_regions), (direct, direct_regions) = crop_signatures(
        crop, detector.footprint, detector.broadcast.artwork | (detector.static_edges != 0))
    paths = {}
    for key, name, pixels in (
        ("reference", f"reference_{detector.map_name}", detector.reference),
        ("footprint", f"footprint_{detector.map_name}", detector.footprint.astype(np.uint8) * 255),
        ("crop", f"crop_{stem}", crop), ("difference", f"raw_{stem}", difference),
        ("mask", f"signature_{stem}", mask),
        ("crop_only_mask", f"crop_only_{stem}", plain),
        ("crop_static_mask", f"crop_static_{stem}", direct),
    ):
        path = directory / (name + ".png")
        if key not in ("reference", "footprint") or not path.exists():
            if not cv2.imwrite(str(path), pixels):
                raise OSError(f"Cannot save minimap evidence at {path}")
        paths[key] = (directory.name + "/" + path.name)
    bounded = detector.reference.copy()
    cv2.copyTo(crop, detector.footprint.astype(np.uint8), bounded)
    smokes = [dict(s, zone=zone(s["center"])) for s in detect_smokes(bounded, detector.reference)
              if detector.footprint[s["center"][1], s["center"][0]]]
    return {"images": paths, "regions": regions, "crop_only_regions": plain_regions,
            "crop_static_regions": direct_regions, "smoke_candidates": smokes}, (plain, direct, mask)
