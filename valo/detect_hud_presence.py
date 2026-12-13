"""Classify standard-layout frames by the presence of ten player HUD cards.

Example:
  python -m valo.detect_hud_presence data/hud_samples/live_hud_04m44s000ms.png \
      data/hud_samples --output data/labels/hud_presence_scores.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def card_rois(layout: dict) -> list[dict[str, int]]:
    return layout["regions"]["left_team_players"] + layout["regions"]["right_team_players"]


def pre_round_card_rois(layout: dict) -> list[dict[str, int]]:
    return layout["regions"]["pre_round_left_players"] + layout["regions"]["pre_round_right_players"]


def edge_crop(image, roi: dict[str, int]):
    return cv2.Canny(gray_crop(image, roi), 80, 160)


def gray_crop(image, roi: dict[str, int]):
    crop = image[roi["y"] : roi["y"] + roi["height"], roi["x"] : roi["x"] + roi["width"]]
    if crop.shape[:2] != (roi["height"], roi["width"]):
        raise ValueError(f"ROI is outside image: {roi}")
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)


@dataclass
class CardTemplates:
    images: list[np.ndarray]
    masks: list[np.ndarray | None]

    def __post_init__(self):
        # With a white template on every selected pixel, masked CCORR_NORMED
        # on Canny edges is exactly sqrt(matching edges / selected pixels).
        self.white_pixels = []
        for image, mask in zip(self.images, self.masks):
            ids = np.flatnonzero(mask) if mask is not None and mask.dtype == np.uint8 else None
            if ids is not None and (not len(ids) or not np.all(image.ravel()[ids] == 255)):
                ids = None
            self.white_pixels.append(ids)


def score_cards(image, rois: list[dict[str, int]], templates: CardTemplates | list[np.ndarray]) -> list[float]:
    if isinstance(templates, list):
        templates = CardTemplates(templates, [None] * len(templates))
    if len(rois) != len(templates.images):
        raise ValueError("card ROIs and templates must have the same length")
    scores = []
    for roi, template, mask, ids in zip(rois, templates.images, templates.masks, templates.white_pixels):
        crop = edge_crop(image, roi)
        if ids is not None and template.shape == crop.shape:
            scores.append(float(np.sqrt(np.count_nonzero(crop.ravel()[ids]) / len(ids))))
            continue
        method = cv2.TM_CCORR_NORMED if mask is not None else cv2.TM_CCOEFF_NORMED
        score = float(cv2.matchTemplate(crop, template, method, mask=mask)[0, 0] if mask is not None else cv2.matchTemplate(crop, template, method)[0, 0])
        scores.append(score if np.isfinite(score) else 0.0)
    return scores


def load_card_templates(reference: Path, rois: list[dict[str, int]]):
    if reference.is_dir():
        side_paths = [reference / "left.png", reference / "right.png"]
        side_masks = [reference / "left_mask.png", reference / "right_mask.png"]
        if all(path.is_file() for path in side_paths + side_masks):
            images = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in side_paths]
            masks = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in side_masks]
            if any(image is None for image in images + masks):
                raise RuntimeError(f"cannot read side card templates in {reference}")
            half = len(rois) // 2
            return CardTemplates([images[0]] * half + [images[1]] * (len(rois) - half), [masks[0]] * half + [masks[1]] * (len(rois) - half))
        paths = sorted(reference.glob("card_*.png"))
        if len(paths) != len(rois):
            raise ValueError(f"expected {len(rois)} card templates in {reference}, found {len(paths)}")
        templates = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths]
        if any(template is None for template in templates):
            raise RuntimeError(f"cannot read a card template in {reference}")
        return CardTemplates(templates, [None] * len(templates))
    image = cv2.imread(str(reference))
    if image is None:
        raise FileNotFoundError(reference)
    return CardTemplates([edge_crop(image, roi) for roi in rois], [None] * len(rois))


def is_live_hud(cards_present: int, minimum_cards: int = 8) -> bool:
    return cards_present >= minimum_cards


def structure_score(image, rois: list[dict[str, int]], templates) -> float:
    scores = score_cards(image, rois, templates)
    return sum(scores) / len(scores)


def is_one_v_one_clutch(cards_present: int, score: float, maximum_cards: int, minimum_score: float) -> bool:
    return cards_present <= maximum_cards and score >= minimum_score


def is_one_v_one_cards(scores: list[float], threshold: float) -> bool:
    matches = [score >= threshold for score in scores]
    half = len(matches) // 2
    return sum(matches) == 2 and any(matches[:half]) and any(matches[half:])


def images_from(paths: list[Path]) -> list[Path]:
    return sorted(image for path in paths for image in (path.glob("*.png") if path.is_dir() else [path]))


def main() -> None:
    from valo.timeout_hud import TIMEOUT_MODES, load_timeout_templates, timeout_scores

    parser = argparse.ArgumentParser(description="Detect ten player-card footprints with OpenCV edge templates.")
    parser.add_argument("reference", type=Path, help="live frame or directory of card_*.png templates")
    parser.add_argument("inputs", type=Path, nargs="+", help="PNG frames or directories of PNG frames")
    parser.add_argument("--layout", type=Path, default=Path("config/hud_layout_vct_pacific_1080p.json"))
    parser.add_argument("--threshold", type=float, help="override layout card threshold (fallback: 0.20)")
    parser.add_argument("--output", type=Path, default=Path("data/labels/hud_presence_scores.csv"))
    args = parser.parse_args()

    layout = json.loads(args.layout.read_text(encoding="utf-8"))
    if args.threshold is None:
        args.threshold = float(layout.get("hud_card_threshold", .20))
    timeout_gate = layout.get("timeout_gate")
    timeout_templates = load_timeout_templates(Path(timeout_gate["templates"])) if timeout_gate else None
    rois = card_rois(layout)
    minimum_cards = int(layout["live_game_gate"]["minimum_cards"])
    if len(rois) != 10:
        raise ValueError("layout must contain five left and five right player cards")
    templates = load_card_templates(args.reference, rois)
    images = images_from(args.inputs)
    if not images:
        raise FileNotFoundError("no PNG input frames")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "label", "cards_present", "classification", *[f"card_{i}_score" for i in range(1, 11)]])
        for path in images:
            image = cv2.imread(str(path))
            if image is None:
                raise RuntimeError(f"cannot read {path}")
            scores = score_cards(image, rois, templates)
            present = sum(score >= args.threshold for score in scores)
            classification = "live_hud" if is_live_hud(present, minimum_cards) else "invalid_hud"
            if timeout_templates is not None:
                matches = [(score, mode) for score, mode in zip(timeout_scores(image, timeout_templates), TIMEOUT_MODES) if score >= timeout_gate["thresholds"][mode]]
                if matches:
                    classification = max(matches)[1]
            label = path.stem.rsplit("_", 1)[0]
            writer.writerow([path.name, label, present, classification, *[f"{score:.3f}" for score in scores]])
            print(f"{path.name}: {present}/10 -> {classification}")


if __name__ == "__main__":
    main()
