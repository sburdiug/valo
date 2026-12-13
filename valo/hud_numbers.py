"""Calibrated OpenCV numeric recognition for the 1080p VCT HUD."""

import json
import re
from functools import cache
from pathlib import Path

import cv2
import numpy as np

DIGIT_TEMPLATES = Path("data/reference/hud_numeric_templates/digits")
SHIELD_TEMPLATES = Path("data/reference/hud_numeric_templates/shield")
ECONOMY_TEMPLATES = Path("data/reference/hud_numeric_templates/economy")


def spike_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return np.uint8(((hsv[:, :, 0] < 15) | (hsv[:, :, 0] > 150)) &
                    (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 90))*255


@cache
def spike_template():
    template = cv2.imread("data/reference/hud_spike/template.png", cv2.IMREAD_GRAYSCALE)
    if template is None or template.shape != (36, 78) or not np.any(template):
        raise ValueError("Missing or invalid calibrated HUD spike template")
    return template


def spike_present(image):
    # shortcut: the centered 1080p broadcast spike icon; recalibrate for other HUD layouts.
    template = spike_template()
    return image.shape == (36, 78, 3) and float(cv2.matchTemplate(
        spike_mask(image), template, cv2.TM_CCOEFF_NORMED)[0, 0]) >= .85


def health_text_present(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.uint8((hsv[:, :, 2] > 180) & (hsv[:, :, 1] < 80)) * 255
    _, _, components, _ = cv2.connectedComponentsWithStats(mask)
    # shortcut: glyph geometry for this 1080p HUD; recalibrate for a different font or resolution.
    glyphs = [c for x, y, w, h, c in components[1:] if 2 <= w <= 14 and 8 <= h <= 22 and y >= 2 and y+h <= 26 and c >= 12]
    return bool(1 <= len(glyphs) <= 3 and sum(glyphs) >= 20)



def parse_number(text, field):
    text = re.sub(r"\s+", "", text)
    if field == "round_timer":
        return text if re.fullmatch(r"[0-2]:[0-5]\d", text) else None
    money = field in ("credits", "spent_credits")
    limit = 9000 if money else 150 if field == "health" else 50 if field == "shield" else 99
    if re.fullmatch(r"\d{1,4}" if money else r"\d{1,3}", text) and (1 if field == "health" else 0) <= int(text) <= limit:
        return str(int(text))
    return None


def glyphs(image, family):
    if family == "credits":
        image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.uint8((hsv[:, :, 2] > 165) & (hsv[:, :, 1] < 100))*255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    clean = np.zeros_like(mask)
    boxes = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if family == "shield" and not (2 <= w <= 9 and 8 <= h <= 12 and 7 <= x <= 23 and y >= 8 and y+h <= 27):
            continue
        if family == "credits" and not (2 <= w <= 12 and 9 <= h <= 18):
            continue
        if area >= (2 if family == "timer" else 5) and h >= (2 if family == "timer" else 5) and h < image.shape[0]-1:
            clean[labels == index] = 255
            boxes.append((x, x+w))
    columns = np.any(clean, axis=0)
    edges = np.diff(np.pad(columns.astype(np.int8), (1, 1)))
    result = []
    spans = sorted(boxes) if family == "shield" else zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    for left, right in spans:
        strip = clean[:, left:right]
        rows = np.flatnonzero(np.any(strip, axis=1))
        crop = strip[rows[0]:rows[-1]+1]
        normalized = cv2.resize(crop, (16, 24), interpolation=cv2.INTER_AREA)
        normalized = cv2.copyMakeBorder(normalized, 2, 2, 2, 2, cv2.BORDER_CONSTANT)
        result.append((normalized, crop.shape[1]/crop.shape[0]))
    return result


def score_has_two_loops(pixels):
    height, width = pixels.shape
    _, _, stats, centers = cv2.connectedComponentsWithStats(np.uint8(pixels < 128), connectivity=4)
    holes = [cy for (x, y, w, h, area), (_, cy) in zip(stats[1:], centers[1:])
             if x > 0 and y > 0 and x+w < width and y+h < height and area >= 8]
    return len(holes) == 2 and min(holes) < height/2 < max(holes)


class AlignedTemplateBank:
    """Same-size TM_CCOEFF_NORMED scores with a penalty for differing aspect ratios."""

    def __init__(self, groups):
        self.names = [name for name, entries in groups.items() if entries]
        samples = [entry for name in self.names for entry in groups[name]]
        vectors = np.stack([pixels.ravel() for pixels, _ in samples]).astype(np.float32)
        vectors -= vectors.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(vectors, axis=1)
        self.vectors = vectors / np.maximum(norms[:, None], 1e-12)
        self.constant = norms == 0
        self.offsets = np.cumsum([0]+[len(groups[name]) for name in self.names[:-1]])
        self.log_ratios = np.log([ratio for _, ratio in samples])

    def scores(self, pixels, aspect):
        vector = pixels.ravel().astype(np.float32)
        vector -= vector.mean()
        vector /= max(np.linalg.norm(vector), 1e-12)
        correlations = np.einsum("ij,j->i", self.vectors, vector)
        correlations[self.constant] = 1  # OpenCV returns 1 for a constant template.
        values = np.maximum.reduceat(correlations - .15*abs(np.log(aspect)-self.log_ratios), self.offsets)
        return dict(zip(self.names, values.tolist()))


class NumericTemplates:
    def __init__(self, training=None):
        if training is None:
            rows = json.loads((DIGIT_TEMPLATES/"labels.json").read_text(encoding="utf-8"))["samples"]
            training = [(row, cv2.imread(str(DIGIT_TEMPLATES/row["file"]))) for row in rows if row["split"] == "train"]
            rows = json.loads((SHIELD_TEMPLATES/"labels.json").read_text(encoding="utf-8"))["samples"]
            training += [(row, cv2.imread(str(SHIELD_TEMPLATES/row["file"]))) for row in rows if row["split"] == "train"]
            rows = json.loads((ECONOMY_TEMPLATES/"numbers.json").read_text(encoding="utf-8"))["samples"]
            training += [(row, cv2.imread(str(ECONOMY_TEMPLATES/row["file"]))) for row in rows if row["split"] == "train"]
            if any(image is None for _, image in training):
                raise FileNotFoundError("Missing calibrated HUD digit training crop")
        self.templates = {family: {} for family in ("hp", "score", "timer", "shield", "credits")}
        self.skipped_training = []
        for row, image in training:
            if row["split"] != "train":
                raise ValueError("Test crops cannot be used to fit digit templates")
            if row["expected"] is None:
                continue
            parts = glyphs(image, row["family"])
            if len(parts) != len(row["expected"]):
                self.skipped_training.append(row["file"])
                continue
            for char, (pixels, aspect) in zip(row["expected"], parts):
                bank = self.templates[row["family"]].setdefault(char, [])
                if not any(np.array_equal(pixels, old) for old, _ in bank):
                    bank.append((pixels, aspect))
        self.fallback_chars = {}
        for family in ("score", "timer"):
            self.fallback_chars[family] = sorted(set("0123456789")-self.templates[family].keys())
            for char in self.fallback_chars[family]:
                self.templates[family][char] = self.templates["hp"].get(char, [])
        self.banks = {family: AlignedTemplateBank(bank) for family, bank in self.templates.items()
                      if any(bank.values())}

    def read(self, image, field):
        family = "credits" if field in ("credits", "spent_credits") else "hp" if field == "health" else "shield" if field == "shield" else "timer" if field == "round_timer" else "score"
        if field == "health" and not health_text_present(image):
            return None
        parts = glyphs(image, family)
        if not parts or len(parts) > (4 if family in ("timer", "credits") else 3):
            return None
        text = ""
        if family not in self.banks:
            return None
        for pixels, aspect in parts:
            scores = self.banks[family].scores(pixels, aspect)
            ranked = sorted(scores, key=scores.get, reverse=True)
            if len(ranked) < 2 or scores[ranked[0]] < (.85 if family == "shield" else .80):
                return None
            digit = ranked[0]
            if scores[digit]-scores[ranked[1]] < (.08 if family == "shield" else .03):
                contenders = set(ranked[:2])
                if family != "score" or contenders not in ({"6", "8"}, {"8", "9"}) or not score_has_two_loops(pixels):
                    return None
                digit = "8"
            text += digit
        return parse_number(text, field)
