"""Classify one VOD frame and expose its valid minimap crop, if any."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from valo.detect_hud_presence import card_rois, edge_crop, is_live_hud, is_one_v_one_cards, load_card_templates, pre_round_card_rois, score_cards, structure_score
from valo.map_identifier import MapIdentifier
from valo.timeout_hud import TIMEOUT_MODES, load_timeout_templates, timeout_scores


PHASE_BY_MODE = {
    "timeout_hud": "NON_GAME",
    "timeout_hud_alt": "NON_GAME",
    "invalid_hud": "NON_GAME",
    "pre_round_hud": "PREROUND",
    "live_hud": "ACTIVE_ROUND",
    "1v1clutch_hud": "ACTIVE_ROUND",
    "round_win": "POST_ROUND",
}


@dataclass
class Observation:
    mode: str
    phase: str
    cards_present: int
    timestamp_s: float
    round_win_score: float
    round_end_type: str = ""
    pre_round_cards_present: int = 0
    clutch_structure_score: float = 0.0
    map_score: float = 0.0
    minimap_roi: tuple[int, int, int, int] | None = None
    map_candidate: str = "unknown"
    map_name: str = "unknown"
    map_top_score: float = 0.0
    map_margin: float = 0.0
    timeout_score: float = 0.0
    visible_slots: tuple[int, ...] | None = None


def word_score(frame, search_roi, template) -> float:
    return mask_score(round_text_mask(frame, search_roi), template)


def mask_score(search, template) -> float:
    return float(cv2.minMaxLoc(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))[1])


def round_text_mask(frame, roi):
    x,y,w,h=(roi[k] for k in ('x','y','width','height'))
    crop=frame[y:y+h,x:x+w]
    if min(x,y)<0 or crop.shape!=(h,w,3):
        raise ValueError(f'Round banner ROI outside frame: {roi}')
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    return np.uint8((hsv[:,:,2]>180)&(hsv[:,:,1]<100))*255


def load_round_end_templates(layout):
    templates=[]
    for variant in layout['round_end_templates']:
        reference=cv2.imread(variant['reference'])
        if reference is None:
            raise RuntimeError(f"cannot read round-end reference: {variant['reference']}")
        mask=round_text_mask(reference,variant['roi'])
        # Match the word, excluding changing sponsor logos and banner backgrounds.
        active=np.r_[False,(mask>0).sum(1)>15,False].astype(int)
        starts,ends=np.flatnonzero(np.diff(active)==1),np.flatnonzero(np.diff(active)==-1)
        if not len(starts):
            raise ValueError(f"No round-end word in reference: {variant['reference']}")
        a,b=max(zip(starts,ends),key=lambda band:band[1]-band[0])
        mask=mask[a:b]
        x,y,w,h=cv2.boundingRect(mask)
        templates.append((variant['name'],mask[y:y+h,x:x+w]))
    return templates


def minimap_score(image, template) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if template.shape != gray.shape:
        raise ValueError(f"template must be {gray.shape[1]}x{gray.shape[0]}, got {template.shape[1]}x{template.shape[0]}")
    return float(cv2.matchTemplate(cv2.Canny(gray, 80, 160), cv2.Canny(template, 80, 160), cv2.TM_CCOEFF_NORMED)[0, 0])


class HUDGate:
    def __init__(self, layout_path: Path, hud_threshold: float | None = None, pre_round_threshold: float = 0.16, round_win_threshold: float = 0.72) -> None:
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        references = layout["references"]
        timeout_gate = layout.get("timeout_gate")
        self.timeout_templates = load_timeout_templates(Path(timeout_gate["templates"])) if timeout_gate else None
        self.timeout_thresholds = timeout_gate["thresholds"] if timeout_gate else {}
        self.rois = card_rois(layout)
        self.minimum_cards = int(layout["live_game_gate"]["minimum_cards"])
        self.clutch_card_threshold = float(layout["one_v_one_clutch_gate"]["card_threshold"])
        self.clutch_structure_threshold = float(layout['one_v_one_clutch_gate']['structure_threshold'])
        self.clutch_rois = layout['one_v_one_clutch_gate']['structure_rois']
        self.clutch_templates = load_card_templates(Path(references['one_v_one_clutch_templates']), self.clutch_rois)
        self.hud_templates = load_card_templates(Path(references.get("hud_card_templates", references["hud"])), self.rois)
        pre_round_reference = cv2.imread(references["pre_round_hud"])
        reference_path = Path(references["minimap"])
        self.map_template = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE) if reference_path.is_file() else None
        if reference_path.is_file() and self.map_template is None:
            raise RuntimeError(f"cannot read minimap diagnostic reference: {reference_path}")
        if pre_round_reference is None:
            raise RuntimeError("cannot read a HUD reference image")
        self.map_identifier = MapIdentifier(Path(references["map_identifier"]))
        self.pre_round_rois = pre_round_card_rois(layout)
        self.pre_round_templates = [edge_crop(pre_round_reference, roi) for roi in self.pre_round_rois]
        self.round_end_search = layout["round_end_search"]
        self.round_end_templates = load_round_end_templates(layout)
        region = layout["regions"]["minimap"]
        self.standard_minimap_roi = region["x"], region["y"], region["width"], region["height"]
        self.hud_threshold = hud_threshold if hud_threshold is not None else float(layout.get("hud_card_threshold", 0.20))
        self.pre_round_threshold = pre_round_threshold
        self.round_win_threshold = round_win_threshold

    def observe(self, frame, timestamp_s: float) -> Observation:
        search = round_text_mask(frame, self.round_end_search)
        round_end_type, round_win_score = max(((name, mask_score(search, template)) for name, template in self.round_end_templates), key=lambda item: item[1])
        if round_win_score >= self.round_win_threshold:
            scores = score_cards(frame, self.rois, self.hud_templates)
            visible = tuple(i for i, score in enumerate(scores) if score >= self.hud_threshold)
            return Observation("round_win", PHASE_BY_MODE["round_win"], len(visible), timestamp_s, round_win_score, round_end_type,
                               minimap_roi=self.standard_minimap_roi if len(visible) >= self.minimum_cards else None,
                               visible_slots=visible, clutch_structure_score=structure_score(frame,self.clutch_rois,self.clutch_templates))
        if self.timeout_templates is not None:
            matches = [(score, mode) for score, mode in zip(timeout_scores(frame, self.timeout_templates), TIMEOUT_MODES) if score >= self.timeout_thresholds[mode]]
            if matches:
                score, mode = max(matches)
                return Observation(mode, PHASE_BY_MODE[mode], 0, timestamp_s, round_win_score, round_end_type, timeout_score=score)
        card_scores = score_cards(frame, self.rois, self.hud_templates)
        cards_present = sum(score >= self.hud_threshold for score in card_scores)
        pre_round_present = sum(score >= self.pre_round_threshold for score in score_cards(frame, self.pre_round_rois, self.pre_round_templates))
        if pre_round_present == 10:
            return Observation("pre_round_hud", PHASE_BY_MODE["pre_round_hud"], cards_present, timestamp_s, round_win_score, round_end_type, pre_round_present)
        clutch = structure_score(frame,self.clutch_rois,self.clutch_templates)
        if is_one_v_one_cards(card_scores, self.clutch_card_threshold) or clutch>=self.clutch_structure_threshold:
            return self._with_map(frame, Observation("1v1clutch_hud", PHASE_BY_MODE["1v1clutch_hud"], cards_present, timestamp_s, round_win_score, round_end_type, minimap_roi=self.standard_minimap_roi,clutch_structure_score=clutch))
        if is_live_hud(cards_present, self.minimum_cards):
            x, y, width, height = self.standard_minimap_roi
            # Legacy single-map similarity is diagnostic; map identity uses the multi-map identifier.
            score = minimap_score(frame[y : y + height, x : x + width], self.map_template) if self.map_template is not None else 0.0
            return self._with_map(frame, Observation("live_hud", PHASE_BY_MODE["live_hud"], cards_present, timestamp_s, round_win_score, round_end_type, map_score=score, minimap_roi=self.standard_minimap_roi))
        return Observation("invalid_hud", PHASE_BY_MODE["invalid_hud"], cards_present, timestamp_s, round_win_score, round_end_type, pre_round_present)

    def _with_map(self, frame, observation: Observation) -> Observation:
        prediction = self.map_identifier.predict(self.minimap(frame, observation))
        observation.map_candidate = prediction.label
        observation.map_top_score = prediction.top_score
        observation.map_margin = prediction.margin
        return observation

    @staticmethod
    def minimap(frame, observation: Observation):
        if observation.minimap_roi is None:
            return None
        x, y, width, height = observation.minimap_roi
        return frame[y : y + height, x : x + width]
