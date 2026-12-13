"""Split accepted HUD frames into ten calibrated player cards."""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from valo.detect_hud_presence import card_rois, pre_round_card_rois, load_card_templates, structure_score
from valo.hud_recognition import HUDRecognizer
from valo.hud_abilities import DEFAULT_CATALOG
from valo.hud_equipment import DEFAULT_WEAPONS
from valo.hud_killfeed import KillfeedReader


@lru_cache(maxsize=1)
def _carrier_card_template():
    # The source broadcast identifies the marked player in its planting banner.
    path = Path("data/reference/hud_spike/carrier_card_1080p.png")
    template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if template is None or template.shape != (23, 23):
        raise ValueError(f"Missing or incompatible carrier template: {path}")
    return template


def spike_carrier_player_id(frame, hud):
    """Read the unique side-card Spike badge from this frame and its recognized HUD."""
    if not hud:
        return None
    tracking = hud.get("tracking") or {}
    players = hud.get("players", [])
    if (frame is None or frame.shape != (1080, 1920, 3) or frame.dtype != np.uint8
            or hud.get("mode") != "live_hud" or hud.get("status") != "segmented"
            or hud.get("recognition_status") != "recognized" or not hud.get("recognition_applied")
            or tracking.get("identity_suspended") or tracking.get("locating_teams")
            or (hud.get("round_clock") or {}).get("spike_planted")
            or (hud.get("scoreboard") or {}).get("spike_detected") or len(players) != 10):
        return None

    match = None
    for player in players:
        roi = player.get("roi_frame_xywh")
        side = player.get("side")
        if (side not in ("left", "right") or not roi or len(roi) != 4 or tuple(roi[2:]) != (313, 93)
                or not 8 <= roi[1] <= 1035):
            return None
        y = roi[1]
        # The badge straddles the card's outer border, outside the saved portrait crop.
        strip = frame[y-8:y+45, :47] if side == "left" else frame[y-8:y+45, -47:][:, ::-1]
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        score = cv2.matchTemplate(gray, _carrier_card_template(), cv2.TM_CCOEFF_NORMED)
        if score.max() >= .83:
            if match is not None:
                return None
            match = player

    if match is None:
        return None
    fixed = match.get("confirmed") or {}
    player_id = fixed.get("player_id")
    if (not player_id or fixed.get("identity_status") != "confirmed"
            or match.get("agent") != fixed.get("agent") or not fixed.get("agent")
            or match.get("state") != "alive" or fixed.get("state") != "alive"
            or not match.get("health_text_present")
            or sum((p.get("confirmed") or {}).get("player_id") == player_id for p in players) != 1):
        return None
    return player_id


def _red_or_teal(pixels, minimum_pixels):
    difference = pixels[..., 2].astype(np.int16) - pixels[..., 1]
    red = np.count_nonzero(difference > 55)
    teal = np.count_nonzero(difference < -55)
    if max(red, teal) < minimum_pixels or max(red, teal) < 3 * min(red, teal):
        return None
    return 'red' if red > teal else 'teal'


def _buy_side_color(frame, side, boxes):
    # Each buy-table name has a muted team tint next to the portrait.
    votes = []
    for x, y, width, height in boxes:
        start = x + (width - 310 if side == 'left' else 270)
        band = frame[y+5:y+height-5, start:start+40]
        if not band.size:
            continue
        delta = np.median(band[:, :, 2].astype(np.int16) - band[:, :, 1])
        if abs(delta) >= 16:
            votes.append('red' if delta > 0 else 'teal')
    return votes[0] if len(votes) >= 3 and len(set(votes)) == 1 else None


def hud_side_colors(frame, hud):
    tracking = hud.get('tracking') or {}
    if (frame.shape[:2] != (1080, 1920) or hud.get('mode') not in ('live_hud', 'pre_round_hud')
            or hud.get('status') != 'segmented' or hud.get('recognition_status') != 'recognized'
            or tracking.get('identity_suspended') or tracking.get('locating_teams')):
        return {}
    colors = {}
    for side in ('left', 'right'):
        boxes = [p['roi_frame_xywh'] for p in hud['players'] if p['side'] == side]
        if hud['mode'] == 'pre_round_hud':
            colors[side] = _buy_side_color(frame, side, boxes)
        else:
            strips = [frame[y+32:y+46, x+45:x+width-33].reshape(-1, 3) for x, y, width, _ in boxes]
            colors[side] = _red_or_teal(np.concatenate(strips, axis=0), 600) if strips else None
    return colors if set(colors.values()) == {'red', 'teal'} else {}


class HUDAnalyzer:
    def __init__(self, layout_path: Path, recognize=False, agent_catalog=DEFAULT_CATALOG, weapon_catalog=DEFAULT_WEAPONS):
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        self.frame_shape = (layout["frame"]["height"], layout["frame"]["width"])
        self.rois = {"live_hud": card_rois(layout), "pre_round_hud": pre_round_card_rois(layout)}
        self.rois['round_win'] = self.rois['live_hud']
        self.recognizer = HUDRecognizer(agent_catalog=agent_catalog, weapon_catalog=weapon_catalog) if recognize else None
        self.killfeed = KillfeedReader(self.recognizer.equipment, layout['regions']['kill_feed']) if recognize else None
        self.minimum_cards = int(layout["live_game_gate"]["minimum_cards"])
        self.clutch_structure_threshold = layout['one_v_one_clutch_gate']['structure_threshold']
        self.clutch_rois = layout['one_v_one_clutch_gate']['structure_rois']
        self.clutch_templates = load_card_templates(Path(layout['references']['one_v_one_clutch_templates']),self.clutch_rois)
        self.scoreboard_rois = {key: layout["regions"][key] for key in ("left_score", "right_score", "round_timer")}
        self.team_rois = {key: layout['regions'][key] for key in ('left_team','right_team')}
        # The existing timer ROI includes the ROUND label; OCR needs separate text lines.
        timer = self.scoreboard_rois["round_timer"]
        self.scoreboard_rois["round_number"] = dict(timer, width=85, height=18)
        self.scoreboard_rois["round_timer"] = dict(timer, y=timer["y"]+18, height=timer["height"]-18)
        for key in ("left_score", "right_score"):
            self.scoreboard_rois[key] = dict(self.scoreboard_rois[key], height=45)
        for roi in (*self.scoreboard_rois.values(), *self.team_rois.values()):
            x, y, w, h = (roi[k] for k in ("x", "y", "width", "height"))
            if any(type(v) is not int for v in (x, y, w, h)) or min(x, y) < 0 or min(w, h) <= 0 or x+w > self.frame_shape[1] or y+h > self.frame_shape[0]:
                raise ValueError(f"Invalid scoreboard ROI: {roi}")
        for mode, rois in self.rois.items():
            keys = ("pre_round_left_players", "pre_round_right_players") if mode == "pre_round_hud" else ("left_team_players", "right_team_players")
            if any(len(layout["regions"][key]) != 5 for key in keys):
                raise ValueError(f"Expected five player cards per side: {mode}")
            if len({(r["width"], r["height"]) for r in rois}) != 1:
                raise ValueError(f"Player cards must have equal dimensions: {mode}")
            for roi in rois:
                x, y, w, h = (roi[k] for k in ("x", "y", "width", "height"))
                if any(type(v) is not int for v in (x, y, w, h)) or min(x, y) < 0 or min(w, h) <= 0 or x+w > self.frame_shape[1] or y+h > self.frame_shape[0]:
                    raise ValueError(f"Invalid player ROI: {roi}")

    def analyze(self, frame, observation, tracker=None):
        if frame.dtype != np.uint8 or frame.shape != (*self.frame_shape, 3):
            raise ValueError(f"Expected uint8 BGR frame of size {self.frame_shape[::-1]}")
        if self.recognizer is not None:
            self.recognizer.begin_frame(observation.mode, observation.map_name)
        result = {"timestamp_s": observation.timestamp_s, "mode": observation.mode,
                  "phase": observation.phase, "map_name": observation.map_name,
                  "status": "no_player_hud", "players": [], "scoreboard": None}
        if self.recognizer is not None:
            result["ability_catalog"] = dict(self.recognizer.catalog_info)
            result["weapon_catalog"] = dict(self.recognizer.equipment.catalog_info)
        # Locked identities never count as visual evidence that this frame contains HUD cards.
        if tracker is not None and ((observation.mode == "live_hud" and observation.cards_present < self.minimum_cards)
                                    or (observation.mode == "pre_round_hud" and observation.pre_round_cards_present < 10)):
            result.update(status="rejected_hud", recognition_status="rejected_hud", rejection_reason="hud_gate_cards_missing")
            return self.finish(result,frame,tracker)
        if tracker is not None and self.recognizer is not None:
            if observation.mode in (*self.rois, "1v1clutch_hud", "round_win"):
                result["scoreboard"] = self.recognizer.scoreboard(frame, self.scoreboard_rois)
            tracker.prepare(result)
            if result["tracking"]["reset_reasons"]:
                self.recognizer.reset_cache()
        if self.recognizer is not None and result.get('scoreboard') is not None and (tracker is None or not tracker.teams):
            result['scoreboard'].update(self.recognizer.team_names(frame, self.team_rois))
        # shortcut: expanded 1v1 panels need their own calibration before extracting player fields.
        clutch = (observation.clutch_structure_score or structure_score(frame,self.clutch_rois,self.clutch_templates)) if observation.mode=='round_win' else 0
        if tracker is not None and observation.mode in ('live_hud','round_win') and observation.cards_present==10:
            tracker.expanded_layout=False
        expanded=observation.mode == '1v1clutch_hud' or clutch>=self.clutch_structure_threshold
        if tracker is not None and expanded:
            tracker.expanded_layout=True
        if expanded or (tracker is not None and tracker.expanded_layout and observation.mode in ('live_hud','round_win')):
            result["status"] = "unsupported_clutch_layout"
            if tracker is None and self.recognizer is not None:
                result['scoreboard'] = self.recognizer.scoreboard(frame,self.scoreboard_rois)
            return self.finish(result,frame,tracker)
        if observation.mode not in self.rois:
            if tracker is None and self.recognizer is not None and observation.mode in ("1v1clutch_hud", "round_win"):
                result["scoreboard"] = self.recognizer.scoreboard(frame, self.scoreboard_rois)
            return self.finish(result,frame,tracker)
        result["status"] = "segmented"
        for slot, roi in enumerate(self.rois[observation.mode]):
            if observation.mode == 'round_win' and (observation.visible_slots is not None and slot not in observation.visible_slots or observation.cards_present == 0):
                continue
            x, y, w, h = (roi[k] for k in ("x", "y", "width", "height"))
            result["players"].append({"slot": slot, "side": "left" if slot < 5 else "right",
                                      "row": slot % 5, "roi_frame_xywh": [x, y, w, h],
                                      "image": frame[y:y+h, x:x+w].copy()})
        if not result['players']:
            result.update(status='no_player_hud', recognition_status='no_player_hud')
            return self.finish(result,frame,tracker)
        if self.recognizer is not None:
            result["recognition_status"] = self.recognizer.recognize(result["players"], 'live_hud' if observation.mode == 'round_win' else observation.mode, tracker=tracker)
            result["recognition_applied"] = True
            result["recognized_agent_count"] = sum(p["agent"] is not None for p in result["players"])
            result["identity_reads"] = {"portraits": sum(p.get("agent_match_method") in ("full_search", "team_roster") for p in result["players"]),
                                        "names": sum(p.get("text_sources", {}).get("name") == "ocr" for p in result["players"]),
                                        "locked": sum(p.get("agent_match_method") == "locked" for p in result["players"])}
            if result["recognition_status"] == "rejected_hud":
                result["status"] = "rejected_hud"
                result["rejection_reason"] = "fewer_than_five_recognized_agents"
                result["players"] = []
            elif tracker is None:
                result["scoreboard"] = self.recognizer.scoreboard(frame, self.scoreboard_rois)
        return self.finish(result,frame,tracker)

    def observer_player_id(self, frame, hud):
        """Resolve the current VCT 1080p POV badge against the confirmed live cards."""
        tracking = hud.get('tracking', {})
        if (self.recognizer is None or frame.shape[:2] != (1080, 1920)
                or hud.get('mode') != 'live_hud' or hud.get('status') != 'segmented'
                or hud.get('recognition_status') != 'recognized' or tracking.get('identity_suspended')
                or tracking.get('locating_teams')):
            return None
        # Both badge edges have the team color. The illuminated side card can lag a camera switch.
        color = _red_or_teal(frame[953:1004, 477:481], 45)
        if color is None or color != _red_or_teal(frame[953:1004, 527:531], 45):
            return None

        side_colors = hud['side_colors'] if 'side_colors' in hud else hud_side_colors(frame, hud)
        if not side_colors:
            return None

        side = next(side for side, side_color in side_colors.items() if side_color == color)
        slots = [player.get('confirmed', {}) for player in hud['players'] if player['side'] == side]
        agents = {slot['agent'] for slot in slots if slot.get('player_id')}
        if len(agents) < 4:
            return None
        # Scale the larger POV artwork to the existing live portrait bank's alignment.
        portrait = cv2.resize(frame[951:997, 478:531], None, fx=1.25, fy=1.25, interpolation=cv2.INTER_LINEAR)
        agent = self.recognizer.match(portrait, 'live_hud', allowed_agents=agents)['agent']
        matches = [slot['player_id'] for slot in slots
                   if slot.get('player_id') and slot['agent'] == agent and slot['state'] == 'alive']
        return matches[0] if len(matches) == 1 else None

    def finish(self,result,frame,tracker):
        result = tracker.update(result) if tracker is not None else result
        result['side_colors'] = hud_side_colors(frame, result)
        result['observer_player_id'] = self.observer_player_id(frame, result)
        result['spike_carrier_player_id'] = spike_carrier_player_id(frame, result)
        accepted = (self.killfeed is not None and result['mode'] in ('live_hud','1v1clutch_hud','round_win')
                    and result.get('recognition_status') != 'rejected_hud'
                    and not result.get('tracking',{}).get('identity_suspended'))
        result['killfeed'] = self.killfeed.read(frame,result.get('roster',[]),self.recognizer.read_cached) if accepted else []
        result['killfeed_status'] = 'observed' if accepted else 'skipped'
        if tracker is not None:
            tracker.killfeed.update(result,accepted)
        return result
