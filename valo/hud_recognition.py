"""Single-frame HUD observations: public HUD portraits and English PP-OCRv5 text on CPU."""

import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

from valo.ocr_models import verified_models
from valo.hud_numbers import NumericTemplates, health_text_present, spike_present
from valo.hud_abilities import DEFAULT_CATALOG, load_catalog, read_loadout
from valo.hud_equipment import DEFAULT_WEAPONS, FIELDS as EQUIPMENT_FIELDS, EquipmentReader


# Coordinates within the existing VCT Pacific player cards; right-side text stays readable.
FIELDS = {
    "live_hud": {
        "left": {"portrait": (0, 0, 68, 39), "name": (68, 7, 163, 27), "health": (268, 5, 44, 29), "shield": (230, 3, 33, 29)},
        "right": {"portrait": (245, 0, 68, 39), "name": (82, 7, 163, 27), "health": (2, 5, 44, 29), "shield": (52, 3, 33, 29)},
    },
    "pre_round_hud": {
        "left": {"portrait": (545, 0, 80, 55), "name": (625, 8, 180, 34)},
        "right": {"portrait": (313, 0, 80, 55), "name": (133, 8, 180, 34)},
    },
}
for _mode, _sides in EQUIPMENT_FIELDS.items():
    for _side, _fields in _sides.items():
        FIELDS[_mode][_side].update(_fields)


def prepare_text_line(image, max_glyph_height=24):
    """Tighten the text bounds while retaining antialiased source pixels."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.uint8((hsv[:, :, 2] > 165) & (hsv[:, :, 1] < 100)) * 255
    _, _, components, _ = cv2.connectedComponentsWithStats(mask)
    boxes = [(x, y, w, h) for x, y, w, h, area in components[1:]
             if 5 <= h <= max_glyph_height and area >= 5 and w < image.shape[1]-2]
    if not boxes:
        return image
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[0]+b[2] for b in boxes), max(b[1]+b[3] for b in boxes)
    crop = image[max(0, y1-1):min(image.shape[0], y2+1), max(0, x1-2):min(image.shape[1], x2+2)]
    return cv2.copyMakeBorder(crop, 3, 3, 6, 6, cv2.BORDER_CONSTANT, value=(25, 25, 25))


def decode_ctc(probabilities, characters):
    text, scores, previous = "", [], -1
    for step in probabilities:
        index = int(step.argmax())
        if index != previous and index != 0:
            text += characters[index]
            scores.append(float(step[index]))
        previous = index
    return text, float(np.mean(scores)) if scores else 0.


class TextOCR:
    def __init__(self):
        import onnxruntime as ort
        import yaml
        weights = verified_models("PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx")
        config = yaml.safe_load(weights["inference.yml"])
        self.characters = [""]+config["PostProcess"]["character_dict"]+[" "]
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(weights["inference.onnx"],options,providers=["CPUExecutionProvider"])
        if self.session.get_providers()[0] != "CPUExecutionProvider":
            raise ValueError("PP-OCRv5 requires CPUExecutionProvider")
        if self.session.get_outputs()[0].shape[-1] != len(self.characters):
            raise ValueError("PP-OCRv5 output does not match its character dictionary")
        self.scores = []

    def read(self, images, max_glyph_height=24):
        images = [prepare_text_line(im, max_glyph_height) for im in images]
        order = np.argsort([im.shape[1]/im.shape[0] for im in images])
        texts, self.scores = [""]*len(images), [0.]*len(images)
        for start in range(0,len(images),6):
            indices = order[start:start+6]
            width = int(48*max(320/48,max(images[i].shape[1]/images[i].shape[0] for i in indices)))
            batch = np.zeros((len(indices),3,48,width),np.float32)
            for row,i in enumerate(indices):
                image = images[i]
                w = min(width,math.ceil(48*image.shape[1]/image.shape[0]))
                resized = cv2.resize(image,(w,48)).astype(np.float32).transpose(2,0,1)/255
                batch[row,:,:,:w] = (resized-.5)/.5
            values = self.session.run(None,{self.session.get_inputs()[0].name:batch})[0]
            if not np.allclose(values.sum(axis=-1),1,atol=.01):
                raise ValueError("Expected CTC probabilities from the official V5 model")
            for i,value in zip(indices,values):
                texts[i], self.scores[i] = decode_ctc(value,self.characters)
        return texts


class HUDRecognizer:
    def __init__(self, portraits=Path("data/reference/agent_hud_icons"), ocr=None, agent_catalog=DEFAULT_CATALOG, weapon_catalog=DEFAULT_WEAPONS):
        self.agent_catalog, self.catalog_info = load_catalog(agent_catalog)
        self.equipment = EquipmentReader(weapon_catalog)
        self.templates = {mode: [] for mode in FIELDS}
        for mode, folder in (("live_hud", "selected_live"), ("pre_round_hud", "selected_pre_round")):
            selected = portraits/folder
            paths = sorted(selected.glob("*.png"))
            if not paths or not (selected/"manifest.json").is_file():
                raise ValueError(f"No selected HUD portrait bank found: {mode}")
            manifest = json.loads((selected/"manifest.json").read_text(encoding="utf-8"))
            sources = {asset["agent"]: asset["source"] for asset in manifest["assets"]}
            if set(sources) != {path.stem for path in paths} or set(sources.values()) != {"killfeed"}:
                raise ValueError(f"Selected killfeed bank does not match its manifest: {mode}")
            max_width, max_height = FIELDS[mode]["left"]["portrait"][2:]
            for path in paths:
                image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if image is None or image.ndim != 3 or image.shape[2] != 4 or image.shape[0] > max_height or image.shape[1] > max_width:
                    raise ValueError(f"Expected a BGRA HUD template within {max_width}x{max_height}: {path}")
                for variant in (image, cv2.flip(image, 1)):
                    mask = np.uint8(variant[:, :, 3] > 200) * 255
                    if mask.sum() < 255*30:
                        raise ValueError(f"Portrait core has too few opaque pixels: {path}")
                    self.templates[mode].append((path.stem, cv2.cvtColor(variant, cv2.COLOR_BGRA2GRAY), mask, sources[path.stem]))
        self.ocr = ocr
        self.numbers = NumericTemplates()
        self.text_cache = {}
        self.mode = None
        self.map_name = None

    def reset_cache(self):
        self.text_cache.clear()

    def begin_frame(self, mode, map_name):
        known_map = map_name not in (None, "unknown", "")
        if mode != self.mode or (known_map and map_name != self.map_name):
            self.reset_cache()
        self.mode = mode
        if known_map:
            self.map_name = map_name

    def read_cached(self, images, keys, max_glyph_height=24):
        texts, scores, sources = [""]*len(images), [None]*len(images), ["ocr"]*len(images)
        signatures, missing = [], []
        for i, (image, key) in enumerate(zip(images, keys)):
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            signature = np.where((hsv[:, :, 2] > 165) & (hsv[:, :, 1] < 100),
                                 cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 0).astype(np.uint8)
            signatures.append(signature)
            previous = self.text_cache.get(key)
            same = False
            if previous is not None and signature.shape == previous["image"].shape:
                difference = cv2.absdiff(signature, previous["image"])
                # shortcut: conservative tolerance for fixed 1080p glyphs; refresh after eight cache hits.
                same = difference.mean() <= .5 and np.count_nonzero(difference > 24) <= max(1, signature.size//1000)
            required = 4 if key[-1] == "name" else 2
            if same and previous["reads"] >= required and previous["hits"] < 8:
                texts[i], scores[i], sources[i] = previous["text"], previous["score"], "cache"
                previous["hits"] += 1
            else:
                missing.append(i)
                if not same:
                    self.text_cache.pop(key, None)
        if missing:
            if self.ocr is None:
                self.ocr = TextOCR()
            fresh = self.ocr.read([images[i] for i in missing], max_glyph_height=max_glyph_height)
            confidence = getattr(self.ocr, "scores", [None]*len(missing))
            if len(fresh) != len(missing) or len(confidence) != len(missing):
                raise RuntimeError("OCR returned a different number of HUD fields")
            for i, text, score in zip(missing, fresh, confidence):
                texts[i], scores[i] = text, score
                key = keys[i]
                previous = self.text_cache.get(key)
                if text and score is not None and score >= .75:
                    reads = previous["reads"]+1 if previous and previous["text"] == text else 1
                    self.text_cache[key] = {"image": signatures[i], "text": text, "score": score, "reads": reads, "hits": 0}
                else:
                    self.text_cache.pop(key, None)
        return texts, scores, sources

    def team_names(self, frame, rois):
        keys=('left_team','right_team')
        crops=[]
        for key in keys:
            x,y,w,h=(rois[key][v] for v in ('x','y','width','height'))
            crop=frame[y:y+h,x:x+w]
            if min(x,y)<0 or crop.shape!=(h,w,3):
                raise ValueError(f'Team-name ROI outside frame: {key}')
            # Narrow broadcast letters otherwise confuse T with I in short team tags.
            crops.append(cv2.resize(crop,None,fx=1.5,fy=1))
        texts,scores,_=self.read_cached(crops,[('scoreboard',k) for k in keys])
        return {key: text.strip().upper() if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9-]{1,11}',text.strip()) and score is not None and score>=.85 else None
                for key,text,score in zip(keys,texts,scores)}

    def scoreboard(self, frame, rois):
        fields = ("left_score", "right_score", "round_timer", "round_number")
        crops = []
        for key in fields:
            roi = rois[key]
            x, y, w, h = (roi[k] for k in ("x", "y", "width", "height"))
            crop = frame[y:y+h, x:x+w]
            if min(x, y) < 0 or min(w, h) <= 0 or crop.shape != (h, w, 3):
                raise ValueError(f"Scoreboard ROI outside frame: {key}")
            crops.append(crop)
        # The ROUND label includes letters; only that label still uses text OCR.
        label, label_scores, label_sources = self.read_cached([crops[3]], [("scoreboard", "round_number")], max_glyph_height=48)
        texts = [self.numbers.read(crop, field) or "" for crop, field in zip(crops[:3], fields[:3])]+label
        scores, sources = [None]*3+label_scores, ["opencv"]*3+label_sources
        result = {"raw": dict(zip(fields, texts)), "ocr_scores": dict(zip(fields, scores)), "text_sources": dict(zip(fields, sources))}
        for key, text, score in zip(fields, texts, scores):
            text = re.sub(r"\s+", "", text).upper()
            result[key] = None
            # V5 case uncertainty lowers ROUND confidence; checked labels use the same .75 floor as names.
            if key == "round_number" and (score is None or score < .75):
                continue
            if key in ("left_score", "right_score") and re.fullmatch(r"\d{1,2}", text):
                result[key] = int(text)
            elif key == "round_number":
                match = re.fullmatch(r"ROUND(\d{1,2})", text)
                if match and int(match[1]) > 0:
                    result[key] = int(match[1])
            elif key == "round_timer" and re.fullmatch(r"[0-2]:[0-5]\d", text):
                result[key] = text
        a, b = result["left_score"], result["right_score"]
        result["round_from_score"] = a+b+1 if a is not None and b is not None else None
        result["spike_detected"] = result["round_timer"] is None and spike_present(crops[2])
        return result

    def match(self, portrait, mode, allowed_agents=None):
        templates = self.templates[mode]
        if allowed_agents is not None:
            templates = [t for t in templates if t[0] in allowed_agents]
        result = self.match_templates(portrait, templates)
        result["agent_match_method"] = "team_roster" if allowed_agents is not None else "full_search"
        return result

    def match_templates(self, portrait, templates):
        gray = cv2.cvtColor(portrait, cv2.COLOR_BGR2GRAY)
        best = {}
        for name, template, mask, source in templates:
            if template.shape[0] > gray.shape[0] or template.shape[1] > gray.shape[1]:
                continue
            response = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED, mask=mask)
            response = np.clip(np.nan_to_num(response, nan=-1., posinf=-1., neginf=-1.), -1, 1)
            _, score, _, (x, y) = cv2.minMaxLoc(response)
            if score > best.get(name, (-2,))[0]:
                best[name] = (score, x, y, mask, source)
        ranked = sorted(best, key=lambda name: best[name][0], reverse=True)
        if len(ranked) < 2:
            raise ValueError("Need at least two usable agent templates")
        name = ranked[0]
        score, x, y, mask, source = best[name]
        margin = score-best[ranked[1]][0]
        hsv = cv2.cvtColor(portrait[y:y+mask.shape[0], x:x+mask.shape[1]], cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1][mask > 0]
        # shortcut: initial similarity thresholds; calibrate against manually reviewed HUD labels.
        accepted = score >= .70 and margin >= .10 and gray.std() >= 3
        return {"agent": name if accepted else None, "agent_score": score, "agent_margin": margin, "agent_template_source": source,
                "agent_candidates": [{"agent": n, "score": best[n][0]} for n in ranked[:3]],
                "portrait_saturation": float(saturation.mean()), "portrait_gray_fraction": float((saturation < 40).mean()),
                "agent_match_method": "full_search"}

    def recognize(self, players, mode, tracker=None):
        if mode not in FIELDS or not players:
            return
        images, targets, health_images = [], [], []
        for player in players:
            player.update({"agent": None, "name": None, "name_raw": "", "name_score": None,
                           "health": None, "health_raw": "", "shield": None, "shield_raw": "", "agent_score": None, "agent_margin": None,
                           "agent_template_source": None, "agent_candidates": [],
                           "portrait_saturation": None, "portrait_gray_fraction": None})
            fields = {}
            x0, y0, _, _ = player["roi_frame_xywh"]
            player["field_rois_frame_xywh"] = {}
            player["text_sources"] = {}
            for field, (x, y, w, h) in FIELDS[mode][player["side"]].items():
                crop = player["image"][y:y+h, x:x+w]
                if crop.shape != (h, w, 3):
                    raise ValueError(f"HUD field outside card: {mode}/{field}")
                fields[field] = crop
                if field == "health" and tracker is not None and tracker.health_reset:
                    player.update(health=100, health_text_present=None)
                    player["text_sources"][field] = "round_start"
                    player["field_rois_frame_xywh"][field] = [x0+x, y0+y, w, h]
                    continue
                if field == "health":
                    player["health_text_present"] = health_text_present(crop)
                player["field_rois_frame_xywh"][field] = [x0+x, y0+y, w, h]
                if field != "portrait":
                    if field == "health":
                        if player["health_text_present"]:
                            health_images.append((player, crop))
                            player["text_sources"][field] = "opencv"
                        else:
                            player["text_sources"][field] = "absent"
                            self.text_cache.pop((mode, player["slot"], field), None)
                        continue
            slot = player["slot"]
            locked = tracker.locked_player(slot) if tracker is not None else None
            candidates = tracker.team_players(slot) if tracker is not None else []
            known = locked
            if tracker is not None and tracker.suspended:
                player["agent_match_method"] = "transition_pending"
            elif tracker is not None and tracker.locate_teams:
                player["agent_match_method"] = "roster_location"
            elif locked is not None:
                player["agent_match_method"] = "locked"
            else:
                allowed = {p["agent"] for p in candidates} if len(candidates) == 5 else None
                player.update(self.match(fields["portrait"], mode, allowed_agents=allowed))
                known = next((p for p in candidates if p["agent"] == player["agent"]), None)
            if known is not None:
                player["agent"], player["name"] = known["agent"], known["name"]
                player["text_sources"]["name"] = "locked" if locked is not None else "roster"
                if locked is not None:
                    player.update(agent_score=None, agent_margin=None, agent_template_source=None)
            elif tracker is None or not tracker.suspended:
                targets.append((player, "name"))
                images.append(fields["name"])
        # Reject the whole frame before reading text when fewer than half of its portraits are recognizable.
        if (tracker is None or not tracker.roster) and sum(player["agent"] is not None for player in players) < 5:
            self.reset_cache()
            return "rejected_hud"
        for player, crop in health_images:
            text = self.numbers.read(crop, "health")
            player["health_raw"] = text or ""
            player["health"] = int(text) if text is not None else None
        texts, scores, sources = self.read_cached(images, [(mode, p["slot"], field) for p, field in targets])
        for index, ((player, field), text) in enumerate(zip(targets, texts)):
            player["text_sources"][field] = sources[index]
            player[field+"_raw"] = text
            if field == "name":
                name = re.sub(r"\s+", "", text)
                score = scores[index]
                player["name_score"] = score
                player["name"] = name if re.fullmatch(r"[\w][\w .'-]{0,30}", name) and (score is None or score >= .75) else None
                candidates = (list(tracker.roster.values()) if tracker.locate_teams else tracker.team_players(player["slot"])) if tracker is not None else []
                if len(candidates) >= 5:
                    matches = [p for p in candidates if player["name"] and p["name"].casefold() == player["name"].casefold()]
                    known = matches[0] if len(matches) == 1 else None
                    player["agent"] = known["agent"] if known else None
                    player["name"] = known["name"] if known else None
                    if known is not None:
                        player.update(agent_score=None, agent_margin=None, agent_template_source=None)
        for player in players:
            player["state"], player["state_reason"] = life_state(player, mode)
            if not player.get("health_text_present", False) and player["text_sources"].get("health") != "round_start":
                player["health"] = None
            player["name_status"] = ("locked" if player["text_sources"].get("name") == "locked" else
                                     "roster_candidate" if player["text_sources"].get("name") == "roster" else
                                     "ocr_candidate" if player["name"] is not None else "unreadable")
            player["recognition_method"] = ("locked_identity+opencv_numbers" if player.get("agent_match_method") == "locked" else
                                            "opencv_public_hud_portrait+opencv_numbers+ppocrv5_english_names")
            if mode == "live_hud":
                if player["state"] == "alive":
                    x, y, w, h = FIELDS[mode][player["side"]]["shield"]
                    text = self.numbers.read(player["image"][y:y+h, x:x+w], "shield")
                    player.update(shield=int(text) if text is not None else None, shield_raw=text or "")
                player["text_sources"]["shield"] = "opencv" if player["state"] == "alive" else "skipped_dead"
            money = tracker.money.get(player['slot'], {}) if tracker is not None and mode == 'live_hud' else {}
            locked_credits = money.get('value')
            player.update(self.equipment.read(player["image"], player["side"], mode, self.numbers,
                                              player["state"] == "alive", player["shield"], locked_credits))
            player['text_sources']['credits'] = 'locked_round' if locked_credits is not None else 'opencv' if mode == 'pre_round_hud' or player['state'] == 'alive' else 'skipped_dead'
            player["abilities"], player["ultimate"] = read_loadout(
                player["image"], player["side"], player["agent"], mode == "pre_round_hud" or player["state"] == "alive", self.agent_catalog, mode)
        return "recognized"


def life_state(player, mode):
    if mode != "live_hud":
        return "unknown", "no_live_health_field"
    if player.get("text_sources", {}).get("health") == "round_start":
        return "alive", "round_start_reset"
    if player["health_text_present"]:
        return "alive", "health_digits_present"
    return "dead", "health_digits_absent"
