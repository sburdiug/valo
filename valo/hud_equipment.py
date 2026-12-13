"""Fixed 1080p HUD equipment regions and public weapon silhouettes."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from valo.hud_numbers import AlignedTemplateBank

DEFAULT_WEAPONS = Path('data/reference/weapon_prices/13.08/weapons.json')
FIELDS = {
    'live_hud': {
        'left': {'weapon': (177, 46, 97, 32), 'credits': (236, 70, 77, 23)},
        'right': {'weapon': (43, 46, 97, 32), 'credits': (0, 70, 105, 23)},
    },
    'pre_round_hud': {
        'left': {'weapon': (365, 9, 115, 33), 'credits': (104, 10, 59, 29), 'spent_credits': (3, 10, 65, 29), 'armor': (330, 7, 31, 40)},
        'right': {'weapon': (458, 9, 115, 33), 'credits': (805, 10, 58, 29), 'spent_credits': (869, 10, 69, 29), 'armor': (577, 7, 31, 40)},
    },
}


def silhouette(image):
    if image.shape[2] == 4:
        mask = np.uint8(image[:, :, 3] > 127)*255
    else:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = np.uint8((hsv[:, :, 2] > 180) & (hsv[:, :, 1] < 85))*255
    _, labels, parts, _ = cv2.connectedComponentsWithStats(mask)
    if len(parts) < 2:
        return None
    index = 1+int(parts[1:, 4].argmax())
    x, y, w, h, area = parts[index]
    if area < 15 or w < 4 or h < 4:
        return None
    shape = np.uint8(labels[y:y+h, x:x+w] == index)*255
    return cv2.resize(shape, (96, 32), interpolation=cv2.INTER_AREA), w/h


class EquipmentReader:
    def __init__(self, catalog=DEFAULT_WEAPONS):
        raw = Path(catalog).read_bytes()
        data = json.loads(raw)
        for name, row in data['weapons'].items():
            if not row.get('name') or type(row['cost_credits']) is not int or row['cost_credits'] < 0:
                raise ValueError(f'Invalid weapon price: {name}')
        self.catalog_info = dict(path=str(catalog), sha256=hashlib.sha256(raw).hexdigest(), balance_patch=data['balance_patch'])
        self.weapons = data['weapons']
        self.templates = {}
        self.calibrated_templates = {}
        self.armor_templates = {}
        root = Path('data/reference/hud_weapon_icons')
        manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        for row in manifest['assets']:
            if row['weapon'] not in self.weapons:
                continue
            path = root/(row['weapon']+'.png')
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError(f'Invalid weapon asset: {path}')
            shape = silhouette(cv2.imread(str(path), cv2.IMREAD_UNCHANGED))
            if shape is None:
                raise ValueError(f'Empty weapon asset: {path}')
            self.templates[row['weapon']] = shape
        if set(self.templates) != set(self.weapons):
            raise ValueError('Weapon catalog and silhouette bank differ')
        for row in manifest.get('calibrated_assets', []):
            path = root/row['file']
            if row['weapon'] not in self.templates or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError(f'Invalid calibrated weapon asset: {path}')
            shape = silhouette(cv2.imread(str(path), cv2.IMREAD_UNCHANGED))
            if shape is None:
                raise ValueError(f'Empty calibrated weapon asset: {path}')
            self.calibrated_templates[row['weapon']] = shape
        for row in manifest['armor']:
            path = root/('armor_'+row['armor']+'.png')
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError(f'Invalid armor asset: {path}')
            self.armor_templates[row['armor']] = silhouette(cv2.imread(str(path), cv2.IMREAD_UNCHANGED))
        groups = {name:[sample] for name, sample in self.templates.items()}
        for name, sample in self.calibrated_templates.items():
            groups[name].append(sample)
        self.weapon_bank = AlignedTemplateBank(groups)
        self.armor_bank = AlignedTemplateBank({name:[sample] for name, sample in self.armor_templates.items()})

    def weapon(self, image, side):
        shape = silhouette(cv2.flip(image, 1) if side == 'left' else image)
        if shape is None:
            return None, None, None
        scores = self.weapon_bank.scores(*shape)
        ranked = sorted(scores, key=scores.get, reverse=True)
        score, margin = scores[ranked[0]], scores[ranked[0]]-scores[ranked[1]]
        return ranked[0] if score >= .72 and margin >= .06 else None, score, margin

    def armor(self, image):
        shape = silhouette(image)
        if shape is None:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            return 'none' if np.count_nonzero((hsv[:, :, 2] > 180) & (hsv[:, :, 1] < 85)) <= 3 else None
        scores = self.armor_bank.scores(*shape)
        ranked = sorted(scores, key=scores.get, reverse=True)
        return ranked[0] if scores[ranked[0]] >= .70 and scores[ranked[0]]-scores[ranked[1]] >= .06 else None

    def read(self, card, side, mode, numbers, alive=True, shield=None, locked_credits=None):
        result = dict(weapon=None, weapon_score=None, weapon_margin=None, armor=None,
                      credits=None, credits_raw='', spent_credits=None, spent_credits_raw='')
        if locked_credits is not None:
            result.update(credits=locked_credits, credits_raw='')
        if mode not in FIELDS or (mode == 'live_hud' and not alive):
            return result
        for field, (x, y, w, h) in FIELDS[mode][side].items():
            if field == 'credits' and locked_credits is not None:
                continue
            crop = card[y:y+h, x:x+w]
            if crop.shape != (h, w, 3):
                raise ValueError(f'Equipment field outside card: {mode}/{field}')
            if field == 'weapon':
                result['weapon'], result['weapon_score'], result['weapon_margin'] = self.weapon(crop, side)
            elif field == 'armor':
                result['armor'] = self.armor(crop)
            else:
                text = numbers.read(crop, field)
                result[field], result[field+'_raw'] = int(text) if text is not None else None, text or ''
        if mode == 'live_hud' and shield is not None and shield > 25:
            result['armor'] = 'heavy'
        return result
