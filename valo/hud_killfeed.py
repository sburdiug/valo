"""Calibrated broadcast killfeed rows and confirmed, deduplicated events."""

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
import re

import cv2
import numpy as np

# Independent image searches release the GIL. Keep event updates and batched OCR ordered.
_row_workers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="killfeed")


def normalized(text):
    return re.sub(r'[^a-z0-9]', '', text.casefold())


def actor(agent, text, roster):
    candidates = [p for p in roster if p['agent'] == agent]
    if len(candidates) == 1:
        return dict(candidates[0])
    name = normalized(text)
    exact = [p for p in candidates if name and name.endswith(normalized(p['name']))]
    if len(exact) == 1:
        return dict(exact[0])
    ranked = sorted(((SequenceMatcher(None, name[-len(normalized(p['name'])):], normalized(p['name'])).ratio(), p)
                     for p in candidates), key=lambda pair: -pair[0])
    if ranked and ranked[0][0] >= .84 and (len(ranked) == 1 or ranked[0][0]-ranked[1][0] >= .15):
        return dict(ranked[0][1])
    return dict(agent=agent, name=text or None, player_id=None, team_id=None)


class KillfeedReader:
    def __init__(self, equipment, roi):
        self.equipment, self.roi = equipment, roi
        spike = cv2.imread('data/reference/hud_killfeed/spike.png')
        if spike is None or spike.shape!=(20,24,3) or spike.std()<3:
            raise ValueError('Missing calibrated killfeed spike icon')
        hsv = cv2.cvtColor(spike,cv2.COLOR_BGR2HSV)
        self.spike = cv2.resize(np.uint8((hsv[:,:,2]>200)&(hsv[:,:,1]<85))*255,(32,32),interpolation=cv2.INTER_AREA)
        self.spike = np.uint8(self.spike>127)*255
        self.spike_dilated = cv2.dilate(self.spike,np.ones((3,3),np.uint8))
        self.templates = {size: [] for size in ('main', 'assist')}
        for path in sorted(Path('data/reference/agent_hud_icons/killfeed').glob('*.png')):
            source = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if source is None or source.ndim != 3 or source.shape[2] != 4:
                raise ValueError(f'Invalid killfeed portrait: {path}')
            # shortcut: the two observed broadcast widths at 1080p; recalibrate for another layout.
            for kind, sizes in (('main', ((68,34),(96,34))), ('assist', ((34,18),(48,18)))):
                for w,h in sizes:
                    image = cv2.resize(source, (w,h), interpolation=cv2.INTER_AREA)
                    for flipped in (False, True):
                        variant = cv2.flip(image,1) if flipped else image
                        x,y = w//4,h//5
                        core = variant[y:h-y,x:w-x]
                        self.templates[kind].append((path.stem, flipped, cv2.cvtColor(core,cv2.COLOR_BGRA2GRAY),
                                                     np.uint8(core[:,:,3]>230)*255, x,y,w,h))
        if len(self.templates['main']) < 8:
            raise ValueError('Missing killfeed portrait bank')

    def portrait(self, image, flipped, kind='main', allowed=None):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if gray.std()<3:
            return None
        best = {}
        for name, flip, pixels, mask, dx,dy,w,h in self.templates[kind]:
            if flip != flipped or (allowed and name not in allowed) or gray.shape[0] < pixels.shape[0] or gray.shape[1] < pixels.shape[1]:
                continue
            sx,sy,ex,ey = 0,0,gray.shape[1],gray.shape[0]
            if kind=='main' and flipped:
                # Victim portraits share the right anchor even when their width changes.
                sx,ex = max(0,gray.shape[1]-w-32+dx), min(gray.shape[1],gray.shape[1]-w-8+dx+pixels.shape[1])
                sy,ey = max(0,dy-3), min(gray.shape[0],dy+8+pixels.shape[0])
            search = gray[sy:ey,sx:ex]
            if search.shape[0]<pixels.shape[0] or search.shape[1]<pixels.shape[1]:
                continue
            if np.all(mask):
                response = cv2.matchTemplate(search,pixels,cv2.TM_CCOEFF_NORMED)
            else:
                response = cv2.matchTemplate(search,pixels,cv2.TM_CCOEFF_NORMED,mask=mask)
            response = np.nan_to_num(response,nan=-1,posinf=-1,neginf=-1)
            _,score,_,(x,y) = cv2.minMaxLoc(response)
            x,y = x+sx,y+sy
            if score > best.get(name,(-1,))[0]:
                best[name] = (score,x-dx,y-dy,w,h)
        ranked = sorted(best,key=lambda name:-best[name][0])
        if not ranked:
            return None
        name = ranked[0]
        score,x,y,w,h = best[name]
        rivals = [best[n][0] for n in ranked[1:] if kind != 'assist' or abs(best[n][1]-x)<w//2]
        margin = score-max(rivals) if rivals else score
        strong = score >= (.85 if kind=='assist' else .86) and margin >= .08
        compressed = kind=='main' and score>=.82 and margin>=.12 and 0<=y<=6
        if not (strong or compressed):
            return None
        return dict(agent=name,score=score,margin=margin,box=[x,y,w,h])

    def weapon(self, row, left, right):
        crop = row[:,left:right]
        hsv = cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
        mask = np.uint8((hsv[:,:,2]>200)&(hsv[:,:,1]<85))*255
        options = []
        for x,y,w,h,area in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if 22 <= w <= 140 and 7 <= h <= 35 and area >= 40:
                image = cv2.cvtColor(crop[y:y+h,x:x+w],cv2.COLOR_BGR2BGRA)
                image[:,:,3] = mask[y:y+h,x:x+w]
                name,score,margin = self.equipment.weapon(image,'left')
                if name is not None:
                    options.append((float(score),name,float(margin),[int(x+left),int(y),int(w),int(h)]))
        if not options:
            return None
        score,name,margin,box = max(options)
        return dict(name=name,score=score,margin=margin,box=box)

    def spike_box(self,row,left,right):
        hsv = cv2.cvtColor(row[:,left:right],cv2.COLOR_BGR2HSV)
        mask = np.uint8((hsv[:,:,2]>200)&(hsv[:,:,1]<85))*255
        for x,y,w,h,area in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if 16<=w<=34 and 16<=h<=30 and .9<=w/h<=1.5:
                shape = np.uint8(cv2.resize(mask[y:y+h,x:x+w],(32,32),interpolation=cv2.INTER_AREA)>127)*255
                dilated = cv2.dilate(shape,np.ones((3,3),np.uint8))
                if (self.spike_dilated[shape>0]>0).mean()>=.92 and (dilated[self.spike>0]>0).mean()>=.92:
                    return [int(x+left),int(y),int(w),int(h)]
        return None

    def read(self, frame, roster, read_text):
        x0,y0,w,h = (self.roi[k] for k in ('x','y','width','height'))
        region = frame[y0:y0+h,x0:x0+w]
        if min(x0,y0)<0 or region.shape != (h,w,3):
            raise ValueError('Killfeed ROI outside frame')
        allowed = {p['agent'] for p in roster} or None
        def scan(index):
            images,keys,targets = [],[],[]
            row = region[index*40:index*40+40]
            victim = self.portrait(row[:,-120:],True,allowed=allowed)
            if victim is None:
                return None
            victim['box'][0] += w-120
            vx = victim['box'][0]
            killer = self.portrait(row[:,:max(1,vx-80)],False,allowed=allowed)
            environmental_spike = self.spike_box(row,0,vx) if killer is None else None
            if killer is None:
                if environmental_spike is None:
                    return None
                killer = dict(agent=None,score=None,box=[0,0,0,0])
            kx,ky,kw,kh = killer['box']
            if kx+kw >= vx-30:
                return None
            gun = self.weapon(row,max(0,kx+kw),vx) if environmental_spike is None else None
            spike = environmental_spike or (self.spike_box(row,max(0,kx+kw),vx) if gun is None else None)
            symbol = gun['box'] if gun else spike
            split_left = symbol[0] if symbol else (kx+kw+vx)//2
            split_right = symbol[0]+symbol[2] if symbol else split_left+25
            item = dict(row=index,roi_frame_xywh=[x0,y0+index*40,w,40],killer=actor(killer['agent'],'',roster),
                        victim=actor(victim['agent'],'',roster),assists=[],weapon=gun['name'] if gun else None,
                        weapon_score=gun['score'] if gun else None,damage_source='weapon' if gun else 'spike' if spike else 'unknown',
                        portrait_scores=dict(killer=killer['score'],victim=victim['score']))
            if environmental_spike:
                item['killer']['name']='Spike'
            for role, portrait, start, end in (('killer',killer,max(0,kx+kw),split_left),('victim',victim,split_right,max(0,vx))):
                if item[role]['player_id'] is None and portrait['agent'] is not None and end-start >= 8:
                    crop = cv2.cvtColor(cv2.cvtColor(row[:,start:end],cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR)
                    images.append(crop);keys.append(('killfeed',index,role));targets.append((item,role,portrait['agent']))
            # Assist portraits are half-height, left of the main killer portrait.
            assist_region = row[:23,:max(0,kx)].copy()
            for _ in range(4):
                if assist_region.shape[1]<25:
                    break
                assist = self.portrait(assist_region,False,'assist',allowed)
                if assist is None:
                    break
                ax,ay,aw,ah = assist['box']
                if ax < 0 or ax+aw > assist_region.shape[1]+3:
                    break
                if not any(a['agent']==assist['agent'] for a in item['assists']):
                    item['assists'].append(actor(assist['agent'],'',roster))
                assist_region[:,max(0,ax-2):min(assist_region.shape[1],ax+aw+2)]=0
            return item, images, keys, targets

        rows,images,keys,targets = [],[],[],[]
        for result in _row_workers.map(scan, range(h//40)):
            if result is not None:
                item, crops, fields, actors = result
                rows.append(item)
                images.extend(crops)
                keys.extend(fields)
                targets.extend(actors)
        if images:
            texts,scores,_ = read_text(images,keys)
            for (item,role,agent),text,score in zip(targets,texts,scores):
                if score is not None and score<.75:
                    text=''
                item[role] = actor(agent,text,roster)
        for item in rows:
            killer,victim = item['killer'],item['victim']
            if normalized(killer.get('name') or '') == 'me' and killer['agent'] == victim['agent']:
                item['killer'] = deepcopy(victim)
                killer = item['killer']
            same = killer.get('player_id') is not None and killer['player_id'] == victim.get('player_id')
            item['self_inflicted'] = same
            team = killer.get('team_id')
            item['assists'] = [actor(a['agent'],'',[p for p in roster if p['team_id']==team]) if team else a for a in item['assists']]
            item['assists'] = [a for a in item['assists'] if a.get('player_id') != killer.get('player_id') or a.get('player_id') is None]
            item['identity_complete'] = victim.get('player_id') is not None and (killer.get('player_id') is not None or killer['agent'] is None and item['damage_source']=='spike')
        return rows


class KillfeedTracker:
    def __init__(self):
        self.entries = {}
        self.map_epoch = None
        self.sequence = 0
        self.round_number = None

    def update(self, result, accepted):
        epoch = result['tracking']['map_epoch']
        if epoch != self.map_epoch:
            self.entries.clear()
            self.map_epoch = epoch
        number = result.get('round_clock',{}).get('round_number')
        if number is not None and number != self.round_number:
            self.entries.clear()
            self.round_number = number
        if not accepted:
            for state in self.entries.values():
                state['assists'] = {}
                if not state['emitted']:
                    state['count'] = 0
            return
        seen,occurrences = set(),{}
        for item in result.get('killfeed',[]):
            if not item['identity_complete']:
                continue
            pair = (item['killer']['player_id'],item['victim']['player_id'])
            occurrence = occurrences.get(pair,0)
            occurrences[pair] = occurrence+1
            key = (*pair,occurrence)
            seen.add(key)
            state = self.entries.setdefault(key,dict(count=0,emitted=False,missing=0,first_at_s=result['timestamp_s'],weapon=None,weapon_count=0,assists={},source=None,source_count=0))
            state['missing'] = 0
            if state['count']==0 and not state['emitted']:
                state['first_at_s'] = result['timestamp_s']
            state['count'] += 1
            gun = item['weapon']
            state['weapon_count'] = state['weapon_count']+1 if gun is not None and gun == state['weapon'] else int(gun is not None)
            state['weapon'] = gun
            source = item['damage_source']
            state['source_count'] = state['source_count']+1 if source == state['source'] else 1
            state['source'] = source
            assist_keys = {(a['agent'],a.get('player_id')) for a in item['assists']}
            state['assists'] = {key:state['assists'].get(key,0)+1 for key in assist_keys}
            confirmed_assists = [a for a in item['assists'] if state['assists'][(a['agent'],a.get('player_id'))]>=2]
            details_ready = state['weapon_count']>=2 or (source=='spike' and state['source_count']>=2)
            if state['count']>=2 and (details_ready or state['count']>=6) and len(confirmed_assists)==len(item['assists']) and not state['emitted']:
                event = {k:deepcopy(item[k]) for k in ('killer','victim','assists','self_inflicted','damage_source')}
                event['assists'] = deepcopy(confirmed_assists)
                event.update(type='killfeed_elimination',event_id=f'map{epoch}_kill{self.sequence}',timestamp_s=result['timestamp_s'],
                             first_observed_at_s=state['first_at_s'],round_number=result.get('round_clock',{}).get('round_number'),
                             map_name=result['tracking'].get('map_name'),weapon=gun if state['weapon_count']>=2 else None,
                             source='killfeed',assist_scope='visible_icons')
                if event['weapon'] is None and event['damage_source']=='weapon':
                    event['damage_source']='unknown'
                result['events'].append(event)
                state['emitted']=True
                state['event']=deepcopy(event)
                self.sequence+=1
            elif state['emitted']:
                event = state['event']
                known = {(a['agent'],a.get('player_id')) for a in event['assists']}
                additions = [a for a in confirmed_assists if (a['agent'],a.get('player_id')) not in known]
                if additions:
                    event = deepcopy(event)
                    event.update(type='killfeed_assists_updated',timestamp_s=result['timestamp_s'])
                    event['assists'].extend(deepcopy(additions))
                    result['events'].append(event)
                    state['event']=deepcopy(event)
        for key in list(self.entries):
            if key not in seen:
                state=self.entries[key]
                state['missing']+=1
                state['assists']={}
                if not state['emitted']:
                    state['count']=0
                if state['missing']>=4:
                    del self.entries[key]
