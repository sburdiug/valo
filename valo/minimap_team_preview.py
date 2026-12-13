"""Player colours and visibility gaps for the recording's minimap overlay."""
from math import dist

import cv2


PALETTES = {
    'team_a': ['#62eaff', '#b9f850', '#59a1ff', '#bb95ff', '#26e4a4'],
    'team_b': ['#ff655b', '#ffac30', '#fc65c7', '#ffed68', '#ffc5d4'],
}


def line(image, a, b, color, style):
    if style == 'solid':
        cv2.line(image, a, b, color, 1, cv2.LINE_AA)
        return
    length = dist(a, b)
    dash, period = (1, 5) if style == 'ability' else (4, 8)
    for offset in range(0, int(length), period):
        start, end = [tuple(round(x+(y-x)*d/length) for x,y in zip(a,b))
                      for d in (offset, min(offset+dash, length))]
        cv2.line(image, start, end, color, 1, cv2.LINE_AA)


class PlayerTrails:
    def __init__(self):
        self.epoch = None
        self.colors, self.teams = {}, {}
        self.segments, self.last, self.owners = {}, {}, {}

    def observe(self, routes, tracking, hud, reset):
        hud = hud or {}
        epoch = (hud.get('tracking') or {}).get('map_epoch')
        if epoch is not None and epoch != self.epoch:
            self.teams.clear()
            self.colors.clear()
            self.epoch = epoch
            reset = True
        if reset:
            self.segments.clear()
            self.last.clear()
            self.owners.clear()
        for p in sorted(hud.get('roster', ()), key=lambda p: (p.get('name') or '').casefold()):
            pid, team = p['player_id'], p['team_id']
            if team not in PALETTES or pid in self.colors:
                continue
            slot = list(self.teams.values()).count(team)
            if slot < len(PALETTES[team]):
                self.teams[pid] = team
                self.colors[pid] = tuple(bytes.fromhex(PALETTES[team][slot][1:])[::-1])
        dead = {p['confirmed'].get('player_id') for p in hud.get('players', ())
                if p.get('confirmed', {}).get('state') == 'dead'}
        dead.update((e.get('victim') or {}).get('player_id') for e in hud.get('events', ())
                    if e['type'] == 'killfeed_elimination')
        for pid in dead:
            self.last.pop(pid, None)
        if not tracking['tracked']:
            if tracking.get('skip_reason') == 'paused':
                self.last.clear()
            return
        for row in tracking['with_hud']:
            pid, key = row.get('player_id'), row['id']
            if row['kind'] != 'player' or pid not in self.colors:
                continue
            if row.get('end_reason') or pid in dead:
                self.last.pop(pid, None)
                continue
            if self.owners.get(key) != pid:
                self.owners[key] = pid
                self.segments[key] = []
                self.last.pop(pid, None)
            routes.colors[key] = self.colors[pid]
            if row['status'] != 'visible':
                continue
            point = routes.points[key][-1]
            old = self.last.get(pid)
            if old and old[0] == key:
                prev = old[1]
                dt = point.time-prev.time
                style = None
                if point.source == 'relocated_portrait' or (row.get('relocation_check') or {}).get('state') == 'matched':
                    style = 'ability'
                elif prev.time != routes.time or dt > routes.max_gap:
                    style = 'gap'
                elif point.connected and dist(prev.center, point.center) <= 17+45*dt:
                    style = 'solid'
                if style and prev.center != point.center:
                    self.segments[key].append((prev.center, point.center, style))
            self.last[pid] = key, point
