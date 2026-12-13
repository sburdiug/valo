"""File preview controls. HighGUI reports mouse positions in original frame pixels."""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


LEFT = {0x250000, 65361, 16777234}
RIGHT = {0x270000, 65363, 16777236}
WIDTH, BUTTON, TOP, ROW = 342, 156, 18, 44
ITEMS = (
    ("players", "Игроки", ""),
    ("trails", "Траектории", "T"),
    ("smokes", "Смоки", ""),
    ("utility", "Способности", ""),
    ("one_way", "Обзор one-way", "O"),
    ("linked_only", "Только агенты с ID", "F"),
    ("enlarged", "Карта 130%", "M"),
    ("tracking", "Трекинг карты", "G"),
)
KEYS = {ord(key.lower()): name for name, _, key in ITEMS if key}
KEYS.update({ord("l"): "menu", ord("u"): "objects"})


def seek_frames(capture, target, start, end, rate, source_fps):
    """Decode a short lead-in and the destination, respecting actual presentation times."""
    # Frame count / average FPS is only a seek hint. At EOF use the last actual PTS.
    count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    hint = min(target, (count-1)/source_fps) if count > 0 else target
    first = max(start, hint - min(2., 8/rate))
    if not capture.set(cv2.CAP_PROP_POS_MSEC, max(0., first-.1)*1000):
        return []
    frames = []
    tick = first
    last = None
    # The file may report a successful seek but never advance its timestamps.
    for _ in range(round(4*source_fps) + 2):
        ok, image = capture.read()
        if not ok:
            break
        pts = capture.get(cv2.CAP_PROP_POS_MSEC)/1000
        if pts > end:
            break
        if pts < first:
            continue
        # A later read may overshoot the requested interval or reach EOF.
        last = pts, image, int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        # Round to the nearest frame. Always rounding up drifts on a 59.94 Hz round trip.
        if pts >= target - .5/source_fps:
            break
        if pts >= tick:
            frames.append(last)
            tick += 1/rate
    else:
        return []
    if last is None:
        return []
    # At EOF the last good frame can already be in the lead-in.
    if frames and last[0]-frames[-1][0] < .5/rate:
        frames.pop()
    return [*frames, last]


def row_top(i):
    return 102 + i*ROW + (36 if i >= 6 else 0)


@dataclass
class Layers:
    menu: bool = False
    players: bool = True
    trails: bool = True
    smokes: bool = True
    utility: bool = True
    one_way: bool = False
    linked_only: bool = False
    enlarged: bool = False

    def toggle(self, action, pinned):
        if action in ("objects", "smokes", "utility", "one_way"):
            reveal = bool(pinned or self.linked_only)
            self.linked_only, pinned = False, None
            if action == "objects":
                self.smokes = self.utility = reveal or not (self.smokes and self.utility)
            else:
                setattr(self, action, reveal or not getattr(self, action))
        else:
            setattr(self, action, not getattr(self, action))
            if action in ("players", "linked_only"):
                pinned = None
        return pinned

    def hit(self, x, y, width):
        x, y = x - (width - WIDTH - 20), y - TOP
        if WIDTH-BUTTON <= x < WIDTH and 0 <= y < 46:
            return "menu"
        if self.menu:
            if 0 <= x < WIDTH and 56 <= y < row_top(len(ITEMS))+46:
                for i, (action, _, _) in enumerate(ITEMS):
                    if row_top(i) <= y < row_top(i)+ROW:
                        return action
                return "panel"
            return "menu"
        return None

    def paint(self, frame, tracking, pinned):
        values = tuple(getattr(self, name) for name, _, _ in ITEMS[:-1]) + (tracking,)
        panel, mask = panel_image(self.menu, values, bool(pinned))
        h, w = panel.shape[:2]
        x = frame.shape[1] - w - 20
        if x < 0 or TOP+h > frame.shape[0]:
            return
        target = frame[TOP:TOP+h, x:x+w]
        cv2.copyTo(panel, mask, target)


@lru_cache(maxsize=6)
def font(size, bold=False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"), "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


@lru_cache(maxsize=16)
def panel_image(opened, values, pinned):
    w = WIDTH if opened else BUTTON
    h = row_top(len(ITEMS))+46 if opened else 46
    image = Image.new("RGBA", (w, h))
    pen = ImageDraw.Draw(image)
    ink, muted, accent = "#F2F7FC", "#ACBACC", "#76E5C5"
    def label(x, y, text, size=18, color=ink, bold=False):
        pen.text((x,y), text, font=font(size,bold), fill=color, anchor="lm")
    x = w-BUTTON
    pen.rounded_rectangle((x,0,w-1,45), 12, "#101C28", accent if opened else "#8BA5B9")
    for dy in (0,5,10):
        pen.line([(x+15,17+dy),(x+25,12+dy),(x+35,17+dy),(x+25,22+dy),(x+15,17+dy)],accent,2)
    label(x+48,21,"Слои",20,bold=True)
    pen.rounded_rectangle((w-41,9,w-13,36),6,"#2A3E50")
    label(w-32,21,"L",16,accent,True)
    if opened:
        pen.rounded_rectangle((0,56,w-1,h-1),14,"#101C28","#547084")
        label(18,79,"ВИДИМОСТЬ   ·   ТРЕКИНГ " + ("ВКЛ." if values[-1] else "ВЫКЛ."),15,muted,True)
        label(18,row_top(6)-15,"КАРТА И РАСЧЁТ",15,muted,True)
        for i, ((name, title, key), on) in enumerate(zip(ITEMS, values)):
            y = row_top(i)+ROW//2
            hidden = (values[5] or pinned) and name in ("smokes","utility","one_way")
            label(18,y-1,title,18,muted if hidden else ink)
            if hidden:
                label(210,y-1,"скрыто",15,"#FFCC86")
            elif key:
                label(249,y-1,key,16,muted,True)
            pen.rounded_rectangle((277,y-12,323,y+12),12,accent if on else "#475668")
            cx = 311 if on else 289
            pen.ellipse((cx-8,y-8,cx+8,y+8),"#112336" if on else ink)
        pen.line((16,h-44,w-16,h-44),"#314559")
        label(18,h-23,"←  →   5 с     ·     U   смоки и способности",15,muted)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGBA2BGR), np.array(image.getchannel("A"))
