"""Temporal HUD checks for calibrated 1080p VCT broadcasts."""

from dataclasses import asdict, dataclass, replace

import cv2

from valo.detect_hud_presence import score_cards
from valo.hud_gate import PHASE_BY_MODE, round_text_mask
from valo.hud_numbers import NumericTemplates, spike_present
from valo.timeout_hud import TIMEOUT_MODES


PLAY = {"pre_round_hud", "live_hud", "1v1clutch_hud"}
STOPS = (*TIMEOUT_MODES, "round_win")
HZ = 4


@dataclass
class Sample:
    timestamp_s: float
    mode: str
    cards: int
    buy_cards: int
    map_candidate: str
    map_score: float
    map_margin: float
    left: str | None
    right: str | None
    timer: str | None
    spike: bool
    replay: bool = False
    timeout: bool = False


class Context:
    """Check current pixels over time. Do not equate HUD visibility with live play."""

    def __init__(self):
        self.last = None
        self.count = 0
        self.confirmed = False
        self.clock_since = None
        self.saw_tick = False
        self.last_timestamp = None
        self.previous = self.buy = self.marked = self.buy_clock = None
        self.pause_read = None
        self.round_end = None
        self.buy_after_win = self.transition_clock = None

    def buy_transition(self, s):
        """Old live cards can reappear while the new buy table slides in."""
        if s.mode == "round_win":
            self.buy_after_win, self.transition_clock = s, None
            return False
        end = self.buy_after_win
        if end is None:
            return False
        age = s.timestamp_s - end.timestamp_s
        live = s.mode in ("live_hud", "1v1clutch_hud")
        if (s.replay or s.spike or not (live or s.mode == "invalid_hud")
                or s.map_candidate == "unknown" or s.map_candidate != end.map_candidate
                or None in (s.left, s.right) or (s.left, s.right) != (end.left, end.right)
                or age > (2 if self.transition_clock is None else 3.5)
                or s.timer and not 25 <= seconds(s.timer) <= 30):
            self.buy_after_win = None
            return False
        if s.timer and (live or self.transition_clock is not None):
            self.transition_clock = s.timestamp_s
        if self.transition_clock is not None and s.timestamp_s - self.transition_clock > .55:
            self.buy_after_win = None
            return False
        return live and self.transition_clock is not None

    def interruption(self, s):
        """Check short broadcast cuts even on maps without a registered minimap."""
        p = self.previous
        self.previous = s
        if not p or not 0 < s.timestamp_s - p.timestamp_s <= 1.5 / HZ:
            p = self.buy = self.marked = self.buy_clock = None
        # A wipe can cover ROUND WIN before the old player panels disappear.
        end = self.round_end
        if (p and end and s.timestamp_s - end.timestamp_s <= 3 / HZ + .05
                and s.mode in ("live_hud", "1v1clutch_hud") and not (s.replay or s.timer or s.spike)
                and s.map_candidate != "unknown" and s.map_candidate == end.map_candidate
                and s.left is not None and s.right is not None and (s.left, s.right) == (end.left, end.right)):
            return "round_exit"
        self.round_end = s if s.mode == "round_win" else None
        if s.mode in STOPS:
            self.buy_clock = self.buy = self.marked = None
            return s.mode
        if s.replay:
            self.marked = s
            self.buy_clock = None
            return "replay"

        score = (s.left, s.right)
        if s.mode == "pre_round_hud" and None not in score and not s.spike:
            self.marked = None
            if p and p.mode == s.mode and (p.left, p.right) == score:
                self.buy = s
            else:
                self.buy = None
            if (not s.timer and self.buy_clock and self.pause_read is not None
                    and (self.buy_clock.left, self.buy_clock.right) == score
                    and (s.timeout or s.timestamp_s - self.pause_read <= .55)):
                return "frozen_buy_clock"
            if (not s.timer or not self.buy_clock
                    or (self.buy_clock.left, self.buy_clock.right, self.buy_clock.timer) != (*score, s.timer)):
                self.buy_clock = s
                self.pause_read = None
            elif s.timestamp_s - self.buy_clock.timestamp_s > 1.30:
                self.pause_read = s.timestamp_s
                return "frozen_buy_clock"
        else:
            self.buy_clock = None
        if s.mode in ("live_hud", "1v1clutch_hud") and None not in score:
            # The first frames after the sponsored cut already show the old
            # round, while the wordmark is still sliding onto the screen.
            if self.buy and int(s.left) + int(s.right) < int(self.buy.left) + int(self.buy.right):
                if (self.marked and s.timestamp_s - self.marked.timestamp_s <= .55
                        and score == (self.marked.left, self.marked.right)):
                    return "replay_animation"
                if .5 <= s.timestamp_s - self.buy.timestamp_s <= 2.5:
                    return "replay_score_rollback"
            self.buy = None
        return None

    def update(self, s):
        if not self.previous or not 0 < s.timestamp_s - self.previous.timestamp_s <= 1.5 / HZ:
            self.buy_after_win = None
        entering_buy = self.buy_transition(s)
        # Keep accumulating map/clock evidence even when the cards are stale.
        state = self.clock_state(s)
        return ("buy_transition", "buy_transition") if entering_buy else state

    def clock_state(self, s):
        reason = self.interruption(s)
        if reason:
            self.last = None
            self.confirmed = False
            if reason == "round_exit":
                return "round_exit", reason
            return ("paused" if reason == "frozen_buy_clock" else "stop"), reason

        prev = self.last
        if prev and (not 0 < s.timestamp_s - self.last_timestamp <= 1.5 / HZ
                     or s.timestamp_s - prev.timestamp_s > 3 / HZ + .05):
            prev = None
            self.confirmed = False

        self.last_timestamp = s.timestamp_s
        # A visible contradiction outweighs unreadable fields on the same frame.
        changed = prev and (
            (s.map_candidate != "unknown" and s.map_candidate != prev.map_candidate)
            or (s.left is not None and s.left != prev.left)
            or (s.right is not None and s.right != prev.right)
        )
        reason = "start"
        if prev:
            if changed:
                reason = "map_or_score_changed"
            elif (s.timer or s.spike) and s.spike != prev.spike:
                reason = "clock_type_changed"
            elif s.timer and not 0 <= seconds(prev.timer) - seconds(s.timer) <= 1:
                reason = "timer_jump"
            elif s.timer and s.timer == prev.timer and s.timestamp_s - self.clock_since > 1.25:
                reason = "timer_frozen"
            else:
                reason = "consistent"

        # Unreadable fields can preserve context, never override a visible contradiction.
        if s.map_candidate == "unknown" or None in (s.left, s.right) or not (s.timer or s.spike):
            if self.confirmed and reason == "consistent" and s.timestamp_s - prev.timestamp_s <= 2 / HZ + .05:
                return "hold", "incomplete"
            self.last = None
            self.confirmed = False
            return "unknown", "incomplete" if reason in ("start", "consistent") else reason

        if reason != "consistent":
            self.count = 1
            self.saw_tick = False
            self.confirmed = False
            self.clock_since = s.timestamp_s
        else:
            self.count += 1
            if s.timer != prev.timer:
                self.saw_tick = True
                self.clock_since = s.timestamp_s
            if self.count >= 3 and (self.saw_tick or s.spike):
                self.confirmed = True
        self.last = s
        return ("confirmed" if self.confirmed else "pending"), reason


def seconds(timer):
    minutes, value = timer.split(":")
    return int(minutes) * 60 + int(value)


def compare(s, context):
    if context == "buy_transition":
        return "candidate_without_cards"
    if context in ("paused", "round_exit"):
        return context
    if context == "stop":
        return "stop" if s.mode in STOPS else "replay"
    if s.mode == "invalid_hud":
        return "candidate_without_cards" if context == "confirmed" else "skip"
    if s.mode in PLAY and s.map_candidate == "unknown" and s.left is None and s.right is None and not (s.timer or s.spike):
        # Broadcast transitions can cover the entire header before the buy table fades.
        if s.mode == "pre_round_hud" and s.buy_cards == 10:
            return "review_buy_cards"
        return "review_cards_only"
    return "keep"


def lime_text(image):
    return cv2.inRange(image, (0, 164, 132), (156, 255, 255))


def vertical_replay(mask):
    # EMEA Kickoff: vertical INSTANT REPLAY and HIGHLIGHTS share the same strip.
    if cv2.countNonZero(mask) < 4000:
        return False
    letters = cv2.connectedComponentsWithStats(mask)[2][1:]
    tops = [y for x, y, w, h, area in letters
            if abs(x-20) <= 6 and 24 <= w <= 38 and 8 <= h <= 54 and area >= 200]
    for required, starts in ((10, (56, 90, 134, 170, 208, 244, 295, 334, 376, 414, 453, 492, 532)),
                             (8, (130, 168, 208, 248, 288, 302, 338, 378, 418, 432))):
        if sum(any(abs(y-start) <= 6 for y in tops) for start in starts) >= required:
            return True
    return False


def banner_letters(mask):
    if cv2.countNonZero(mask) < 1800:
        return []
    letters = cv2.connectedComponentsWithStats(mask)[2][1:]
    return [x for x, y, w, h, area in letters
            if abs(y-35) <= 5 and 8 <= w <= 61 and 24 <= h <= 35 and area >= 185]


def kickoff_banner(frame):
    def matches(lefts, starts, required):
        return sum(any(abs(x-start) <= 6 for x in lefts) for start in starts) >= required

    lime = banner_letters(lime_text(frame[219:305, 749:1170]))
    if matches(lime, (52, 91, 131, 170, 210, 260, 318, 332), 7):
        return "round_win"
    if matches(lime, (60, 94, 128, 163, 221, 256, 291, 327), 7):
        return "flawless"
    if len(lime) == 3 and matches(lime, (154, 196, 235), 3):
        return "ace"
    white = round_text_mask(frame, dict(x=749, y=219, width=421, height=86))
    if matches(banner_letters(white), (97, 136, 171, 210, 249, 288), 5):
        return "clutch"
    return None


def kickoff_timeout(frame):
    # shortcut: calibrated to the 1080p EMEA TIMEOUT word; recheck other layouts.
    mask = round_text_mask(frame, dict(x=840, y=200, width=240, height=60))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    lefts = [x for x, y, w, h, area in stats
             if abs(y-13) <= 3 and 29 <= h <= 36 and 17 <= w <= 39 and area >= 300]
    return all(any(abs(x-start) <= 3 for x in lefts) for start in (15, 42, 66, 109, 137, 171, 200))


def replay_present(frame):
    if vertical_replay(lime_text(frame[240:840, 1824:1920])):
        return True
    mask = round_text_mask(frame, dict(x=1535, y=975, width=330, height=98))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    # Two REPLAY designs and the larger sponsored CLUTCH replay in the bottom right.
    # The round-end CLUTCH in the centre of the video is a separate signal.
    for top, lo, hi, starts in ((17, 27, 36, (52, 102, 143, 190, 226, 269)),
                               (53, 27, 36, (57, 86, 113, 141, 164, 191)),
                               (16, 38, 45, (15, 70, 118, 173, 227, 281))):
        letters = [x for x, y, w, h, area in stats if abs(y-top) <= 4 and lo <= h <= hi and 18 <= w <= 54 and area >= 250]
        if sum(any(abs(x-left) <= 6 for x in letters) for left in starts) >= 5:
            return True
    return False


def context_result(hud, evidence, last_replay_s=None):
    """Keep gap observations free of held rosters, events and extrapolated clocks."""
    if hud['mode'] in ('invalid_hud', 'context_only'):
        hud = {key: hud[key] for key in ('timestamp_s', 'mode', 'phase', 'map_name', 'status',
                                         'players', 'scoreboard', 'killfeed', 'killfeed_status')}
        hud['events'] = []
    elif last_replay_s is not None:
        # A charge changed somewhere between the two HUD reads. It cannot
        # timestamp a fresh minimap search on the first frame back on air.
        for event in hud.get("events", ()):
            before, after = event.get("previous_observed_at_s"), event.get("first_observed_at_s")
            if before is not None and after is not None and before < last_replay_s < after:
                event["crosses_replay"] = True
    hud['hud_context'] = evidence
    return hud


class ContextFilter:
    def __init__(self, gate, analyzer):
        self.gate = gate
        self.rois = analyzer.scoreboard_rois
        self.shape = analyzer.frame_shape
        self.reader = analyzer.recognizer.numbers if analyzer.recognizer else NumericTemplates()
        self.context = Context()
        self.last_replay_s = None

    def apply(self, frame, obs):
        sample = self.measure(frame, obs)
        banner = kickoff_banner(frame) if not sample.replay and obs.mode not in STOPS else None
        if banner:
            scores = score_cards(frame, self.gate.rois, self.gate.hud_templates)
            slots = tuple(i for i, score in enumerate(scores) if score >= self.gate.hud_threshold)
            # During the exit animation partial cards look like dead players.
            stable = len(slots) >= max(8, self.gate.minimum_cards)
            obs = replace(obs, mode="round_win", phase=PHASE_BY_MODE["round_win"],
                          cards_present=len(slots), visible_slots=slots if stable else (), round_end_type=banner,
                          minimap_roi=self.gate.standard_minimap_roi if stable else None)
        current = sample if sample.mode == obs.mode else replace(sample, mode=obs.mode)
        state, reason = self.context.update(current)
        decision = compare(current, state)
        if decision == "replay":
            self.last_replay_s = sample.timestamp_s
        details = dict(asdict(sample), context=state, reason=reason, decision=decision)
        if decision in ("review_cards_only", "replay", "paused", "round_exit"):
            obs = replace(obs, mode="invalid_hud", phase=PHASE_BY_MODE["invalid_hud"],
                          minimap_roi=None, map_candidate="unknown", map_name="unknown")
        elif decision == "candidate_without_cards":
            obs = replace(obs, mode="context_only", phase="UNKNOWN", minimap_roi=self.gate.standard_minimap_roi,
                          map_candidate=sample.map_candidate, map_top_score=sample.map_score, map_margin=sample.map_margin)
        return obs, details

    def measure(self, frame, obs):
        if frame.shape[:2] != self.shape:
            raise ValueError(f"Expected {self.shape[::-1]} for this layout")
        if obs.mode in ("live_hud", "1v1clutch_hud"):
            label, top, margin = obs.map_candidate, obs.map_top_score, obs.map_margin
        else:
            x, y, w, h = self.gate.standard_minimap_roi
            prediction = self.gate.map_identifier.predict(frame[y:y+h, x:x+w])
            label, top, margin = prediction.label, prediction.top_score, prediction.margin

        def crop(field):
            roi = self.rois[field]
            x, y, w, h = (roi[k] for k in ("x", "y", "width", "height"))
            return frame[y:y+h, x:x+w]

        timer_crop = crop("round_timer")
        timer = self.reader.read(timer_crop, "round_timer")
        return Sample(obs.timestamp_s, obs.mode, obs.cards_present, obs.pre_round_cards_present,
                      label, top, margin, self.reader.read(crop("left_score"), "left_score"),
                      self.reader.read(crop("right_score"), "right_score"), timer,
                      timer is None and spike_present(timer_crop), replay_present(frame),
                      obs.mode == "pre_round_hud" and kickoff_timeout(frame))
