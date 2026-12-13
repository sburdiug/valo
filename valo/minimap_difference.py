"""Find foreground objects on a calibrated 389 x 390 broadcast minimap."""
from pathlib import Path
from math import dist

import cv2
import numpy as np

from valo.minimap_crop import map_crop_mask
from valo.minimap_static import BroadcastOverlay
from valo.minimap_synthetic import agent_portraits, available_maps, png_background, read_image


def clear_team_portrait(candidate, *, allow_carrier=False):
    agent = candidate.get("agent")
    team = candidate.get("team")
    if (not agent or team not in (1, 2) or candidate.get("source") != "both_detectors"
            or candidate.get("heatmap_team") != team or "original_team" in candidate
            or (candidate.get("appearance_method") not in ("team_ring", "observer_halo")
                and not (allow_carrier and candidate.get("appearance_method") == "carrier_badge"))):
        return False
    scores = candidate.get("agent_scores", {})
    best = scores.get(agent, 0)
    runner_up = max((value for name, value in scores.items() if name != agent), default=best)
    return (best >= .64 and best-runner_up >= .065) or (best >= .52 and best-runner_up >= .19)


def overlay_instead_of_face(image, player, changed=None):
    """Reject weak matches on static walls, white glyphs and bright map transitions."""
    best = max(player["agent_scores"].values(), default=0)
    if best >= .64:
        return False
    x, y = player["center"]
    face = image[y-5:y+6, x-5:x+6]
    if face.shape[:2] != (11, 11):
        return False
    # Tinted walls can resemble a portrait on an almost unchanged background.
    # A strong peak still supports a faint face during an overlap.
    if (changed is not None and player.get("source") == "heatmap" and best < .45
            and player["log_odds"] < 8.5
            and cv2.countNonZero(changed[y-5:y+6, x-5:x+6]) < 40):
        _, spread = cv2.meanStdDev(cv2.cvtColor(face, cv2.COLOR_BGR2YCrCb))
        if spread[1:].max() < 10:
            return True
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    bright = np.count_nonzero(gray >= 210)
    return bright >= 61 or (bright >= 12 and np.count_nonzero(gray <= 50) >= 32)


def signature_mask(changed, candidates):
    """Display support for source-colour objects. Detection uses the original residual."""
    # A lone changed pixel with no 8-connected neighbour is usually compression noise.
    neighbours = cv2.boxFilter(changed, cv2.CV_16U, (3, 3), normalize=False)
    result = changed.copy()
    result[neighbours <= 255] = 0
    portraits = np.zeros_like(changed)
    walls = np.zeros_like(changed)
    centers = []
    for candidate in candidates:
        if candidate['kind'] == 'player' and candidate.get('agent'):
            center = tuple(candidate['center'])
            centers.append(center)
            cv2.circle(portraits, center, 6, 255, -1)
        elif candidate.get('subtype') == 'wall-like':
            for start, end in candidate.get('visible_segments', ()):
                cv2.line(walls, start, end, 255, max(2, round(candidate.get('width_px', 5)))+2)
    cv2.copyTo(changed, walls, result)
    # Bridge small holes in a recognized face. The renderer copies the actual BGR there.
    closed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5)))
    cv2.copyTo(closed, portraits, result)
    # A neutral face can match the floor even when its surrounding rim is visible.
    core = cv2.circle(np.zeros((15, 15), np.uint8), (7, 7), 6, 255, -1)
    for x, y in centers:
        if not (7 <= x < result.shape[1]-7 and 7 <= y < result.shape[0]-7):
            continue
        patch = result[y-7:y+8, x-7:x+8]
        contours, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = cv2.drawContours(np.zeros_like(patch), contours, -1, 255, cv2.FILLED)
        cv2.copyTo(filled, core, patch)
    return result


def portrait_detail(image):
    """Suppress background gradients while retaining small facial features."""
    return cv2.addWeighted(image, .85, cv2.GaussianBlur(image, (7, 7), 1.6), -.68, 96)


def descriptors(patches):
    """Normalized portrait texture is insensitive to local cast and brightness."""
    pixels = np.asarray(patches, np.float32).reshape(len(patches), -1, 3)
    channels = np.ascontiguousarray(pixels.transpose(0, 2, 1))
    channels -= channels.mean(axis=2, keepdims=True)
    pixels = channels.reshape(len(channels), -1)
    return pixels / np.maximum(np.linalg.norm(pixels, axis=1, keepdims=True), 1.0)


def wall_observations(image, hsv, foreground, contrast, teleport_lines=None):
    """Find narrow team-colored ridges and bridge gaps along the same straight line."""
    h, w = foreground.shape
    hue, sat, value = cv2.split(hsv)
    blue, green, red = cv2.split(image.astype(np.int16))
    colors = (((hue >= 65) & (hue <= 107), green - red, 52),
              ((hue <= 11) | (hue >= 165), red - (blue + green) // 2, 100))
    marked = np.zeros_like(foreground)
    objects = []
    for line_color, (hue_mask, strength, strong_chroma) in zip(("teal", "red"), colors):
        seed = (foreground != 0) & (contrast >= 7) & hue_mask & (sat >= 55) & (value >= 60)
        if line_color == "teal" and teleport_lines is not None:
            marked[teleport_lines & hue_mask] = 255
            seed[teleport_lines] = False
        mask = np.uint8(seed & (strength >= strong_chroma)) * 255
        # Wide tinted surfaces can generate hundreds of parallel Hough votes.
        wide = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        lines = cv2.HoughLinesP(mask-wide, 1, np.pi/180, threshold=25,
                                minLineLength=35, maxLineGap=14)
        if lines is None:
            continue
        lines = lines.reshape(-1, 4)
        lengths = np.linalg.norm(lines[:, 2:] - lines[:, :2], axis=1)
        claimed = np.zeros_like(foreground)
        for index in np.argsort(lengths)[::-1]:
            start = lines[index, :2]
            end = lines[index, 2:]
            mid = (start+end)//2
            if claimed[mid[1], mid[0]] and claimed[start[1], start[0]] and claimed[end[1], end[0]]:
                continue
            direction = (end-start) / lengths[index]
            normal = np.array([-direction[1], direction[0]])
            distance = np.arange(-90, int(lengths[index])+91)
            center = start + distance[:, None]*direction
            offsets = np.array([-7, -5, -2, 0, 2, 5, 7])
            samples = np.rint(center[:, None, :] + offsets[None, :, None]*normal).astype(int)
            valid = ((samples[:,:,0] >= 0) & (samples[:,:,0] < w)
                     & (samples[:,:,1] >= 0) & (samples[:,:,1] < h)).all(axis=1)
            sx = samples[:,:,0].clip(0, w-1)
            sy = samples[:,:,1].clip(0, h-1)
            values = strength[sy, sx]
            middle = values[:, 2:5].max(axis=1)
            side = np.maximum(values[:, :2].mean(axis=1), values[:, 5:].mean(axis=1))
            supported = (valid & (middle-side >= 15) &
                         seed[sy[:, 2:5], sx[:, 2:5]].any(axis=1))
            indices = np.flatnonzero(supported)
            # First remove short specks from player rings. Then connect visible
            # runs across players, icons or gaps in the map footprint.
            runs = [r for r in np.split(indices, np.where(np.diff(indices) > 4)[0]+1)
                    if len(r) >= 5]
            if not runs:
                continue
            gaps = [j for j in range(1, len(runs)) if runs[j][0]-runs[j-1][-1] > 34]
            for first, last in zip([0, *gaps], [*gaps, len(runs)]):
                group = runs[first:last]
                lo, hi = group[0][0], group[-1][-1]
                if hi-lo < 52 or sum(map(len, group)) < max(33, (hi-lo)*0.52):
                    continue
                if np.count_nonzero(middle[np.concatenate(group)] >= strong_chroma) < 30:
                    continue
                pixels = np.rint(center[lo:hi+1]).astype(int)
                if np.mean(claimed[pixels[:,1], pixels[:,0]] != 0) > 0.90:
                    continue
                segments = [np.rint(center[[r[0],r[-1]]]).astype(int).tolist() for r in group]
                p1, p2 = pixels[0].tolist(), pixels[-1].tolist()
                cv2.line(claimed, p1, p2, 255, 11)
                if p2 < p1:
                    p1, p2 = p2, p1
                    segments = [[b, a] for a, b in reversed(segments)]
                x, y = np.minimum(p1, p2)
                bw, bh = np.abs(np.subtract(p1, p2)) + 1
                objects.append({"kind": "ability", "subtype": "wall-like",
                                "line_color": line_color,
                                "center": pixels[len(pixels)//2].tolist(),
                                "bbox": list(map(int,(x,y,bw,bh))), "endpoints": [p1,p2],
                                "visible_segments": segments,
                                "width_px": int(np.clip(round(
                                    2*seed[sy[np.concatenate(group),2:5],
                                           sx[np.concatenate(group),2:5]].sum(axis=1).mean()), 1, 7)),
                                "team": None, "agent": None, "agent_scores": {}})
    kept = []
    claimed = np.zeros_like(foreground)
    for wall in sorted(objects, key=lambda ob: -np.linalg.norm(np.diff(ob["endpoints"], axis=0))):
        a, b = np.array(wall["endpoints"])
        samples = np.rint(np.linspace(a, b, 21)).astype(int)
        if np.mean(claimed[samples[:,1], samples[:,0]] > 0) > 0.55:
            continue
        kept.append(wall)
        cv2.line(claimed, a, b, 255, 9)
        for start, end in wall["visible_segments"]:
            cv2.line(marked, start, end, 255, wall["width_px"]+4)
    return kept, marked


def sampling_grid(radius):
    """Sample both broadcast icon sizes around neighboring centers in one remap."""
    shifts = np.arange(-radius, radius+1)
    dy, dx, scale = np.meshgrid(shifts, shifts, [1.0, 13/11], indexing="ij")
    yy, xx = np.mgrid[-5:6, -5:6]
    scale = scale.ravel()[:, None, None]
    dx, dy = dx.ravel(), dy.ravel()
    sample_x = (dx[:, None, None] + scale*xx).reshape(-1, 11).astype(np.float32)
    sample_y = (dy[:, None, None] + scale*yy).reshape(-1, 11).astype(np.float32)
    return dx, dy, sample_x, sample_y


PLAYER_DETECTORS = ("classical", "heatmap-cpu", "heatmap-cuda", "hybrid-cpu", "hybrid-cuda")


def detector_factory(backend):
    if backend == "classical":
        return DifferenceDetector
    if backend not in PLAYER_DETECTORS:
        raise ValueError(f"Unknown player detector {backend}")
    from functools import partial
    from valo.minimap_heatmap import LearnedProposals, MODEL
    method, device = backend.split("-")
    return partial(DifferenceDetector, player_model=LearnedProposals(MODEL, device), hybrid=method == "hybrid")


class DifferenceDetector:
    def __init__(self, map_name, player_model=None, hybrid=False):
        if map_name not in available_maps():
            raise ValueError(f"No aligned minimap for {map_name!r}")
        self.map_name = map_name
        self.player_model = player_model
        self.hybrid = hybrid
        png = read_image(Path("data/reference/map_png/aligned") / f"{map_name}.png",
                         cv2.IMREAD_UNCHANGED)
        self.reference, footprint = png_background(png)
        self.footprint = footprint != 0
        self.broadcast = BroadcastOverlay(map_name, png)
        self.mask = map_crop_mask(map_name, *self.reference.shape[:2])
        self.ideal = cv2.cvtColor(self.reference, cv2.COLOR_BGR2YCrCb)
        self.gray_reference = self.ideal[:, :, 0].copy()
        edges = cv2.Canny(self.reference, 22, 65)
        self.static_edges = cv2.dilate(edges, np.ones((5, 5), np.uint8))
        sample = self.reference[::4, ::4]
        self.neutral_walls = ((self.static_edges[::4, ::4] != 0) & (sample.mean(2) > 90)
                              & (np.ptp(sample, axis=2) < 10))
        bank = agent_portraits()
        self.names = [entry["agent"] for entry in bank[1]]
        self.templates = {}
        self.detail_templates = {}
        yy, xx = np.mgrid[-5:6, -5:6]
        self.badge_visible = yy - xx < 2
        badge_templates, upper_templates = [], []
        for team, roster in bank.items():
            patches = []
            fine = []
            for entry in roster:
                raw = entry["sprite"][:, :, :3]
                face = raw[3:14, 3:14]
                detail = portrait_detail(raw)[3:14, 3:14]
                fine.extend([detail, cv2.flip(detail, 1)])
                patches.extend([face, cv2.flip(face, 1)])
            self.templates[team] = descriptors([cv2.resize(face, (7, 7), interpolation=cv2.INTER_AREA)
                                                 for face in patches])
            fine = np.stack(fine)
            self.detail_templates[team] = descriptors(fine)
            badge_templates.append(descriptors(fine[:, self.badge_visible]))
            upper_templates.append(descriptors(fine[:, :7]))
        self.full_bank = [self.detail_templates[team].T for team in (1, 2)]
        self.badge_bank = [bank.T for bank in badge_templates]
        self.upper_bank = [bank.T for bank in upper_templates]
        y, x = np.ogrid[-9:10, -9:10]
        annulus = ((x*x + y*y >= 36) & (x*x + y*y <= 73)).astype(np.float32)
        self.annulus = annulus / annulus.sum()

        y, x = np.mgrid[-13:14, -13:14]
        radius = np.hypot(x, y)
        self.observer_sectors = (np.floor((np.arctan2(y, x) + np.pi) * (6 / np.pi)).astype(np.uint8) % 12)
        self.observer_rim = (radius >= 6.5) & (radius <= 10.5)
        self.observer_inner = radius < 5
        self.observer_outer = (radius >= 11) & (radius <= 13)

        self.offset_x, self.offset_y, self.sample_x, self.sample_y = sampling_grid(2)
        (self.wide_offset_x, self.wide_offset_y,
         self.wide_sample_x, self.wide_sample_y) = sampling_grid(4)

    def _local_contrast(self, image):
        # Remove slowly varying broadcast tint after subtracting the aligned ideal.
        observed = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        residual = cv2.addWeighted(observed, 0.5, self.ideal, -0.5, 128)
        local = cv2.absdiff(residual, cv2.blur(residual, (23, 23)))
        y, cr, cb = cv2.split(local)
        return y, cv2.max(cr, cb)

    def _foreground_and_chroma(self, image):
        y, chroma = self._local_contrast(image)
        changed = (chroma >= 7) | ((y >= 17) & (self.static_edges == 0))
        changed &= self.mask
        return self.broadcast.clean(image, np.uint8(changed)*255), chroma

    def display_signatures(self, image, changed, candidates):
        signatures = signature_mask(changed, candidates)
        # A partial match has verified these source pixels even over masked static artwork.
        for player in candidates:
            if player.get("source") != "exposed_portrait" or "covering_centers" not in player:
                continue
            x, y = player["center"]
            yy, xx = np.ogrid[y-5:y+6, x-5:x+6]
            visible = (xx-x)**2 + (yy-y)**2 <= 5**2
            for u, v in player["covering_centers"]:
                visible &= (xx-u)**2 + (yy-v)**2 >= 9**2
            signatures[y-5:y+6,x-5:x+6][visible] = 255
        centers = [c["center"] for c in candidates if c["kind"] == "player" and clear_team_portrait(c)]
        if centers:
            portraits = np.zeros_like(changed)
            for center in centers:
                cv2.circle(portraits, tuple(center), 5, 255, -1)
            y, chroma = self._local_contrast(image)
            # Recover strong source detail suppressed by static artwork only inside a verified face.
            restore = (portraits != 0) & self.footprint & (changed == 0) & ((y >= 17) | (chroma >= 7))
            signatures[restore] = 255
        signatures[~self.footprint] = 0
        return signatures

    def foreground(self, image):
        # A player icon may extend outside a walkable polygon. Keep its context for portrait matching,
        # but exclude the broadcast beneath the padded crop from all scene measurements.
        bounded = self.reference.copy()
        cv2.copyTo(image, self.footprint.astype(np.uint8), bounded)
        changed = self._foreground_and_chroma(bounded)[0]
        changed[~self.footprint] = 0
        return changed

    def _player_cues(self, changed, hue, saturation, value, texture, ring_maps, center_mask=None):
        # The carried-spike badge usually covers the lower-left side of the face.
        lime = ((hue >= 22) & (hue <= 45) & (saturation >= 145)
                & (value >= 110) & (changed != 0))
        lime = cv2.morphologyEx(lime.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, _, stats, centers = cv2.connectedComponentsWithStats(lime)
        for (_, _, width, height, area), (x, y) in zip(stats[1:], centers[1:]):
            if 12 <= area <= 130 and 4 <= width <= 17 and 4 <= height <= 17:
                yield round(x) + 6, round(y) - 5, "carrier_badge"

        # Spectator highlights can replace the team-colored rim with pale pixels.
        local_value = cv2.blur(value, (17, 17)).astype(np.int16)
        light = (value >= 145) & (value > local_value + 15) & (saturation <= 105) & (changed != 0)
        halo = cv2.filter2D(light.astype(np.float32), -1, self.annulus)
        ring = cv2.max(ring_maps[1], ring_maps[2])
        for response, minimum, cue in ((halo, .17, "observer_halo"),
                                       (ring, .35, "partial_portrait"),
                                       (texture, .008, "portrait_texture")):
            if center_mask is not None:
                response = np.where(center_mask, response, 0)
            peaks = (response >= minimum) & (response >= cv2.dilate(response, np.ones((9, 9), np.uint8)))
            if cue == "portrait_texture":
                peaks &= cv2.blur(changed, (11, 11)) >= 45
            _, _, _, centers = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
            for x_float, y_float in centers[1:]:
                x, y = round(x_float), round(y_float)
                if cue == "observer_halo" and texture[y, x] <= .0018:
                    continue
                if cue == "partial_portrait" and texture[y, x] <= .004:
                    continue
                yield x, y, cue

    def _supplemental_players(self, cues, filtered, texture, ring_maps, proposals):
        height, width = texture.shape
        accepted = [item["center"] for _, item in proposals]
        for x, y, cue in cues:
            if x < 8 or y < 8 or x >= width - 8 or y >= height - 8 or texture[y, x] < .001:
                continue
            if any((u-x)**2 + (v-y)**2 < 100 for u, v in accepted):
                continue
            pixels = cv2.remap(filtered, self.wide_sample_x + x, self.wide_sample_y + y,
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 11, 11, 3)
            if cue == "carrier_badge":
                queries = descriptors(pixels[:, self.badge_visible])
                banks = self.badge_bank
            else:
                queries = descriptors(pixels)
                banks = self.full_bank
            scores_by_team = []
            for bank in banks:
                matches = queries @ bank
                scores_by_team.append(np.maximum(matches[:, ::2], matches[:, 1::2]))
            if cue == "partial_portrait":
                # Partial evidence contributes at most .10 to a full-face match.
                # Other positions cannot win, even with a perfect upper-face match.
                ceiling = max(scores.max() for scores in scores_by_team)
                strong = np.maximum(scores_by_team[0].max(axis=1),
                                    scores_by_team[1].max(axis=1)) >= ceiling - .100001
                upper = descriptors(pixels[strong, :7])
                for scores, bank in zip(scores_by_team, self.upper_bank):
                    matches = upper @ bank
                    upper_scores = np.maximum(matches[:, ::2], matches[:, 1::2])
                    full = scores[strong]
                    scores[strong] = np.maximum(full, np.minimum(upper_scores - .035, full + .10))
            scores = np.maximum(*scores_by_team)
            position, best = np.unravel_index(scores.argmax(), scores.shape)
            cx = x + int(self.wide_offset_x[position])
            cy = y + int(self.wide_offset_y[position])
            if cx < 5 or cy < 5 or cx >= width-5 or cy >= height-5:
                continue
            rank = scores[position]
            score = float(rank[best])
            margin = score - float(np.partition(rank, -2)[-2])
            teal, red = ring_maps[1][cy, cx], ring_maps[2][cy, cx]
            rim = max(teal, red)
            if cue == "carrier_badge":
                supported = score >= .51 and margin >= .08
            elif cue == "observer_halo":
                supported = score >= .56 and margin >= .11
            elif cue == "portrait_texture":
                supported = score >= .70 and margin >= .14 and rim >= .07
            else:
                supported = ((score >= .65 and margin >= .15)
                             or (rim >= .36 and score >= .50 and margin >= .10))
            if supported:
                proposals.append((score, {
                    "center": [cx, cy], "bbox": [cx-8, cy-8, 17, 17], "kind": "player",
                    "team": (1 if teal >= red else 2) if rim > .015 else None, "appearance_method": cue,
                    "agent": self.names[best] if score >= .61 or margin >= .18 else None,
                    "agent_scores": dict(zip(self.names, map(float, rank))),
                }))
                accepted.append([cx, cy])

    def _resembles_artwork(self, item, image, gray, reference_veto=True):
        x, y = item["center"]
        rank = np.fromiter(item["agent_scores"].values(), np.float32)
        score = float(rank.max())
        if score >= .70:
            return False
        if score < .56 and score - np.partition(rank, -2)[-2] < .035:
            return True
        if score < .62:
            # Solid two-tone symbols and compressed straight edges contain
            # fewer independent color variations than a textured face.
            pixels = image[y-5:y+6, x-5:x+6].reshape(-1, 3).astype(np.float32)
            pixels -= pixels.mean(axis=0)
            spectrum = np.linalg.eigvalsh(pixels.T @ pixels / len(pixels))
            if spectrum[0] < 1.5**2 or spectrum[1] < 5**2:
                return True
        if reference_veto and 7 <= x < gray.shape[1]-7 and 7 <= y < gray.shape[0]-7:
            ideal = self.gray_reference[y-7:y+8, x-7:x+8]
            current = gray[y-5:y+6, x-5:x+6]
            return cv2.matchTemplate(ideal, current, cv2.TM_CCOEFF_NORMED).max() >= .72
        return False



    def player_candidates(self, image, changed, locked=()):
        if self.player_model is None:
            return self.classical_players(image, changed, locked)
        secondary = [] if self.hybrid else None
        players = self.player_model.detect(self.map_name, image, secondary)
        if locked:
            # Opposing colour evidence at a locked marker needs a fresh full-portrait comparison.
            locked = [q for q in locked if all(dist(q["center"], p["center"]) >= 10
                         for p in players if p["team"] != q["team"])]
            players = [p for p in players if all(dist(q["center"], p["center"]) >= 8
                       for q in locked if q["team"] == p["team"])]
        if self.hybrid:
            players = self.combine_players(self.classical_players(image, changed, locked), players, secondary)
        self.identify_heatmap_players(image, [player for player in players if "log_odds" in player])
        players = [p for p in players if not overlay_instead_of_face(image, p, changed)]
        if secondary and players:
            self.attach_overlap_peaks(image, players, secondary)
        return players

    @staticmethod
    def combine_players(classical, learned, secondary=None):
        remaining = list(learned)
        players = []
        for marker in classical:
            x, y = marker["center"]
            distances = [(u-x)**2 + (v-y)**2 for u, v in (p["center"] for p in remaining)]
            if distances and min(distances) < 10**2:
                pos = distances.index(min(distances))
                peak = remaining.pop(pos)
                if secondary is not None and distances[pos] >= 6**2:
                    secondary.append({**peak, "suppression": "fused"})
                players.append({**marker, "heatmap_team": peak["team"], "source": "both_detectors"})
                continue
            scores = sorted(marker["agent_scores"].values(), reverse=True)
            if marker["agent"] and len(scores) >= 2 and scores[0] >= .65 and scores[0]-scores[1] >= .065:
                players.append({**marker, "source": "portrait_only"})
        return players + remaining

    def attach_overlap_peaks(self, image, players, secondary):
        # A peak can support a different face under a neighbour, never a new track.
        pairs = []
        for peak in secondary:
            nearest = min(players, key=lambda p: dist(p["center"], peak["center"]))
            if (peak["team"] == nearest["team"] and clear_team_portrait(nearest)
                    and 6 <= dist(nearest["center"], peak["center"]) < 13):
                pairs.append((nearest, peak))
        self.identify_heatmap_players(image, [peak for _, peak in pairs])
        for marker, peak in pairs:
            if peak["agent"] and peak["agent"] != marker["agent"] and not overlay_instead_of_face(image, peak):
                peak["source"] = "overlap_peak"
                marker.setdefault("overlap_peaks", []).append(peak)

    def classical_players(self, image, changed, locked=(), *, reference_veto=True, center_mask=None):
        hue, sat, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
        colorful = (sat >= 30) & (value >= 45) & (changed != 0)
        teams = {1: (hue >= 65) & (hue <= 107),
                 2: (hue <= 11) | (hue >= 165)}
        proposals = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        texture = cv2.blur(cv2.cornerMinEigenVal(gray, 5), (9, 9))
        filtered = portrait_detail(image)
        smooth = cv2.GaussianBlur(image, (3, 3), 0.6)
        grid = np.arange(-3, 4)
        dy, dx = np.mgrid[-2:3, -2:3].reshape(2, 25)
        ring_maps = {team: cv2.filter2D(np.float32(colorful & colors), -1, self.annulus)
                     for team, colors in teams.items()}
        for team, evidence in ring_maps.items():
            center_evidence = evidence if center_mask is None else np.where(center_mask, evidence, 0)
            peak = (center_evidence >= 0.15) & (center_evidence >= cv2.dilate(center_evidence, np.ones((7, 7), np.uint8)))
            _, _, stats, centers = cv2.connectedComponentsWithStats(np.uint8(peak))
            if len(stats) < 2:
                continue
            h, w = image.shape[:2]
            x, y = np.rint(centers[1:]).astype(int).T
            keep = (x >= 9) & (y >= 9) & (x < w-9) & (y < h-9) & (texture[y,x] >= 0.002)
            for known in locked:
                if known["team"] == team:
                    u, v = known["center"]
                    keep &= (x-u)**2 + (y-v)**2 >= 8**2
            x, y = x[keep], y[keep]
            if not len(x):
                continue
            u = (x[:, None] + dx).ravel()
            v = (y[:, None] + dy).ravel()
            patches = []
            for radius in (4.5, 5.5):
                offsets = np.rint(grid*radius/3).astype(int)
                patches.append(smooth[v[:,None,None] + offsets[None,:,None],
                                      u[:,None,None] + offsets[None,None,:]])
            bank = self.templates[team]
            queries = descriptors(np.concatenate(patches))
            scores = queries @ bank.T
            scores = np.maximum(scores[:, ::2], scores[:, 1::2]).reshape(2, len(x), 25, len(self.names))
            scores = np.maximum(scores[0], scores[1])
            for center, block in enumerate(scores):
                pos, best = np.unravel_index(block.argmax(), block.shape)
                px, py = int(x[center]+dx[pos]), int(y[center]+dy[pos])
                ring = float(evidence[py, px])
                rank = block[pos]
                score = float(rank[best])
                if texture[py,px] < 0.002 or score < 0.53:
                    continue
                if ring < 0.26 and score < 0.65:
                    continue
                if score < 0.56 and ring < 0.38:
                    continue
                # Verify shortlisted coarse peaks at portrait resolution. Corners of
                # colored walls can correlate strongly after downsampling.
                sampled = cv2.remap(filtered, self.sample_x + px, self.sample_y + py,
                                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                detail = descriptors(sampled.reshape(-1, 11, 11, 3))
                exact = detail @ self.detail_templates[team].T
                exact = np.maximum(exact[:, ::2], exact[:, 1::2])
                pos, best = np.unravel_index(exact.argmax(), exact.shape)
                px += int(self.offset_x[pos])
                py += int(self.offset_y[pos])
                core = image[py-2:py+3, px-2:px+3]
                if reference_veto and cv2.norm(core, self.reference[py-2:py+3, px-2:px+3], cv2.NORM_INF) < 5:
                    continue
                rank = exact[pos]
                score = float(rank[best])
                margin = score - np.partition(rank, -2)[-2]
                occluded = ring >= 0.38 and score >= 0.44 and margin >= 0.18
                if score < 0.52 and not occluded:
                    continue
                distinctive = score >= 0.52 and margin >= 0.19
                clear = score >= 0.64 and margin >= 0.065
                agent = self.names[best] if clear or distinctive or occluded else None
                opposite = 3-team
                observed_team = team
                if ring_maps[opposite][py,px] > evidence[py,px] + 0.02:
                    observed_team = opposite
                proposals.append((score + 0.15*ring, {
                    "center": [px,py], "bbox": [px-8,py-8,17,17], "kind": "player",
                    "agent": agent, "team": observed_team, "appearance_method": "team_ring",
                    "agent_scores": dict(zip(self.names, map(float, rank))) }))
        cues = self._player_cues(changed, hue, sat, value, texture, ring_maps, center_mask)
        if center_mask is not None:
            height, width = center_mask.shape
            cues = ((x, y, cue) for x, y, cue in cues if 0 <= x < width and 0 <= y < height and center_mask[y, x])
        if locked:
            cues = ((x,y,cue) for x,y,cue in cues if all(dist((x,y),p["center"]) >= 8 for p in locked))
        self._supplemental_players(cues, filtered, texture, ring_maps, proposals)
        players = []
        for _, item in sorted(proposals, key=lambda pair: -pair[0]):
            x, y = item["center"]
            if center_mask is not None and not center_mask[y, x]:
                continue
            if self._resembles_artwork(item, image, gray, reference_veto):
                continue
            if all((x-u)**2 + (y-v)**2 >= 11**2 for u,v in (p["center"] for p in players)):
                players.append(item)
        return players

    def identify_heatmap_players(self, image, players):
        # Preserve the measured centers. The local portrait search supplies identity
        # evidence, including runners-up for the HUD-assisted association.
        if not players:
            return
        detail = portrait_detail(image)
        for player in players:
            x, y = player["center"]
            player.update(bbox=[x-8, y-8, 17, 17], appearance_method="heatmap", source="heatmap",
                          agent=None, agent_scores={})
            if not (6 <= x < image.shape[1]-6 and 6 <= y < image.shape[0]-6):
                continue
            patches = cv2.remap(detail, self.wide_sample_x+x, self.wide_sample_y+y, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE).reshape(-1,11,11,3)
            scores = descriptors(patches) @ self.detail_templates[player["team"]].T
            scores = np.maximum(scores[:, ::2], scores[:, 1::2])
            index, agent = np.unravel_index(scores.argmax(), scores.shape)
            rank = scores[index]
            player["agent_scores"] = dict(zip(self.names, map(float, rank)))
            margin = rank[agent] - np.partition(rank, -2)[-2]
            if (rank[agent] >= .64 and margin >= .065) or (rank[agent] >= .52 and margin >= .19):
                player["agent"] = self.names[agent]

    def correct_ring_colours(self, image, changed, players):
        """Check team hues against bright neutral map walls under a broadcast colour cast."""
        if not players:
            return
        samples = image[::4, ::4][self.neutral_walls]
        walls = samples[(samples.min(1) > 70) & (samples.max(1) < 245)].astype(np.float32)
        if len(walls) < 32:
            return
        gains = np.median(walls / walls.mean(1, keepdims=True), axis=0)
        deviation = np.max(np.abs(gains - 1))
        if not .045 < deviation < .2:
            return
        lut = np.clip(np.arange(256)[:, None, None] / gains + .5, 0, 255).astype(np.uint8)
        for player in players:
            x, y = player["center"]
            patch = image[y-9:y+10, x-9:x+10]
            if patch.shape[:2] != self.annulus.shape:
                continue
            hue, sat, value = cv2.split(cv2.cvtColor(cv2.LUT(patch, lut), cv2.COLOR_BGR2HSV))
            colour = (sat >= 30) & (value >= 45) & (changed[y-9:y+10, x-9:x+10] != 0)
            teal = np.sum(self.annulus * (colour & (hue >= 65) & (hue <= 107)))
            red = np.sum(self.annulus * (colour & ((hue <= 11) | (hue >= 165))))
            if max(teal, red) >= .12 and abs(teal - red) >= .06:
                player["team"] = 1 if teal > red else 2

    def observer_highlight(self, image, center):
        """Return the supported fraction of a pale gold spectator ring's 12 sectors."""
        x, y = center
        patch = image[y-15:y+16, x-15:x+16]
        if patch.shape[:2] != (31, 31):
            return 0.
        blue, green, red = cv2.split(patch.astype(np.int16))
        shared = np.minimum(red, green)
        brightest = np.maximum(red, green)
        pale_gold = ((shared >= 156) & (shared-blue >= 19)
                     & (brightest-blue <= 121) & (np.abs(red-green) <= 50))
        if np.count_nonzero(pale_gold) < 19:
            return 0.
        vivid_gold = ((shared >= 104) & ((brightest-blue)*100 >= brightest*56)
                      & (np.abs(red-green) <= 88))
        best = 0
        rim_area = self.observer_rim.sum()
        # Search only the localization error of the portrait without moving its reported center.
        for dy in range(5):
            for dx in range(5):
                local = pale_gold[dy:dy+27, dx:dx+27]
                matched = local & self.observer_rim
                mass = np.count_nonzero(matched)
                if mass < 19:
                    continue
                # Spike can have a pale edge, but the center of the badge stays saturated.
                if np.count_nonzero(vivid_gold[dy:dy+27, dx:dx+27] & self.observer_inner) >= 19:
                    continue
                inner = local[self.observer_inner].mean()
                outer = local[self.observer_outer].mean()
                if inner > .16 or outer > .14 or mass / rim_area - max(inner, outer) < .05:
                    continue
                support = np.bincount(self.observer_sectors[matched], minlength=12) >= 2
                if support.reshape(4, 3).any(axis=1).sum() >= 3:
                    best = max(best, int(support.sum()))
        return best / 12 if best >= 5 else 0.

    def detect(self, image, local_search=None):
        if image.dtype != np.uint8 or image.shape != self.reference.shape:
            raise ValueError(f"Expected uint8 BGR crop with shape {self.reference.shape}")
        changed, contrast = self._foreground_and_chroma(image)
        locked = local_search(image, changed) if local_search else []
        players = self.player_candidates(image, changed, locked)
        self.correct_ring_colours(image, changed, players)
        for known in locked:
            if all(dist(known["center"],p["center"]) >= 10 for p in players):
                players.append(known)
        remaining = changed.copy()
        for player in players:
            highlight = self.observer_highlight(image, player["center"])
            if highlight:
                player["observer_highlight"] = highlight
            cv2.circle(remaining, tuple(player["center"]), 12, 0, -1)
        # Discard isolated one-pixel wall edges and join neighboring marker pixels.
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        walls, wall_pixels = wall_observations(image, hsv, changed, contrast, self.broadcast.teleport_lines)
        remaining[wall_pixels != 0] = 0
        chromatic = (hsv[:, :, 1] >= 50) & (hsv[:, :, 2] >= 45)
        compact = cv2.medianBlur(remaining * (chromatic & (contrast >= 9)), 3)
        compact = cv2.morphologyEx(compact, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, labels, stats, centers = cv2.connectedComponentsWithStats(compact)
        objects = players + walls
        for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if area < 18 or min(w, h) < 4:
                continue
            member = labels[y:y+h, x:x+w] == label
            hue, sat, val = hsv[y:y+h, x:x+w][member].T
            vivid = (sat >= 65) & (val >= 75)
            if np.mean(vivid) < 0.24:
                continue
            gold = (hue >= 21) & (hue <= 42) & (sat >= 150) & (val >= 130)
            purple = (hue >= 128) & (hue <= 160) & vivid
            kind = "unknown"
            if max(w,h) <= 23 and np.mean(gold) >= 0.52:
                kind = "spike"
            elif np.mean(purple) >= 0.35 or (max(w,h) >= 38 and area < w*h*0.40):
                kind = "ability"
            cx, cy = centers[label]
            objects.append({"center": [round(cx),round(cy)], "bbox": list(map(int,(x,y,w,h))),
                            "kind": kind, "team": None, "agent": None, "agent_scores": {}})
        return objects, changed
