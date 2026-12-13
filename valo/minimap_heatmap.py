"""Player localization from a pretrained minimap heatmap and calibrated reference."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from valo.local_files import identifier, safe_child
from valo.minimap_crop import map_crop_mask
from valo.minimap_synthetic import png_background, read_image


MODEL = Path("data/reference/minimap_heatmap/heatmap_01_10.pt")


def features(image, ideal):
    detail = cv2.addWeighted(image, 1, cv2.GaussianBlur(image, (9,9), 2), -1, 128)
    actual = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    reference = cv2.cvtColor(ideal, cv2.COLOR_BGR2GRAY)
    residual = cv2.addWeighted(actual, .5, reference, -.5, 128)
    novelty = cv2.absdiff(residual, cv2.blur(residual, (23,23)))
    return np.dstack((image, detail, novelty))


class Heatmap(nn.Sequential):
    def __init__(self):
        blocks = []
        channels = 7
        for output, kernel, stride, dilation in ((24,5,2,1), (32,3,1,1),
                                                  (32,3,1,2), (32,3,1,2)):
            blocks.extend([nn.Conv2d(channels, output, kernel, stride,
                                     padding=dilation*(kernel//2), dilation=dilation, bias=False),
                           nn.BatchNorm2d(output), nn.ReLU()])
            channels = output
        super().__init__(*blocks, nn.Conv2d(channels, 3, 1))


@torch.inference_mode()
def network_peaks(model, data, footprint, device, suppressed=None):
    batch = torch.from_numpy(data.transpose(2,0,1).copy()).to(device).float().unsqueeze(0)/255
    logits = model(batch)[0]
    teams = torch.argmax(logits[1:],dim=0).cpu().numpy()+1
    # Log odds preserve the ordering of strong peaks that saturate float32 probabilities.
    score = (torch.logsumexp(logits[1:],dim=0) - logits[0]).cpu().numpy()
    score[~footprint[::2,::2]] = -1e4
    maxima = (score >= -1) & (score >= cv2.dilate(score, np.ones((5,5), np.uint8)))
    ys, xs = np.where(maxima)
    candidates = sorted([(float(score[y,x]), int(x*2), int(y*2), int(teams[y,x]))
                         for y,x in zip(ys,xs)], reverse=True)
    learned = []
    for confidence,x,y,team in candidates:
        if all((px-x)**2+(py-y)**2 >= 11**2 for _,px,py,_ in learned):
            learned.append((confidence,x,y,team))
        elif suppressed is not None:
            suppressed.append((confidence,x,y,team))
    return learned, score


class LearnedProposals:
    """Run the saved learned-only policy on BGR broadcast crops, without retraining."""

    def __init__(self, checkpoint, device="cpu"):
        self.device = torch.device(device)
        state = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.model = Heatmap().to(self.device).eval()
        self.model.load_state_dict(state["weights"])
        self.threshold = state["thresholds"]["learned"]["add"]
        self.maps = {}

    def detect(self, map_name, bgr, suppressed=None):
        if map_name not in self.maps:
            path = safe_child("data/reference/map_png/aligned", identifier(map_name) + ".png")
            ideal, _ = png_background(read_image(path, cv2.IMREAD_UNCHANGED))
            self.maps[map_name] = ideal, map_crop_mask(map_name, *ideal.shape[:2])
        ideal, mask = self.maps[map_name]
        if bgr.shape != ideal.shape:
            raise ValueError(f"{map_name} needs a BGR minimap crop of shape {ideal.shape}")
        rejected = [] if suppressed is not None else None
        proposals, _ = network_peaks(self.model, features(bgr, ideal), mask, self.device, rejected)
        if suppressed is not None:
            suppressed.extend({"kind": "player", "center": [x, y], "team": team, "log_odds": score,
                               "suppression": "near_peak"}
                              for score, x, y, team in rejected if score >= self.threshold)
        return [{"kind": "player", "center": [x, y], "team": team, "log_odds": score}
                for score, x, y, team in proposals if score >= self.threshold]
