"""Train and evaluate a static-map identifier from labeled minimap crops."""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from valo.local_files import identifier, safe_child

import cv2
import numpy as np


@dataclass
class Prediction:
    label: str
    top_score: float
    margin: float
    runner_up: str


@dataclass
class MapTemplate:
    edges: np.ndarray
    mask: np.ndarray

    def __post_init__(self):
        self.active = np.flatnonzero(self.mask)
        values = self.edges.ravel()[self.active].astype(np.float64)
        norm = np.linalg.norm(values)
        self.direction = values / norm if norm else values

    def score(self, image_edges):
        if image_edges.shape != self.edges.shape:
            return float(cv2.matchTemplate(image_edges, self.edges, cv2.TM_CCORR_NORMED, mask=self.mask)[0, 0])
        # Canny samples are 0 or 255. Only stable mask pixels enter normalized correlation.
        hits = image_edges.ravel()[self.active] != 0
        count = np.count_nonzero(hits)
        return float(self.direction[hits].sum()/np.sqrt(count)) if count else 0.


def edges(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 80, 160)


def build_templates(samples: dict[str, list[Path]], std_threshold: float) -> dict[str, MapTemplate]:
    templates = {}
    for label, paths in samples.items():
        if not paths:
            raise ValueError(f"no training samples for {label}")
        images = [cv2.imread(str(path)) for path in paths]
        if any(image is None for image in images):
            raise RuntimeError(f"cannot read a sample for {label}")
        shapes = {image.shape[:2] for image in images}
        if len(shapes) != 1:
            raise ValueError(f"inconsistent minimap size for {label}: {sorted(shapes)}")
        gray_stack = np.stack([cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]).astype(np.float32)
        template_edges = edges(np.median(gray_stack, axis=0).astype(np.uint8))
        stable_mask = ((template_edges > 0) & (np.std(gray_stack, axis=0) < std_threshold)).astype(np.uint8) * 255
        if cv2.countNonZero(stable_mask) < 100:
            raise ValueError(f"stable-edge mask is too small for {label}; increase --std-threshold")
        templates[label] = MapTemplate(template_edges, stable_mask)
    return templates


def raw_prediction(image: np.ndarray, templates: dict[str, MapTemplate]) -> Prediction:
    image_edges = edges(image)
    scores = []
    for label, template in templates.items():
        score = template.score(image_edges)
        scores.append((label, score if np.isfinite(score) else 0.0))
    scores.sort(key=lambda item: item[1], reverse=True)
    (label, top_score), (runner_up, second_score) = scores[:2]
    return Prediction(label, top_score, top_score - second_score, runner_up)


def choose_thresholds(rows: list[tuple[str, Prediction]], target_precision: float) -> tuple[float, float]:
    score_values = np.linspace(min(row.top_score for _, row in rows), max(row.top_score for _, row in rows), 25)
    margin_values = np.linspace(0, max(row.margin for _, row in rows), 25)
    best = (float("inf"), float("inf"), -1)
    for score_threshold in score_values:
        for margin_threshold in margin_values:
            accepted = [(actual, prediction) for actual, prediction in rows if prediction.top_score >= score_threshold and prediction.margin >= margin_threshold]
            if not accepted:
                continue
            precision = sum(actual == prediction.label for actual, prediction in accepted) / len(accepted)
            if precision >= target_precision and len(accepted) > best[2]:
                best = (float(score_threshold), float(margin_threshold), len(accepted))
    if best[2] < 0:
        return float("inf"), float("inf")
    return best[:2]


class MapIdentifier:
    def __init__(self, model_dir: Path) -> None:
        model = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        self.labels = [identifier(label) for label in model["labels"]]
        self.score_threshold = float(model["score_threshold"])
        self.margin_threshold = float(model["margin_threshold"])
        edges_by_label = {label: cv2.imread(str(safe_child(model_dir, f"{label}.png")), cv2.IMREAD_GRAYSCALE) for label in self.labels}
        masks_by_label = {label: cv2.imread(str(safe_child(model_dir, f"{label}_mask.png")), cv2.IMREAD_GRAYSCALE) for label in self.labels}
        if any(template is None for template in edges_by_label.values()):
            raise RuntimeError(f"cannot read a map template in {model_dir}")
        self.templates = {label: MapTemplate(edges_by_label[label], masks_by_label[label] if masks_by_label[label] is not None else (edges_by_label[label] > 0).astype(np.uint8) * 255) for label in self.labels}

    def predict(self, image: np.ndarray) -> Prediction:
        prediction = raw_prediction(image, self.templates)
        if prediction.top_score < self.score_threshold or prediction.margin < self.margin_threshold:
            return Prediction("unknown", prediction.top_score, prediction.margin, prediction.label)
        return prediction


class MapStateTracker:
    def __init__(self, confirm_frames: int = 8, switch_frames: int = 12) -> None:
        self.confirm_frames = confirm_frames
        self.switch_frames = switch_frames
        self.current = "unknown"
        self.pending = "unknown"
        self.pending_count = 0

    def update(self, candidate: str) -> str:
        if candidate == "unknown":
            self.pending, self.pending_count = "unknown", 0
            return self.current
        if candidate == self.current:
            self.pending, self.pending_count = "unknown", 0
            return self.current
        if candidate == self.pending:
            self.pending_count += 1
        else:
            self.pending, self.pending_count = candidate, 1
        needed = self.confirm_frames if self.current == "unknown" else self.switch_frames
        if self.pending_count >= needed:
            self.current, self.pending, self.pending_count = candidate, "unknown", 0
        return self.current


def write_report(report_dir: Path, rows: list[tuple[str, Path, Prediction]], score_threshold: float, margin_threshold: float) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    thumbs = safe_child(report_dir, "thumbs")
    thumbs.mkdir(exist_ok=True)
    cards, counts = [], Counter()
    for index, (actual, path, prediction) in enumerate(rows):
        image = cv2.imread(str(path))
        thumbnail = cv2.resize(image, (260, 260), interpolation=cv2.INTER_AREA)
        correct = prediction.label == actual
        color = (46, 160, 67) if correct else (40, 130, 240) if prediction.label == "unknown" else (40, 40, 220)
        cv2.rectangle(thumbnail, (0, 0), (260, 40), color, -1)
        text = f"{actual} -> {prediction.label}"
        cv2.putText(thumbnail, text, (7, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(thumbnail, f"score {prediction.top_score:.3f}; margin {prediction.margin:.3f}", (7, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        thumb_name = f"{index:04d}.jpg"
        cv2.imwrite(str(safe_child(thumbs, thumb_name)), thumbnail, [cv2.IMWRITE_JPEG_QUALITY, 88])
        cards.append(f'<article class="{"ok" if correct else html.escape(prediction.label)}"><img src="thumbs/{html.escape(thumb_name)}"><strong>{html.escape(path.name)}</strong><small>actual: {html.escape(actual)} · predicted: {html.escape(prediction.label)} · top: {prediction.top_score:.3f} · margin: {prediction.margin:.3f}</small></article>')
        counts[(actual, prediction.label)] += 1
    accepted = [(actual, prediction) for actual, _, prediction in rows if prediction.label != "unknown"]
    closed_accuracy = sum(actual == prediction.label for actual, _, prediction in rows) / len(rows)
    accepted_accuracy = sum(actual == prediction.label for actual, prediction in accepted) / len(accepted) if accepted else 0.0
    confusion = "".join(f"<li>{html.escape(actual)} → {html.escape(predicted)}: {count}</li>" for (actual, predicted), count in sorted(counts.items()))
    page = f"""<!doctype html><html><head><meta charset=\"utf-8\"><title>Map identifier baseline</title><style>
body{{background:#111;color:#eee;font:14px system-ui;margin:24px}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}}article{{background:#222;padding:7px;border-left:5px solid #d22}}article.ok{{border-color:#2ea043}}article.unknown{{border-color:#287fdc}}img{{display:block;width:100%}}strong,small{{display:block;margin-top:4px}}small{{color:#bbb}}</style></head><body>
<h1>Map identifier baseline</h1><p>test frames: {len(rows)} · closed-set top-1 accuracy: {closed_accuracy:.1%} · accepted: {len(accepted)} ({len(accepted) / len(rows):.1%}) · accepted accuracy: {accepted_accuracy:.1%}</p>
<p>unknown when top score &lt; {score_threshold:.3f} or top-1/top-2 margin &lt; {margin_threshold:.3f}</p><h2>Confusion</h2><ul>{confusion}</ul><div class=\"grid\">{''.join(cards)}</div></body></html>"""
    (report_dir / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train seven-map median edge templates and evaluate a held-out split.")
    parser.add_argument("dataset", type=Path, nargs="?", default=Path("data/minimaps"))
    parser.add_argument("--templates", type=Path, default=Path("data/reference/map_identifier"))
    parser.add_argument("--report", type=Path, default=Path("data/reports/map_identifier_baseline"))
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--target-precision", type=float, default=0.99)
    parser.add_argument("--std-threshold", type=float, default=60)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        assert Prediction("lotus", 0.8, 0.2, "split").label == "lotus"
        tracker = MapStateTracker(confirm_frames=2, switch_frames=3)
        assert tracker.update("lotus") == "unknown" and tracker.update("lotus") == "lotus"
        assert tracker.update("split") == "lotus" and tracker.update("split") == "lotus" and tracker.update("split") == "split"
        return
    if not 0 < args.test_fraction < 0.5 or not 0 < args.target_precision <= 1:
        parser.error("--test-fraction must be in (0, 0.5); --target-precision must be in (0, 1]")
    classes = {folder.name: sorted(folder.glob("*.png")) for folder in sorted(args.dataset.iterdir()) if folder.is_dir() and folder.name != "temp"}
    if len(classes) < 2 or any(len(paths) < 2 for paths in classes.values()):
        raise ValueError("dataset needs at least two non-empty map folders")
    train, test = {}, {}
    for label, paths in classes.items():
        shuffled = paths[:]
        random.Random(f"{args.seed}:{label}").shuffle(shuffled)
        test_count = max(1, round(len(shuffled) * args.test_fraction))
        test[label], train[label] = shuffled[:test_count], shuffled[test_count:]
    validation_templates = build_templates(train, args.std_threshold)
    validation_rows = [(label, path, raw_prediction(cv2.imread(str(path)), validation_templates)) for label, paths in test.items() for path in paths]
    score_threshold, margin_threshold = choose_thresholds([(label, prediction) for label, _, prediction in validation_rows], args.target_precision)
    reported_rows = []
    for label, path, prediction in validation_rows:
        label_prediction = Prediction("unknown", prediction.top_score, prediction.margin, prediction.label) if prediction.top_score < score_threshold or prediction.margin < margin_threshold else prediction
        reported_rows.append((label, path, label_prediction))
    if not args.no_report:
        write_report(args.report, reported_rows, score_threshold, margin_threshold)
    production_templates = build_templates(classes, args.std_threshold)
    args.templates.mkdir(parents=True, exist_ok=True)
    for label, template in production_templates.items():
        cv2.imwrite(str(safe_child(args.templates, f"{identifier(label)}.png")), template.edges)
        cv2.imwrite(str(safe_child(args.templates, f"{identifier(label)}_mask.png")), template.mask)
    (args.templates / "model.json").write_text(json.dumps({"labels": sorted(classes), "score_threshold": score_threshold, "margin_threshold": margin_threshold, "std_threshold": args.std_threshold, "seed": args.seed, "test_fraction": args.test_fraction}, indent=2), encoding="utf-8")
    print(args.templates / "model.json")
    if not args.no_report:
        print(args.report / "index.html")
    print(" · ".join(f"{label}: train {len(train[label])}, test {len(test[label])}" for label in sorted(classes)))


if __name__ == "__main__":
    main()
