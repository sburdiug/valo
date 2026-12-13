"""Build the offline VALO review from one or more completed HUD + minimap runs."""

import argparse
import base64
import csv
from datetime import datetime
import json
from pathlib import Path, PureWindowsPath

from scripts.audit_minimap_match import audit_match
from scripts.export_minimap_match import export_match
from valo.behavior_report import analyze
from valo.local_files import identifier, png_bytes, safe_child
from valo.minimap_route_graph import route_graph


def _json(path):
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError(f"Oversized match metadata: {path.name}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _geometry(name):
    graph = route_graph(name)
    if not graph:
        return None
    image = safe_child(Path(__file__).resolve().parents[1], f"data/reference/map_png/aligned/{identifier(name)}.png")
    if image.is_file():
        graph = dict(graph, image=base64.b64encode(png_bytes(image)).decode("ascii"))
    return graph


def _write(output, maps):
    # One shared map image per terrain, even when two series play the same map.
    data = {"maps": maps, "geometry": {name: _geometry(name) for name in sorted({m["map"] for m in maps})}}
    content = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("match_review.html").read_text(encoding="utf-8")
    page = template.replace("/*REPORT*/null", content.replace("<", "\\u003c"))
    with (output / "index.html").open("x", encoding="utf-8") as file:
        file.write(page)
    return output / "index.html"


def _csv(output, maps):
    with (output / "rounds.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow("map_index series map round start_s end_s attack winner hud_winner score_after evidence_s "
                        "live_samples first_killer first_victim first_covered spike_s left_spent right_spent "
                        "left_pre_spent right_pre_spent source evidence_type hud_score_after live_gaps".split())
        for i, item in enumerate(maps, 1):
            events = {r["round"]: r for r in item["events"]["per_round"]}
            buys = {(r["round"], r["team"]): r for r in item["economy"]["rounds"]}
            for r in item["rounds"]:
                n = r["round"]
                event = events.get(n, {})
                first = event.get("first") or {}
                pair = [buys.get((n, name), {}) for name in item["teams"]]
                writer.writerow([i, item["series"], item["map"], n, r["start_s"], r["end_s"],
                                 r["attack"], r["winner"], r["hud_winner"], "-".join(map(str, r["score_after"] or [])),
                                 r["evidence_s"], r["samples"], first.get("killer"), first.get("victim"),
                                 first.get("covered"), event.get("plant_s"),
                                 *(b.get("spent", {}).get("complete") for b in pair), *(b.get("pre_spent") for b in pair),
                                 item["source"], r["evidence_type"], "-".join(map(str, r["hud_after"] or [])), r["live_gaps"]])


def build(runs, output, reference=None, verify_video=None, smoke_patch=None):
    if reference and len(reference["maps"]) != len(runs):
        raise ValueError("Supply one completed run per map in reference order.")
    output.mkdir(parents=True, exist_ok=False)
    maps = []
    for i, run in enumerate(runs, 1):
        ref = reference["maps"][i-1] if reference else None
        log = safe_child(run, "events.jsonl.gz")
        config_file = safe_child(run, "events_hud/run.json")
        if not (log.is_file() and config_file.is_file()):
            raise ValueError("Select a finished run containing events.jsonl.gz and events_hud/run.json.")
        config = _json(config_file)
        if config["event_log"] != log.name or config["sample_fps"] != 4:
            raise ValueError("Pattern review requires the 4 FPS event log from this run.")
        source = config["video"]
        if PureWindowsPath(source).drive.startswith("\\\\") or not Path(source).is_absolute():
            raise ValueError("Expected a local recording path.")
        video = Path(source)
        if verify_video and video.name != verify_video.name:
            raise ValueError("The verification video does not match the recorded file.")
        if reference and video.name != reference["recording"]:
            raise ValueError("The reference describes a different recording.")
        tables = output / f"map_{i:02d}"
        match_id = f"{i:02d}-" + (ref["series"] if ref else run.name)
        summary = export_match(log, tables, match_id, verify_video or video, smoke_patch,
                               expected_map=ref["map"] if ref else None)
        if summary["counts"]["samples"] != config["samples"]:
            raise ValueError("Run metadata and completed minimap samples disagree.")
        if ref:
            a, b = ref["window_s"]
            if abs(summary["first_s"]-a) > .3 or abs(summary["last_s"]-b) > .3:
                raise ValueError(f"Run {i} does not cover its reference time window.")
        economy = _json(safe_child(run, "events_hud/round_economy.json"))
        reviews = analyze(tables, summary, log, economy, ref)
        if not reviews:
            raise ValueError("No live rounds with a tracked minimap. Choose a finished 4 FPS run with tracking.")
        if verify_video:
            audit = audit_match(tables, log, verify_video)
            (tables / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        for review in reviews:
            review["run"] = dict(folder=run.name, video=video.name, tables=tables.name,
                                 first_s=summary["first_s"], last_s=summary["last_s"],
                                 samples=summary["counts"]["samples"], skipped=summary["skipped"],
                                 verified=len(audit["source_frames_verified"]) if verify_video else None)
        maps.extend(reviews)
        print(f"{run.name} · {len(summary['rounds'])} round segments · {summary['counts']['samples']} samples", flush=True)
    (output / "review.json").write_text(json.dumps(maps, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                                         encoding="utf-8")
    _csv(output, maps)
    return _write(output, maps)


def review_run(run: Path) -> Path:
    output = run / datetime.now().strftime("report_%Y%m%d_%H%M%S_%f")
    return build([run], output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Optional reviewed map and round results in run order")
    parser.add_argument("--verify-video", type=Path, help="Read one original frame per round and audit the tables")
    parser.add_argument("--smoke-patch")
    args = parser.parse_args()
    print(build(args.runs, args.output, _json(args.reference) if args.reference else None,
                args.verify_video, args.smoke_patch))
