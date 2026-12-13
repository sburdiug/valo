"""Only the four reviewed artifacts from the repository manifest are accepted."""

import hashlib
import json
from pathlib import Path

from valo.local_files import safe_child

MANIFEST = Path("data/reference/ocr_models/models.json")
CACHE = Path("data/cache/hud_name_models")
# Covers the exact list, revisions, URLs, paths, lengths and SHA-256 values, independent of line endings.
MANIFEST_SHA256 = "ae37e5e973c2a896b7c5f9ef0643528113c4592ecc174742fb592669ae6f5c7f"


def model_manifest():
    rows = json.loads(MANIFEST.read_text(encoding="utf-8"))
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected OCR model manifest. Check the reviewed revisions and checksums.")
    return rows


def model_path(row):
    directory = row["repo"].split("/")[-1]
    return safe_child(CACHE, f"{directory}/{row['file']}")


def verified_models(repo):
    files = {}
    for row in model_manifest():
        if row["repo"] != repo:
            continue
        path = model_path(row)
        if not path.is_file() or path.stat().st_size != row["bytes"]:
            raise ValueError(f"Missing or invalid model: {path}. Run python -m scripts.download_hud_name_models")
        with path.open("rb") as stream:
            data = stream.read(row["bytes"] + 1)
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected model checksum: {path}")
        files[row["file"]] = data
    if not files:
        raise ValueError(f"Unknown OCR model: {repo}")
    return files
