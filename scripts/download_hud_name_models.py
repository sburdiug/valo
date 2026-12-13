"""Download the pinned official weights for nickname recognition."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from valo.local_files import safe_child
from valo.ocr_models import CACHE, model_manifest, model_path


def check_url(url):
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if (parsed.scheme != "https" or parsed.username is not None or parsed.port not in (443, None)
            or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))):
        raise ValueError("Expected an HTTPS model URL on Hugging Face")


class ModelRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(row, opener):
    check_url(row["url"])
    target = model_path(row)
    if target.is_file() and target.stat().st_size == row["bytes"]:
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"]:
                return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = None
    try:
        digest = hashlib.sha256()
        with opener.open(row["url"], timeout=120) as response, NamedTemporaryFile(
                dir=target.parent, suffix=".part", delete=False) as output:
            partial = Path(output.name)
            check_url(response.geturl())
            while block := response.read(1024 * 1024):
                if output.tell() + len(block) > row["bytes"]:
                    raise ValueError("Oversized model download")
                digest.update(block)
                output.write(block)
            if output.tell() != row["bytes"] or digest.hexdigest() != row["sha256"]:
                raise ValueError(f"Unexpected model checksum: {row['file']}")
        partial.replace(target)
        print(target, flush=True)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def main():
    manifest = model_manifest()
    opener = build_opener(ModelRedirect())
    for row in manifest:
        download(row, opener)
    safe_child(CACHE, "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
