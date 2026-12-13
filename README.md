# VALO

Review recorded VALORANT broadcasts on Windows. VALO reads the on-screen HUD
and minimap to reconstruct rounds, compare spending and find repeated routes.
It works from video frames and runs locally after setup.

## Set up

Install [uv](https://docs.astral.sh/uv/) and Python 3.12 with Tkinter.
Run these commands in PowerShell from the repository root.

```powershell
uv sync --locked --python 3.12
.\.venv\Scripts\python.exe -m scripts.download_hud_name_models
.\.venv\Scripts\python.exe -c "import tkinter, cv2, onnxruntime, valo.hud_launcher, valo.round_digest, scripts.match_review; from valo.ocr_models import verified_models; verified_models('PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx'); print('Ready')"
.\Start.cmd
```

The downloader verifies the pinned files against their SHA-256 checksums.
The third command checks the desktop and analysis imports and the OCR model.
Optional preview audio requires FFmpeg's `ffplay` and `ffprobe` on your PATH.

## Review a match

1. In **HUD analysis**, choose a recording and set the start time and duration.
   Try a short interval first. Use **Context · 1080p · 4 FPS** with
   **Track minimap objects** enabled and **Save HUD cards (PNG)** unchecked.
2. Select **Start analysis**. Turn off **Debug Preview** before starting a
   long run to process it without playback. **Stop and save** keeps partial results.
3. When processing finishes, select **Analyze saved run** and choose the
   folder containing `events.jsonl.gz` and `events_hud/run.json`.
4. Explore round timelines, players, routes, economy and abilities in the
   browser. Use **Open pattern report** to reopen a saved `index.html`.

## Export a round digest

In **Round digest**, choose **Recording** or **Saved tracks log**.
For a saved log, use a tracks-only `tracks.jsonl.gz` from a previous digest.
Choose an output folder and select **Build round digest** to create
`digest.json`, `trajectories.csv` and `kills.csv`.

The launcher creates a new run folder under `data/output/` by default.
Keep the original video for frame checks. Broadcast overlays, missing HUD
cards and overlapping markers can leave gaps. A route change alone cannot
establish a team's intent.

## Credits

VALORANT and its game artwork belong to Riot Games. VALO is an unofficial tool.
Game data and images come from [Valorant-API](https://valorant-api.com/)
and [valorant.gs](https://valorant.gs/). OCR sources and revisions are listed
in [the model manifest](data/reference/ocr_models/models.json).
Third-party assets and models retain their respective terms.
