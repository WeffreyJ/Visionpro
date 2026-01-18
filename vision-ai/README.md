# Vision AI

Lean, single-process vision stack optimized for macOS (Apple Silicon) and NVIDIA Jetson boards. It delivers
real-time YOLOv8/YOLOv11 "nano" inference on CPU, IoU tracking, zone-aware rules, alert logging, and clip
recording — all through a desktop OpenCV HighGUI visualizer (no web UI).

## Highlights

- **Visualizer-first**: HighGUI window renders frames, boxes, HUD metrics, and interactive zone drawing.
- **Extensible modules**: Detector, tracker, rules engine, recorder, video I/O, and visualizer live in their own
  subpackages for easy swaps.
- **Declarative configs**: Tune everything via `configs/default.yaml`, hot-reload zone/rule files at runtime.
- **Automations**: CLI entry point (`vision live`), smoke tests, GitHub Actions CI, Docker image, and helper scripts.

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .[dev]
vision live --source 0
```

## Key Commands

- `vision live --source 0` – run live camera pipeline
- `vision live --video media/demo.mp4 --frames 300` – run finite frames from a file
- `vision-api --host 0.0.0.0 --port 8000` – serve read-only FastAPI endpoints
- `make test` – run unit tests
- `make docker` – build the multi-stage CPU image
- `make prune` – apply retention and max-size clip pruning once

## Visualizer controls

- `q`: quit the pipeline and close the HighGUI window
- `z`: toggle draw mode; when enabled, left-click to drop vertices with debounce
- `u`: undo the last vertex while drawing
- `c`: clear the in-progress polygon
- `f`: finish and persist the polygon (normalized) into `configs/zones.json`
- `r`: reload zone and rule configs from disk
- `h`: toggle the HUD (FPS, track counts, last alert, recording indicator)

## Recorder Behavior

When a rule fires with `record`, the recorder spawns `ffmpeg` to capture the next `recorder.seconds` seconds into
`media/clips`. Clips older than `retain_days` are pruned opportunistically.

## REST API

The API (served by `vision-api`) exposes read-only project state:

- `GET /healthz` – simple readiness probe
- `GET /zones` – current `configs/zones.json`
- `GET /rules` – current `configs/rules.json`
- `GET /events` – recent `configs/events.json` (or synthesized from `logs/alerts.jsonl`)

A static `/ui` mount is automatically exposed when `src/vision/ui` exists, making it easy to drop in lightweight dashboards.

## Repository Layout

```
configs/            # YAML + JSON configs
scripts/            # Helper scripts (run_local.py, probe_cam.py)
src/vision/         # Package modules
tests/              # Unit + smoke tests
```

See `configs/rules.json` for example ECA rules and `configs/zones.json` for the zone schema. Each alert is logged
into `logs/alerts.jsonl` and appended to `configs/events.json` for quick inspection.

## Jetson bootstrap

For Jetson devices, the fastest path is to run `scripts/jetson_bootstrap.sh`, which performs the following:

1. `sudo apt install -y python3.11-venv ffmpeg libgl1` (add TensorRT/JetPack only if you need GPU inference later; Ultralytics keep [Jetson docs](https://docs.ultralytics.com/usage/jetson/)).
2. `python3.11 -m venv venv && source venv/bin/activate`
3. `pip install -e .[dev]`
4. `vision live --video media/demo.mp4 --no-ui`

Running against `--video` is preferred on the first boot so you can validate performance before pointing at live sensors. The script leaves clear TODO markers where you can fold in TensorRT acceleration when ready.
