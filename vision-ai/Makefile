.PHONY: dev live api test docker prune

dev:
	pip install -e '.[dev]'

live:
	vision live --source 0

api:
	vision-api --host 0.0.0.0 --port 8000

test:
	pytest -q

docker:
	docker build -t vision-ai:local .

prune:
	python - <<'PY'
import yaml
from pathlib import Path
from vision.recorder.recorder import auto_prune, auto_prune_by_size

cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
paths = cfg.get("paths", {})
clips_dir = paths.get("clips_dir", "media/clips")
rec = cfg.get("recorder", {})
auto_prune(clips_dir, rec.get("retain_days", 7))
max_gb = rec.get("max_gb")
if max_gb:
    auto_prune_by_size(clips_dir, float(max_gb))
PY
