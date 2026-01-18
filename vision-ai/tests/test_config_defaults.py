import json
from pathlib import Path

from vision.pipeline import main as pipeline_main


def test_ensure_default_files(tmp_path):
    config_dir = tmp_path / "configs"
    logs_dir = tmp_path / "logs"
    paths = {
        "zones": str(config_dir / "zones.json"),
        "rules": str(config_dir / "rules.json"),
        "alerts_log": str(logs_dir / "alerts.jsonl"),
    }
    pipeline_main.ensure_default_files(paths)
    zones_path = Path(paths["zones"])
    rules_path = Path(paths["rules"])
    alerts_path = Path(paths["alerts_log"])
    assert zones_path.exists()
    assert rules_path.exists()
    assert alerts_path.exists()
    zones = json.loads(zones_path.read_text())
    rules = json.loads(rules_path.read_text())
    assert isinstance(zones, list) and zones
    assert isinstance(rules, list) and rules
