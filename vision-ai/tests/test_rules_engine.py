import json
from pathlib import Path

from vision.models import Track
from vision.rules.engine import RuleEngine, RuleEngineConfig


def test_rule_engine_triggers(tmp_path):
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(
        json.dumps(
            [
                {
                    "name": "Two persons",
                    "if": {"zone": "ZoneA", "cls": "person", "count_gt": 1},
                    "then": ["alert"],
                }
            ]
        )
    )
    engine = RuleEngine(RuleEngineConfig(path=rules_path, debounce_frames=0))
    tracks = [
        Track(id=1, bbox=(0, 0, 10, 10), cls="person", conf=0.9, zones=["ZoneA"]),
        Track(id=2, bbox=(0, 0, 10, 10), cls="person", conf=0.8, zones=["ZoneA"]),
    ]
    events, hot = engine.evaluate(tracks, frame_idx=1)
    assert len(events) == 1
    assert events[0]["rule"] == "Two persons"
    assert hot == ["ZoneA"]
