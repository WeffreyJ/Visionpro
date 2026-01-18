from vision.models import Zone
from vision.rules.engine import eval_rules


def test_person_in_zone_triggers_alert():
    zones = [
        Zone(
            name="ZoneA",
            points=[(0.0, 0.8), (1.0, 0.8), (1.0, 1.0), (0.0, 1.0)],
        )
    ]
    tracks = [
        {
            "id": 1,
            "bbox": (100.0, 580.0, 200.0, 710.0),
            "cls": "person",
            "conf": 0.9,
            "zones": ["ZoneA"],
        }
    ]
    rules = [
        {
            "name": "Person in ZoneA",
            "if": {"zone": "ZoneA", "cls": "person", "count_gte": 1},
            "then": ["alert"],
        }
    ]

    alerts = eval_rules(tracks, zones, rules, (1280, 720))

    assert any(alert.get("rule") == "Person in ZoneA" for alert in alerts)
