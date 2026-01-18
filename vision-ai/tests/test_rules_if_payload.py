from vision.models import Zone
from vision.rules.engine import eval_rules


def test_alert_includes_if_zone():
    zones = [
        Zone(name="A", points=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    ]
    tracks = [
        {"id": 1, "bbox": (10, 10, 20, 20), "cls": "person", "conf": 0.9},
    ]
    rules = [
        {"name": "over A", "if": {"zone": "A", "cls": "person", "count_gt": 0}, "then": ["alert"]}
    ]
    alerts = eval_rules(tracks, zones, rules, (100, 100))
    assert alerts, "expected at least one alert"
    assert alerts[0]["if"]["zone"] == "A"
