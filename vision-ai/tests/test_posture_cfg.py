import pathlib

import yaml

def test_pose_thresholds_defaults_present():
    cfg = yaml.safe_load(pathlib.Path("configs/default.yaml").read_text())
    thresholds = cfg.get("detector", {}).get("pose", {}).get("thresholds", {})
    expected = {
        "hip_ratio_standing_min",
        "hip_ratio_sit_max",
        "knee_angle_standing_min",
        "knee_angle_crouch_max",
    }
    assert expected <= set(thresholds)
