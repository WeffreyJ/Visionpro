from vision.vis.visualizer import Visualizer


def test_help_and_debug_keys_exist():
    cfg = {
        "visualizer": {
            "hud": True,
            "debug_bottom_center": False,
            "clicks": {"debounce_ms": 150, "min_px": 6, "close_px": 12},
        }
    }
    vis = Visualizer(cfg)
    assert callable(vis.poll_keys)
    assert hasattr(vis, "toggle_bottom_center")
