import os

import numpy as np
import pytest

from vision.vis.visualizer import Visualizer


def make_frame():
    return np.zeros((240, 320, 3), dtype=np.uint8)


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="No display")
def test_visualizer_render():
    cfg = {
        "visualizer": {
            "hud": True,
            "clicks": {"debounce_ms": 150, "min_px": 6, "close_px": 12},
        }
    }
    vis = Visualizer(cfg)
    vis.begin(320, 240)
    frame = make_frame()
    tracks = [
        {"id": 1, "bbox": (10, 10, 50, 50), "cls": "person", "conf": 0.9, "zones": []}
    ]
    zone_counts = {"ZoneA": 1}
    vis.render(frame, tracks, [], zone_counts, "ZoneA crowd", False)
    vis.present(frame)
    vis.toggle_draw()
    vis.toggle_hud()
    vis.undo()
    vis.clear()
    vis.close()
