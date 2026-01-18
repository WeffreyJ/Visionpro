from pathlib import Path
import os

from vision.recorder.recorder import auto_prune_by_size


def test_auto_prune_by_size_removes_oldest(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    sizes = [1024, 2048, 1024]
    files = []
    for idx, size in enumerate(sizes):
        path = clips / f"clip_{idx}.mp4"
        path.write_bytes(b"\0" * size)
        os.utime(path, (idx, idx))
        files.append(path)
    # limit to roughly 3 KB (3 / 1024**3 GB)
    max_gb = (3 * 1024) / float(1024**3)
    auto_prune_by_size(clips, max_gb)
    remaining = sorted(p.name for p in clips.glob("*.mp4"))
    assert remaining == [files[1].name, files[2].name]
