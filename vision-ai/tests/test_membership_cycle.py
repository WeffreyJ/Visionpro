from vision.pipeline.main import MEMBERSHIP_ORDER, cycle_membership


def test_membership_cycle_wraps():
    current = MEMBERSHIP_ORDER[0]
    for _ in range(len(MEMBERSHIP_ORDER)):
        current = cycle_membership(current)
    assert current == MEMBERSHIP_ORDER[0]


def test_membership_cycle_midpoints():
    assert cycle_membership("bbox_centroid") == "bbox_overlap"
    assert cycle_membership("pose_head") == MEMBERSHIP_ORDER[0]
