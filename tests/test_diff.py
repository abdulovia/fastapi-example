"""Unit tests for the before/after anti-fraud diff (epic E3 / T3.2)."""

from autoinspect.inference.diff import Detection, diff_detections, iou


def test_iou_basic():
    assert iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1.0
    assert iou((0, 0, 1, 1), (1, 1, 2, 2)) == 0.0
    assert abs(iou((0, 0, 2, 2), (1, 1, 3, 3)) - 1 / 7) < 1e-6  # inter=1, union=7


def test_new_damage_is_flagged():
    before = [Detection("scratch", (0.1, 0.1, 0.2, 0.2))]
    after = [
        Detection("scratch", (0.1, 0.1, 0.2, 0.2)),  # same -> pre-existing
        Detection("dent", (0.6, 0.6, 0.8, 0.8)),  # new
    ]
    r = diff_detections(before, after)
    assert [d.damage_type for d in r.new] == ["dent"]
    assert len(r.preexisting) == 1
    assert r.resolved == []


def test_same_place_different_class_is_new():
    before = [Detection("scratch", (0.1, 0.1, 0.3, 0.3))]
    after = [Detection("dent", (0.1, 0.1, 0.3, 0.3))]
    r = diff_detections(before, after)
    assert len(r.new) == 1
    assert len(r.resolved) == 1  # the old scratch is unmatched -> resolved


def test_resolved_when_after_empty():
    before = [Detection("crack", (0.1, 0.1, 0.2, 0.2))]
    r = diff_detections(before, [])
    assert r.new == []
    assert len(r.resolved) == 1


def test_class_name_normalization_matches():
    before = [Detection("glass shatter", (0.1, 0.1, 0.4, 0.4))]
    after = [Detection("glass_shatter", (0.1, 0.1, 0.4, 0.4))]
    r = diff_detections(before, after)
    assert len(r.preexisting) == 1
    assert r.new == []


def test_one_to_one_matching_two_new():
    # two scratches in roughly the same area in the after photo, one in before:
    # one matches (pre-existing), the other is new.
    before = [Detection("scratch", (0.10, 0.10, 0.20, 0.20))]
    after = [
        Detection("scratch", (0.10, 0.10, 0.20, 0.20)),
        Detection("scratch", (0.50, 0.50, 0.60, 0.60)),
    ]
    r = diff_detections(before, after)
    assert len(r.preexisting) == 1
    assert len(r.new) == 1
