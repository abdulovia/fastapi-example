"""Unit tests for the severity / cost heuristic (epic E3 / T3.1)."""

from autoinspect.inference import severity

CFG = {
    "area_thresholds": {"low": 0.01, "medium": 0.05},
    "severity_floor": {"glass_shatter": "medium", "crack": "medium", "tire_flat": "high"},
    "cost_ranges": {"low": [50, 150], "medium": [150, 500], "high": [500, 1500]},
}


def test_area_drives_severity():
    assert severity.classify_severity("dent", 0.005, CFG) == "low"
    assert severity.classify_severity("dent", 0.02, CFG) == "medium"
    assert severity.classify_severity("dent", 0.10, CFG) == "high"


def test_type_floor_raises_severity():
    # space- and underscore-named classes both resolve to the same floor
    assert severity.classify_severity("tire flat", 0.001, CFG) == "high"
    assert severity.classify_severity("crack", 0.0001, CFG) == "medium"


def test_floor_never_lowers_severity():
    # glass_shatter floor is "medium" but a large area stays "high"
    assert severity.classify_severity("glass shatter", 0.20, CFG) == "high"


def test_estimate_cost_and_assess():
    assert severity.estimate_cost("medium", CFG) == (150.0, 500.0)
    a = severity.assess("scratch", 0.02, CFG, confidence=0.9)
    assert a.severity == "medium"
    assert (a.cost_low, a.cost_high) == (150.0, 500.0)
    assert a.damage_type == "scratch"
    assert a.confidence == 0.9


def test_real_config_is_valid():
    cfg = severity.load_config()
    assert "area_thresholds" in cfg
    for level in ("low", "medium", "high"):
        assert level in cfg["cost_ranges"]
        assert len(cfg["cost_ranges"][level]) == 2
