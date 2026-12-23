"""Tests del modelo de xG (geometría y variables del freeze frame)."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from football_analytics.xg.features import (  # noqa: E402
    assist_type, distance, freeze_frame_features, goal_angle,
)


def test_distance_and_angle_penalty_spot():
    # punto de penalti: 12 yardas centrado; ángulo = 2·atan(4/12)
    assert distance(108, 40) == pytest.approx(12)
    assert goal_angle(108, 40) == pytest.approx(2 * math.atan(4 / 12))


def test_angle_shrinks_on_the_wing():
    assert goal_angle(110, 10) < goal_angle(110, 40)


def test_freeze_frame_counts_defenders_in_cone():
    frame = [
        {"location": [112, 40], "teammate": False, "position": {"name": "Center Back"}},   # en el cono
        {"location": [112, 70], "teammate": False, "position": {"name": "Left Back"}},     # fuera
        {"location": [119, 40], "teammate": False, "position": {"name": "Goalkeeper"}},
        {"location": [113, 41], "teammate": True, "position": {"name": "Center Forward"}},
    ]
    f = freeze_frame_features([108, 40], frame)
    assert f["defenders_in_cone"] == 1
    assert f["teammates_in_cone"] == 1
    assert f["gk_in_cone"] is True
    assert f["gk_dist_to_goal"] == pytest.approx(1)
    assert f["nearest_defender_dist"] == pytest.approx(4)


def test_freeze_frame_missing():
    f = freeze_frame_features([108, 40], None)
    assert f["has_freeze_frame"] is False and f["defenders_in_cone"] == 0


@pytest.mark.parametrize("pass_data,expected", [
    ({"cut_back": True}, "cutback"),
    ({"technique": {"name": "Through Ball"}}, "through_ball"),
    ({"cross": True}, "cross"),
    ({"type": {"name": "Corner"}}, "set_piece"),
    ({}, "pass"),
])
def test_assist_type(pass_data, expected):
    assert assist_type({"pass": pass_data}) == expected
    assert assist_type(None) == "none"
