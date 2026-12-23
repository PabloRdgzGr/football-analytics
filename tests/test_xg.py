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


# ---- comportamiento lógico del modelo entrenado (restricciones monótonas) ----
MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture(scope="module")
def model():
    if not (MODELS / "xg_xgboost.json").exists():
        pytest.skip("Modelo no entrenado (python scripts/train_xg.py)")
    import pandas as pd
    from football_analytics.xg.model import design_matrix, load_xgboost
    from football_analytics.xg.plots import synthetic_shots
    m, cols = load_xgboost(MODELS)
    ref = pd.DataFrame({"nearest_defender_dist": [2.4], "gk_dist_to_goal": [3.0]})

    def xg(x, y=40.0, **over):
        shot = synthetic_shots([x], [y], ref)
        for k, v in over.items():
            shot[k] = v
        return float(m.predict_proba(design_matrix(shot, cols))[:, 1][0])
    return xg


def test_closer_is_never_worse_through_the_centre(model):
    vals = [model(x) for x in [i / 2 for i in range(192, 236)]]   # x = 96 … 117,5
    assert all(b >= a - 1e-6 for a, b in zip(vals, vals[1:]))


def test_more_defenders_is_never_better(model):
    vals = [model(108, defenders_in_cone=n) for n in range(6)]
    assert all(b <= a + 1e-6 for a, b in zip(vals, vals[1:]))


def test_header_is_worse_than_foot(model):
    assert model(112, is_header=True) < model(112)
