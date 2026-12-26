"""Tests con eventos sintéticos (no necesitan descargar nada)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from football_analytics.insights import conclusion, fmt  # noqa: E402
from football_analytics.metrics import _is_progressive, match_tables  # noqa: E402
from football_analytics.minutes import minutes_played  # noqa: E402
from football_analytics.percentiles import add_percentiles  # noqa: E402


def ev(etype, minute, second=0, **extra):
    return {"id": f"{etype}-{minute}-{second}", "type": {"name": etype},
            "minute": minute, "second": second, "period": 1 if minute < 45 else 2,
            "team": {"name": "A"}, **extra}


def lineup(*ids):
    return ev("Starting XI", 0, tactics={"lineup": [
        {"player": {"id": i, "name": f"P{i}"}, "position": {"name": "Center Forward"}} for i in ids]})


def test_minutes_with_substitution_and_red_card():
    events = [
        lineup(1, 2, 3),
        ev("Substitution", 60, player={"id": 1}, substitution={"replacement": {"id": 9, "name": "P9"}}),
        ev("Bad Behaviour", 70, player={"id": 2}, bad_behaviour={"card": {"name": "Red Card"}}),
        ev("Half End", 93),
    ]
    m = minutes_played(events)
    assert m[1]["minutes"] == pytest.approx(60)
    assert m[9]["minutes"] == pytest.approx(33)
    assert m[2]["minutes"] == pytest.approx(70)
    assert m[3]["minutes"] == pytest.approx(93)


def test_progressive_pass():
    forward = {"location": [50, 40], "pass": {"end_location": [80, 40]}}
    sideways = {"location": [50, 10], "pass": {"end_location": [50, 70]}}
    failed = {"location": [50, 40], "pass": {"end_location": [90, 40], "outcome": {"name": "Incomplete"}}}
    assert _is_progressive(forward)
    assert not _is_progressive(sideways)
    assert not _is_progressive(failed)


def test_xa_is_credited_to_passer():
    shot_id = "s1"
    events = [
        lineup(1, 2),
        ev("Pass", 10, player={"id": 1}, position={"name": "Center Midfield"}, location=[80, 40],
           **{"pass": {"end_location": [105, 40], "shot_assist": True, "assisted_shot_id": shot_id}}),
        {**ev("Shot", 10, 5, player={"id": 2, "name": "P2"}, position={"name": "Center Forward"},
              location=[108, 40], shot={"statsbomb_xg": 0.4, "outcome": {"name": "Goal"},
                                        "type": {"name": "Open Play"}}), "id": shot_id},
        ev("Half End", 90),
    ]
    tables = match_tables(1, events)
    players, shots = tables["players"], tables["shots"]
    by_id = {p["player_id"]: p for p in players}
    assert by_id[1]["xa"] == pytest.approx(0.4)
    assert by_id[1]["key_passes"] == 1
    assert by_id[2]["goals"] == 1 and by_id[2]["npxg"] == pytest.approx(0.4)
    assert len(shots) == 1 and shots[0]["is_goal"]


def test_percentiles_respect_minimum_minutes():
    df = pd.DataFrame({"player_id": [1, 2, 3], "minutes": [1000, 2000, 100],
                       "position_group": ["Delanteros"] * 3})
    for col in ["goals_p90", "npxg_p90", "shots_p90", "box_touches_p90", "key_passes_p90", "xa_p90",
                "progressive_passes_p90", "dribbles_p90", "pressures_p90", "recoveries_p90",
                "aerials_won_p90", "blocks_p90"]:
        df[col] = [1.0, 2.0, 99.0]
    pool = add_percentiles(df, min_minutes=900)
    assert set(pool["player_id"]) == {1, 2}
    p = pool.set_index("player_id")
    assert p.loc[2, "goals_p90_pct"] > p.loc[1, "goals_p90_pct"]


def test_conclusion_and_spanish_format():
    assert fmt(1.25, 1, sign=True) == "+1,2" or fmt(1.25, 1, sign=True) == "+1,3"
    shots = pd.DataFrame({"is_goal": [True, True, False, False, False, False],
                          "xg": [0.3, 0.2, 0.1, 0.05, 0.05, 0.05], "shot_type": ["Open Play"] * 6})
    pct = pd.DataFrame({"metric": ["Goles", "xA"], "percentile": [95, 40]})
    text = conclusion(shots, pct)
    assert "por encima" in text and "élite en goles" in text


def test_conclusion_few_shots():
    shots = pd.DataFrame({"is_goal": [False], "xg": [0.1], "shot_type": ["Open Play"]})
    pct = pd.DataFrame({"metric": ["Robos"], "percentile": [80]})
    assert conclusion(shots, pct).startswith("Apenas remata (1 tiros)")


def test_lower_is_better_metrics_are_inverted():
    df = pd.DataFrame({"player_id": [1, 2, 3], "minutes": [1000] * 3, "position_group": ["Centrales"] * 3,
                       "dribbled_past_p90": [0.1, 0.5, 1.0], "aerials_won_p90": [1.0, 2.0, 3.0]})
    pool = add_percentiles(df, min_minutes=900).set_index("player_id")
    assert pool["dribbled_past_p90_pct"].idxmax() == 1   # al que menos regatean, percentil más alto
    assert pool["aerials_won_p90_pct"].idxmax() == 3
    assert pool["aerials_won_p90_pct"].max() < 100          # Hazen: nadie es "perfecto"


def test_percentiles_never_reach_100_and_shrink_small_samples():
    import numpy as np
    rng = np.random.default_rng(0)
    n = 200
    minutes = np.r_[np.full(n - 1, 2500.0), 300.0]
    rate = rng.gamma(4, 0.25, n)                     # ~1 regate por 90
    dribbles = rng.poisson(rate * minutes / 90).astype(float)
    dribbles[-1] = 9                                 # 2,7 por 90 en solo 300 minutos
    df = pd.DataFrame({"player_id": range(n), "minutes": minutes, "position_group": ["Extremos"] * n,
                       "dribbles": dribbles, "dribbles_p90": dribbles / minutes * 90})
    pool = add_percentiles(df, min_minutes=270).set_index("player_id")
    assert pool["dribbles_p90_pct"].max() == 99
    raw_rank = (df["dribbles_p90"] > df.loc[n - 1, "dribbles_p90"]).sum()
    assert raw_rank <= 3                              # en bruto está entre los 4 mejores
    assert pool.loc[n - 1, "dribbles_p90_pct"] < 99    # pero con 300 min no se lleva el top 1 %


def test_position_templates_have_12_metrics():
    from football_analytics.percentiles import METRICS, TEMPLATES
    for group, tmpl in TEMPLATES.items():
        assert len(tmpl) == (8 if group == "Porteros" else 12), group
        assert all(col in METRICS for col, _ in tmpl)


def test_expected_points():
    from football_analytics.teams import expected_points, goals_distribution
    assert goals_distribution([0.5, 0.5]).tolist() == [0.25, 0.5, 0.25]
    a, b, probs = expected_points([], [])            # sin tiros: empate seguro
    assert (a, b) == (1, 1) and probs["draw"] == 1
    a, b, _ = expected_points([0.9, 0.9], [0.05])
    assert a > 2.4 and b < 0.3
