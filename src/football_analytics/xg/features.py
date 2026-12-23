"""Variables de cada tiro a partir del evento y de su freeze frame.

Coordenadas StatsBomb en yardas: portería en x = 120, postes en y = 36 y y = 44.
El freeze frame da la posición de los jugadores cercanos (y del portero) en el
momento del disparo; con él se mide cuánto tapa la defensa la portería.
"""
from __future__ import annotations

import math

GOAL_X, POST_L, POST_R = 120.0, 36.0, 44.0
GOAL_C = (GOAL_X, 40.0)


def distance(x: float, y: float) -> float:
    return math.hypot(GOAL_X - x, GOAL_C[1] - y)


def goal_angle(x: float, y: float) -> float:
    """Ángulo (radianes) con el que el tirador ve la portería entre los dos postes."""
    a = math.atan2(POST_R - y, GOAL_X - x) - math.atan2(POST_L - y, GOAL_X - x)
    return abs(a)


def _in_triangle(p, a, b, c) -> bool:
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = sign(p, a, b), sign(p, b, c), sign(p, c, a)
    has_neg = d1 < 0 or d2 < 0 or d3 < 0
    has_pos = d1 > 0 or d2 > 0 or d3 > 0
    return not (has_neg and has_pos)


def freeze_frame_features(shot_loc: list[float], frame: list[dict] | None) -> dict:
    """Contexto defensivo: defensores en el cono de tiro, distancias y portero."""
    out = {
        "has_freeze_frame": frame is not None,
        "defenders_in_cone": 0, "gk_in_cone": False,
        "defenders_within_3y": 0, "nearest_defender_dist": 30.0,
        "gk_dist_to_goal": 0.0, "gk_dist_to_shot": distance(*shot_loc[:2]),
        "teammates_in_cone": 0,
    }
    if not frame:
        return out
    s = tuple(shot_loc[:2])
    cone = (s, (GOAL_X, POST_L), (GOAL_X, POST_R))
    def_dists = []
    for p in frame:
        loc = tuple(p["location"][:2])
        in_cone = _in_triangle(loc, *cone)
        if p.get("teammate"):
            out["teammates_in_cone"] += in_cone
            continue
        d = math.dist(loc, s)
        if p.get("position", {}).get("name") == "Goalkeeper":
            out["gk_in_cone"] = in_cone
            out["gk_dist_to_goal"] = math.dist(loc, GOAL_C)
            out["gk_dist_to_shot"] = d
        else:
            out["defenders_in_cone"] += in_cone
            def_dists.append(d)
    if def_dists:
        out["nearest_defender_dist"] = min(def_dists)
        out["defenders_within_3y"] = sum(d <= 3 for d in def_dists)
    return out


def assist_type(pass_event: dict | None) -> str:
    """Tipo de pase previo al tiro (si lo hay)."""
    if pass_event is None:
        return "none"
    p = pass_event.get("pass", {})
    if p.get("cut_back"):
        return "cutback"
    if p.get("technique", {}).get("name") == "Through Ball" or p.get("through_ball"):
        return "through_ball"
    if p.get("cross"):
        return "cross"
    if p.get("type", {}).get("name") in ("Corner", "Free Kick", "Throw-in"):
        return "set_piece"
    return "pass"


def shot_features(ev: dict, events_by_id: dict[str, dict]) -> dict:
    """Todas las variables del modelo para un evento de tiro."""
    shot = ev["shot"]
    x, y = ev["location"][:2]
    feats = {
        "distance": distance(x, y),
        "angle": goal_angle(x, y),
        "is_header": shot.get("body_part", {}).get("name") == "Head",
        "first_time": bool(shot.get("first_time", False)),
        "one_on_one": bool(shot.get("one_on_one", False)),
        "open_goal": bool(shot.get("open_goal", False)),
        "follows_dribble": bool(shot.get("follows_dribble", False)),
        "aerial_won": bool(shot.get("aerial_won", False)),
        "assist_type": assist_type(events_by_id.get(shot.get("key_pass_id"))),
    }
    feats.update(freeze_frame_features(ev["location"], shot.get("freeze_frame")))
    return feats
