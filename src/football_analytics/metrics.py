"""Métricas por jugador (totales y por 90) desde eventos de StatsBomb.

Coordenadas StatsBomb: campo de 120 x 80, ataque siempre hacia x = 120.
"""
from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd

from .minutes import minutes_played, primary_positions
from .xg.features import shot_features

GOAL = (120.0, 40.0)

POSITION_GROUPS = {
    "Delanteros": {"Center Forward", "Left Center Forward", "Right Center Forward", "Secondary Striker"},
    "Extremos": {"Left Wing", "Right Wing", "Left Midfield", "Right Midfield"},
    "Mediapuntas": {"Center Attacking Midfield", "Left Attacking Midfield", "Right Attacking Midfield"},
    "Centrocampistas": {
        "Center Midfield", "Left Center Midfield", "Right Center Midfield",
        "Center Defensive Midfield", "Left Defensive Midfield", "Right Defensive Midfield",
    },
    "Laterales": {"Left Back", "Right Back", "Left Wing Back", "Right Wing Back"},
    "Centrales": {"Center Back", "Left Center Back", "Right Center Back"},
    "Porteros": {"Goalkeeper"},
}

# Métricas que se pasan a "por 90"
COUNT_METRICS = [
    "goals", "npxg", "shots", "box_touches", "key_passes", "xa",
    "progressive_passes", "dribbles", "pressures", "recoveries", "aerials_won", "blocks",
]


POSITION_ES = {
    "Goalkeeper": "Portero", "Center Back": "Central", "Left Center Back": "Central izq.",
    "Right Center Back": "Central der.", "Left Back": "Lateral izq.", "Right Back": "Lateral der.",
    "Left Wing Back": "Carrilero izq.", "Right Wing Back": "Carrilero der.",
    "Center Defensive Midfield": "Pivote", "Left Defensive Midfield": "Pivote izq.",
    "Right Defensive Midfield": "Pivote der.", "Center Midfield": "Mediocentro",
    "Left Center Midfield": "Interior izq.", "Right Center Midfield": "Interior der.",
    "Left Midfield": "Volante izq.", "Right Midfield": "Volante der.",
    "Center Attacking Midfield": "Mediapunta", "Left Attacking Midfield": "Mediapunta izq.",
    "Right Attacking Midfield": "Mediapunta der.", "Left Wing": "Extremo izq.",
    "Right Wing": "Extremo der.", "Center Forward": "Delantero centro",
    "Left Center Forward": "Delantero (izq.)", "Right Center Forward": "Delantero (der.)",
    "Secondary Striker": "Segundo punta",
}


def position_es(position: str) -> str:
    return POSITION_ES.get(position, position)


def position_group(position: str) -> str:
    for group, names in POSITION_GROUPS.items():
        if position in names:
            return group
    return "Otros"


def _dist(x: float, y: float) -> float:
    return math.hypot(GOAL[0] - x, GOAL[1] - y)


def _in_box(loc: list[float] | None) -> bool:
    return bool(loc) and loc[0] >= 102 and 18 <= loc[1] <= 62


def _is_progressive(ev: dict) -> bool:
    """Pase completado que acerca el balón a portería al menos un 25 %
    y termina en el último 60 % del campo (sin contar saques de esquina)."""
    p = ev["pass"]
    if "outcome" in p or p.get("type", {}).get("name") in ("Corner", "Throw-in"):
        return False
    (x0, y0), (x1, y1) = ev["location"][:2], p["end_location"][:2]
    return x1 >= 48 and _dist(x1, y1) <= 0.75 * _dist(x0, y0)


def match_player_stats(events: list[dict]) -> dict[int, dict]:
    stats: dict[int, dict] = defaultdict(lambda: defaultdict(float))
    shot_xg = {ev["id"]: ev["shot"].get("statsbomb_xg", 0.0)
               for ev in events if ev["type"]["name"] == "Shot"}

    for ev in events:
        if "player" not in ev:
            continue
        pid, etype, s = ev["player"]["id"], ev["type"]["name"], stats[ev["player"]["id"]]
        loc = ev.get("location")

        if etype in ("Pass", "Carry", "Ball Receipt*", "Shot", "Dribble") and _in_box(loc):
            if etype != "Ball Receipt*" or "ball_receipt" not in ev:  # recepción fallida no cuenta
                s["box_touches"] += 1

        if etype == "Shot":
            shot = ev["shot"]
            penalty = shot.get("type", {}).get("name") == "Penalty"
            s["shots"] += 1
            if not penalty:
                s["npxg"] += shot.get("statsbomb_xg", 0.0)
                s["goals"] += shot["outcome"]["name"] == "Goal"
            if shot.get("aerial_won"):
                s["aerials_won"] += 1
        elif etype == "Pass":
            p = ev["pass"]
            if p.get("shot_assist") or p.get("goal_assist"):
                s["key_passes"] += 1
                s["xa"] += shot_xg.get(p.get("assisted_shot_id"), 0.0)
            if _is_progressive(ev):
                s["progressive_passes"] += 1
            if p.get("aerial_won"):
                s["aerials_won"] += 1
        elif etype == "Dribble" and ev["dribble"]["outcome"]["name"] == "Complete":
            s["dribbles"] += 1
        elif etype == "Pressure":
            s["pressures"] += 1
        elif etype == "Ball Recovery" and not ev.get("ball_recovery", {}).get("recovery_failure"):
            s["recoveries"] += 1
        elif etype == "Interception" and ev["interception"]["outcome"]["name"] in ("Won", "Success In Play", "Success Out"):
            s["recoveries"] += 1
        elif etype == "Block":
            s["blocks"] += 1
        elif etype == "Clearance" and ev.get("clearance", {}).get("aerial_won"):
            s["aerials_won"] += 1
        elif etype == "Duel" and ev["duel"].get("type", {}).get("name") == "Aerial Lost":
            pass  # perdido: no suma
        elif etype == "Miscontrol" and ev.get("miscontrol", {}).get("aerial_won"):
            s["aerials_won"] += 1
    return stats


def match_tables(match_id: int, events: list[dict]) -> tuple[list[dict], list[dict]]:
    """Procesa un partido y devuelve (filas jugador-partido, filas de tiros).

    Es la unidad del pipeline: cada partido se procesa y se descarta, así se
    pueden recorrer ligas enteras sin cargar gigas de JSON en memoria.
    """
    mins = minutes_played(events)
    stats = match_player_stats(events)
    positions = primary_positions(events)
    player_rows = []
    for pid, m in mins.items():
        s = stats.get(pid, {})
        player_rows.append({
            "match_id": match_id, "player_id": pid, "player": m["name"], "team": m["team"],
            "position": positions.get(pid, "Unknown"), "minutes": m["minutes"],
            **{k: float(s.get(k, 0.0)) for k in COUNT_METRICS},
        })

    shot_rows = []
    events_by_id = {ev["id"]: ev for ev in events}
    for ev in events:
        if ev["type"]["name"] != "Shot":
            continue
        shot = ev["shot"]
        shot_rows.append({
            "match_id": match_id,
            "event_id": ev["id"],
            "player_id": ev["player"]["id"],
            "player": ev["player"]["name"],
            "team": ev["team"]["name"],
            "period": ev["period"],
            "minute": ev["minute"],
            "x": ev["location"][0],
            "y": ev["location"][1],
            "xg": shot.get("statsbomb_xg", 0.0),
            "outcome": shot["outcome"]["name"],
            "is_goal": shot["outcome"]["name"] == "Goal",
            "body_part": shot.get("body_part", {}).get("name"),
            "shot_type": shot.get("type", {}).get("name"),
            "technique": shot.get("technique", {}).get("name"),
            "play_pattern": ev.get("play_pattern", {}).get("name"),
            "under_pressure": bool(ev.get("under_pressure", False)),
            **shot_features(ev, events_by_id),
        })
    return player_rows, shot_rows


def aggregate_players(player_match: pd.DataFrame) -> pd.DataFrame:
    """De la tabla jugador-partido a la tabla de temporada, con métricas por 90."""
    pm = player_match.copy()
    # posición principal: la que acumula más minutos
    pos = (pm.groupby(["player_id", "position"])["minutes"].sum()
             .reset_index().sort_values("minutes", ascending=False)
             .drop_duplicates("player_id").set_index("player_id")["position"])
    # equipo: el último en el que jugó (por si hubo traspaso en invierno)
    team = pm.sort_values("match_id").groupby("player_id")["team"].last()
    name = pm.groupby("player_id")["player"].first()

    agg = pm.groupby("player_id").agg(
        minutes=("minutes", "sum"), matches=("match_id", "nunique"),
        **{k: (k, "sum") for k in COUNT_METRICS},
    )
    df = agg.join(name).join(team).join(pos).reset_index()
    if "competition" in pm.columns:
        df = df.merge(pm.groupby("player_id")["competition"].first(), on="player_id")
    df["position_group"] = df["position"].map(position_group)
    for m in COUNT_METRICS:
        df[f"{m}_p90"] = df[m] / df["minutes"] * 90
    return df.sort_values("minutes", ascending=False).reset_index(drop=True)
