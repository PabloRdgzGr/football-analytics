"""Estadísticas de equipo por partido y redes de pases.

Todas las coordenadas de StatsBomb están orientadas hacia la portería rival
(cada equipo ataca hacia x = 120), así que "campo propio" siempre es x < 60.
"""
from __future__ import annotations

from collections import defaultdict

DEF_ACTIONS = {"Interception", "Foul Committed", "Dribbled Past"}   # + entradas (Duel/Tackle)


def _is_tackle(ev: dict) -> bool:
    return ev["type"]["name"] == "Duel" and ev["duel"].get("type", {}).get("name") == "Tackle"


def team_match_rows(match_id: int, events: list[dict]) -> list[dict]:
    """Una fila por equipo con métricas de estilo de juego."""
    teams = [ev["team"]["name"] for ev in events if ev["type"]["name"] == "Starting XI"]
    s = {t: defaultdict(float) for t in teams}
    def_x = {t: [] for t in teams}

    for ev in events:
        team = ev.get("team", {}).get("name")
        if team not in s:
            continue
        t, etype, loc = s[team], ev["type"]["name"], ev.get("location")

        if etype == "Pass":
            p = ev["pass"]
            if p.get("type", {}).get("name") in ("Throw-in", "Kick Off", "Goal Kick", "Corner", "Free Kick"):
                continue
            t["passes"] += 1
            # pases en su propio 60 % (denominador del PPDA del rival)
            t["passes_own_60"] += loc[0] < 72
            if "outcome" in p:
                continue
            t["passes_completed"] += 1
            (x0, _), (x1, y1) = loc[:2], p["end_location"][:2]
            t["final_third_passes"] += x1 >= 80
            if x0 < 80 <= x1:  # entrada en el último tercio, por carril
                lane = "left" if y1 < 26.7 else "right" if y1 > 53.3 else "centre"
                t[f"entries_{lane}"] += 1
            t["forward_yards"] += max(x1 - x0, 0)
            t["pass_yards"] += p.get("length", 0)
            t["crosses"] += bool(p.get("cross"))
        elif etype == "Carry":
            (x0, _), (x1, y1) = loc[:2], ev["carry"]["end_location"][:2]
            if x0 < 80 <= x1:
                lane = "left" if y1 < 26.7 else "right" if y1 > 53.3 else "centre"
                t[f"entries_{lane}"] += 1
        elif etype == "Pressure":
            t["pressures"] += 1
            t["high_pressures"] += loc[0] >= 80

        if etype in DEF_ACTIONS or _is_tackle(ev):
            def_x[team].append(loc[0])
            # acciones defensivas en el 60 % más adelantado (numerador del PPDA)
            t["def_actions_high"] += loc[0] > 48

    rows = []
    for team in teams:
        opp = next((o for o in teams if o != team), None)
        t, o = s[team], s[opp] if opp else defaultdict(float)
        total_passes = t["passes"] + o["passes"]
        ft = t["final_third_passes"] + o["final_third_passes"]
        rows.append({
            "match_id": match_id, "team": team, "opponent": opp,
            "passes": t["passes"], "passes_completed": t["passes_completed"],
            "possession": round(t["passes"] / total_passes * 100, 1) if total_passes else 50.0,
            "pass_pct": round(t["passes_completed"] / t["passes"] * 100, 1) if t["passes"] else 0.0,
            # PPDA: pases que permite al rival en la salida por cada acción defensiva propia (menos = más presión)
            "ppda": round(o["passes_own_60"] / t["def_actions_high"], 2) if t["def_actions_high"] else None,
            # field tilt: % de los pases en último tercio del partido que son de este equipo
            "field_tilt": round(t["final_third_passes"] / ft * 100, 1) if ft else 50.0,
            # verticalidad: % de la distancia de pase que va hacia delante
            "directness": round(t["forward_yards"] / t["pass_yards"] * 100, 1) if t["pass_yards"] else 0.0,
            "def_line_height": round(sum(def_x[team]) / len(def_x[team]), 1) if def_x[team] else None,
            "entries_left": t["entries_left"], "entries_centre": t["entries_centre"],
            "entries_right": t["entries_right"], "crosses": t["crosses"],
            "pressures": t["pressures"], "high_pressures": t["high_pressures"],
        })
    return rows


def pass_network_rows(match_id: int, events: list[dict]) -> tuple[list[dict], list[dict]]:
    """Red de pases de cada equipo hasta su primer cambio (o expulsión).

    Devuelve (nodos: posición media de cada jugador, aristas: pases completados entre pares).
    """
    lineup: dict[str, dict[int, dict]] = {}
    for ev in events:
        if ev["type"]["name"] == "Starting XI":
            lineup[ev["team"]["name"]] = {
                sl["player"]["id"]: {"name": sl["player"]["name"].replace("''", "'"),
                                     "jersey": sl.get("jersey_number"), "position": sl["position"]["name"]}
                for sl in ev["tactics"]["lineup"]}

    cut: dict[str, tuple] = {}   # momento del primer cambio de cada equipo
    for ev in events:
        team = ev.get("team", {}).get("name")
        is_red = any(ev.get(k, {}).get("card", {}).get("name") in ("Red Card", "Second Yellow")
                     for k in ("bad_behaviour", "foul_committed"))
        if team in lineup and team not in cut and (ev["type"]["name"] == "Substitution" or is_red):
            cut[team] = (ev["period"], ev["minute"], ev["second"])

    locs: dict[tuple, list] = defaultdict(list)
    edges: dict[tuple, int] = defaultdict(int)
    for ev in events:
        team = ev.get("team", {}).get("name")
        if team not in lineup or (ev["period"], ev["minute"], ev["second"]) >= cut.get(team, (9, 0, 0)):
            continue
        pid = ev.get("player", {}).get("id")
        if pid not in lineup[team]:
            continue
        etype = ev["type"]["name"]
        if etype == "Pass":
            p = ev["pass"]
            if p.get("type", {}).get("name") in ("Throw-in", "Kick Off", "Goal Kick", "Corner", "Free Kick"):
                continue
            locs[(team, pid)].append(ev["location"][:2])
            rec = p.get("recipient", {}).get("id")
            if "outcome" not in p and rec in lineup[team]:
                edges[(team, pid, rec)] += 1
        elif etype == "Ball Receipt*" and "ball_receipt" not in ev:
            locs[(team, pid)].append(ev["location"][:2])

    nodes = []
    for (team, pid), pts in locs.items():
        info = lineup[team][pid]
        nodes.append({"match_id": match_id, "team": team, "player_id": pid, "player": info["name"],
                      "jersey": info["jersey"], "position": info["position"],
                      "x": round(sum(p[0] for p in pts) / len(pts), 1),
                      "y": round(sum(p[1] for p in pts) / len(pts), 1), "touches": len(pts),
                      "until_minute": cut.get(team, (2, 90, 0))[1]})
    edge_rows = [{"match_id": match_id, "team": t, "passer": a, "recipient": b, "n": n}
                 for (t, a, b), n in edges.items()]
    return nodes, edge_rows


# ---------------------------------------------------------------------------
# Puntos esperados (xPts)
# ---------------------------------------------------------------------------
def goals_distribution(shot_xgs) -> "np.ndarray":
    """Distribución exacta del nº de goles si cada tiro es un ensayo de Bernoulli con p = xG
    (Poisson-binomial, por convolución)."""
    import numpy as np
    dist = np.array([1.0])
    for p in shot_xgs:
        dist = np.convolve(dist, [1 - p, p])
    return dist


def expected_points(xgs_a, xgs_b) -> tuple[float, float, dict]:
    """xPts de cada equipo y probabilidades de victoria/empate/derrota a partir de sus tiros."""
    import numpy as np
    da, db = goals_distribution(xgs_a), goals_distribution(xgs_b)
    joint = np.outer(da, db)                      # P(goles A = i, goles B = j)
    p_a = float(np.tril(joint, -1).sum())          # i > j
    p_draw = float(np.trace(joint))
    p_b = 1 - p_a - p_draw
    return 3 * p_a + p_draw, 3 * p_b + p_draw, {"win": p_a, "draw": p_draw, "loss": p_b}
