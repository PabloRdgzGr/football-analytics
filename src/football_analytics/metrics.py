"""Métricas por jugador (totales y por 90) desde eventos de StatsBomb.

Coordenadas StatsBomb: campo de 120 x 80, ataque siempre hacia x = 120.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict

import pandas as pd

from .minutes import minutes_played, primary_positions
from .teams import pass_network_rows, team_match_rows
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

# Métricas que se suman y se pasan a "por 90"
COUNT_METRICS = [
    # ataque
    "goals", "npxg", "shots", "box_touches", "key_passes", "xa", "dribbles",
    # posesión
    "passes_attempted", "passes_completed", "progressive_passes", "final_third_passes",
    "box_passes", "long_passes", "crosses", "crosses_attempted", "progressive_carries", "turnovers", "touches",
    # defensa
    "pressures", "high_pressures", "recoveries", "tackles_won", "interceptions", "clearances",
    "blocks", "aerials_won", "aerials_lost", "dribbled_past", "fouls",
    # contexto (perfil por posición)
    "np_shots", "np_sot", "box_receptions", "dribbles_attempted",
    "passes_attempted_up", "passes_completed_up", "turnovers_own_half",
    "counterpressures", "counterpress_recoveries", "pressure_regains", "pressures_opp_half",
    "tackle_duels", "errors", "def_actions", "def_x_sum",
    # porteros (las paradas y goles encajados se calculan desde la tabla de tiros)
    "gk_claims", "gk_sweeper",
]

# Acciones defensivas que se ajustan por posesión: se reescalan como si el rival
# hubiera tenido el balón el 50 % del partido (si lo tuvo el 70 %, defendiste más).
POSSESSION_ADJUSTED = ["tackles_won", "interceptions", "recoveries", "pressures", "high_pressures",
                       "blocks", "clearances"]

# Rejilla para mapas de calor: celdas de 2 x 2 yardas (60 x 40). El suavizado
# (filtro gaussiano) se hace después, en la API, con un radio definido en yardas.
CELL = 2
GRID_X, GRID_Y = 120 // CELL, 80 // CELL
TOUCH_TYPES = {"Pass", "Carry", "Shot", "Dribble", "Clearance", "Interception", "Ball Recovery",
               "Block", "Miscontrol", "Dispossessed", "Ball Receipt*"}
DEFENSIVE_TYPES = {"Pressure", "Interception", "Ball Recovery", "Block", "Clearance", "Foul Committed"}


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


def _completed(p: dict) -> bool:
    return "outcome" not in p


def _is_progressive_carry(ev: dict) -> bool:
    """Conducción que acerca el balón al menos 10 yardas a portería y acaba en el último 60 %."""
    (x0, y0), (x1, y1) = ev["location"][:2], ev["carry"]["end_location"][:2]
    return x1 >= 48 and _dist(x0, y0) - _dist(x1, y1) >= 10


def _cell(loc) -> tuple[int, int]:
    gx = min(max(int(loc[0] // CELL), 0), GRID_X - 1)
    gy = min(max(int(loc[1] // CELL), 0), GRID_Y - 1)
    return gx, gy


ON_TARGET = {"Goal", "Saved", "Saved to Post"}
RECOVERY_WINDOW = 5.0    # segundos: "tras pérdida" y "presión que recupera" (estándar de StatsBomb)


def _secs(ev: dict) -> float:
    """Segundos desde el inicio del periodo (el timestamp de StatsBomb se reinicia en cada parte)."""
    h, m, s = ev.get("timestamp", "00:00:00").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


_WON = {"Won", "Success", "Success In Play", "Success Out"}


def _controls(ev: dict) -> bool:
    """¿El equipo del evento tiene el balón controlado en ese momento?"""
    n = ev["type"]["name"]
    if n in ("Pass", "Carry", "Shot", "Dribble"):
        return True
    if n == "Ball Receipt*":
        return "ball_receipt" not in ev                      # recepción fallida = no controla
    if n == "Ball Recovery":
        return not ev.get("ball_recovery", {}).get("recovery_failure")
    if n == "Interception":
        return ev["interception"]["outcome"]["name"] in _WON
    if n == "Duel":
        d = ev["duel"]
        return d.get("type", {}).get("name") == "Tackle" and d.get("outcome", {}).get("name") in _WON
    return False


class _Control:
    """Línea de tiempo de quién controla el balón (acción a acción).

    Sirve para dos métricas de contexto:
    - presión que recupera: tras la presión, su equipo controla el balón en ≤5 s;
    - recuperación tras pérdida: el equipo recupera ≤5 s después de haberlo perdido.
    Se usa el control acción a acción y no la "posesión" de StatsBomb, que solo cambia
    cuando el rival se asienta con el balón y se dejaba fuera muchas recuperaciones.
    """

    def __init__(self, events: list[dict]):
        self.idx, self.team, self.period, self.t = [], [], [], []
        for i, ev in enumerate(events):
            if ev.get("team", {}).get("id") is not None and _controls(ev):
                self.idx.append(i)
                self.team.append(ev["team"]["id"])
                self.period.append(ev.get("period", 1))
                self.t.append(_secs(ev))

    def regained_after(self, i: int, ev: dict, team_id: int) -> bool:
        period, t = ev.get("period", 1), _secs(ev)
        for k in range(bisect_right(self.idx, i), len(self.idx)):
            if self.period[k] != period or self.t[k] - t > RECOVERY_WINDOW:
                return False
            if self.team[k] == team_id:
                return True
        return False

    def after_loss(self, i: int, ev: dict, team_id: int) -> bool:
        k = bisect_left(self.idx, i) - 1                      # último control ANTES de esta acción
        if k < 0 or self.team[k] == team_id:
            return False                                       # ya lo tenía su equipo: no es recuperar
        rival = self.team[k]
        while k > 0 and self.team[k - 1] == rival:             # inicio de la racha del rival = la pérdida
            k -= 1
        if k == 0 or self.team[k - 1] != team_id:
            return False
        return self.period[k] == ev.get("period", 1) and 0 <= _secs(ev) - self.t[k] <= RECOVERY_WINDOW


def match_player_stats(events: list[dict]) -> tuple[dict, dict, list]:
    """Recorre los eventos de un partido.

    Devuelve (métricas por jugador, rejillas por jugador, acciones progresivas).
    """
    poss = _Control(events)
    stats: dict[int, dict] = defaultdict(lambda: defaultdict(float))
    grids: dict[tuple, int] = defaultdict(int)       # (player, tipo, gx, gy) -> n
    progressive: list[dict] = []                     # flechas de pases/conducciones progresivas
    shot_xg = {ev["id"]: ev["shot"].get("statsbomb_xg", 0.0)
               for ev in events if ev["type"]["name"] == "Shot"}

    for i, ev in enumerate(events):
        if "player" not in ev:
            continue
        pid, etype, s = ev["player"]["id"], ev["type"]["name"], stats[ev["player"]["id"]]
        loc = ev.get("location")
        failed_receipt = etype == "Ball Receipt*" and "ball_receipt" in ev
        team_id = ev.get("team", {}).get("id")
        if etype == "Ball Receipt*" and not failed_receipt and _in_box(loc):
            s["box_receptions"] += 1

        # saques de centro y su recepción: crearían un falso foco en el círculo central
        kick_off = (ev.get("play_pattern", {}).get("name") == "From Kick Off" and loc
                    and math.hypot(loc[0] - 60, loc[1] - 40) < 6)
        if loc and etype in TOUCH_TYPES and not failed_receipt:
            s["touches"] += 1
            if not kick_off:
                grids[(pid, "touches", *_cell(loc))] += 1
            if _in_box(loc) and etype in ("Pass", "Carry", "Ball Receipt*", "Shot", "Dribble"):
                s["box_touches"] += 1
        if loc and etype in DEFENSIVE_TYPES:
            grids[(pid, "defensive", *_cell(loc))] += 1

        if etype == "Shot":
            shot = ev["shot"]
            s["shots"] += 1
            if shot.get("type", {}).get("name") != "Penalty":
                s["np_shots"] += 1
                s["np_sot"] += shot["outcome"]["name"] in ON_TARGET
                s["npxg"] += shot.get("statsbomb_xg", 0.0)
                s["goals"] += shot["outcome"]["name"] == "Goal"
            s["aerials_won"] += bool(shot.get("aerial_won"))
        elif etype == "Pass":
            p = ev["pass"]
            ptype = p.get("type", {}).get("name")
            s["aerials_won"] += bool(p.get("aerial_won"))
            if p.get("shot_assist") or p.get("goal_assist"):
                s["key_passes"] += 1
                s["xa"] += shot_xg.get(p.get("assisted_shot_id"), 0.0)
            if ptype == "Throw-in":
                continue
            s["passes_attempted"] += 1
            s["crosses_attempted"] += bool(p.get("cross"))
            under = bool(ev.get("under_pressure"))
            s["passes_attempted_up"] += under
            if not _completed(p):
                continue
            s["passes_completed"] += 1
            s["passes_completed_up"] += under
            (x0, y0), (x1, y1) = loc[:2], p["end_location"][:2]
            if _is_progressive(ev):
                s["progressive_passes"] += 1
                progressive.append({"player_id": pid, "kind": "pass", "x": x0, "y": y0, "end_x": x1, "end_y": y1})
            if x0 < 80 <= x1:
                s["final_third_passes"] += 1
            if _in_box(p["end_location"]) and not _in_box(loc) and ptype != "Corner":
                s["box_passes"] += 1
            if p.get("length", 0) >= 30:
                s["long_passes"] += 1
            if p.get("cross"):
                s["crosses"] += 1
        elif etype == "Carry":
            if _is_progressive_carry(ev):
                s["progressive_carries"] += 1
                (x0, y0), (x1, y1) = loc[:2], ev["carry"]["end_location"][:2]
                progressive.append({"player_id": pid, "kind": "carry", "x": x0, "y": y0, "end_x": x1, "end_y": y1})
        elif etype == "Dribble":
            s["dribbles_attempted"] += 1
            s["dribbles"] += ev["dribble"]["outcome"]["name"] == "Complete"
        elif etype == "Pressure":
            s["pressures"] += 1
            s["high_pressures"] += loc[0] >= 80
            s["pressures_opp_half"] += loc[0] >= 60
            s["counterpressures"] += bool(ev.get("counterpress"))
            s["pressure_regains"] += poss.regained_after(i, ev, team_id)
        elif etype == "Ball Recovery" and not ev.get("ball_recovery", {}).get("recovery_failure"):
            s["recoveries"] += 1
            _defensive_action(s, loc, poss.after_loss(i, ev, team_id))
        elif etype == "Interception" and ev["interception"]["outcome"]["name"] in ("Won", "Success In Play", "Success Out"):
            s["interceptions"] += 1
            _defensive_action(s, loc, poss.after_loss(i, ev, team_id))
        elif etype == "Duel":
            d = ev["duel"]
            dtype, outcome = d.get("type", {}).get("name"), d.get("outcome", {}).get("name")
            if dtype == "Aerial Lost":
                s["aerials_lost"] += 1
            elif dtype == "Tackle":
                s["tackle_duels"] += 1
                if outcome in ("Won", "Success", "Success In Play", "Success Out"):
                    s["tackles_won"] += 1
                    grids[(pid, "defensive", *_cell(loc))] += 1
                    _defensive_action(s, loc, poss.after_loss(i, ev, team_id))
        elif etype == "Block":
            s["blocks"] += 1
            _defensive_action(s, loc, False)
        elif etype == "Clearance":
            s["clearances"] += 1
            _defensive_action(s, loc, False)
            s["aerials_won"] += bool(ev.get("clearance", {}).get("aerial_won"))
        elif etype == "Miscontrol":
            s["turnovers"] += 1
            s["turnovers_own_half"] += bool(loc) and loc[0] < 60
            s["aerials_won"] += bool(ev.get("miscontrol", {}).get("aerial_won"))
        elif etype == "Dispossessed":
            s["turnovers"] += 1
            s["turnovers_own_half"] += bool(loc) and loc[0] < 60
        elif etype == "Error":
            s["errors"] += 1
        elif etype == "Dribbled Past":
            s["dribbled_past"] += 1
        elif etype == "Foul Committed":
            s["fouls"] += 1
        elif etype == "Goal Keeper":
            gtype = ev["goalkeeper"].get("type", {}).get("name")
            s["gk_claims"] += gtype in ("Collected", "Punch")      # centros atrapados o despejados de puños
            s["gk_sweeper"] += gtype == "Keeper Sweeper"           # salidas como líbero
    return stats, grids, progressive


def _defensive_action(s: dict, loc, after_loss: bool) -> None:
    """Acción defensiva con balón (entrada, intercepción, recuperación, bloqueo, despeje):
    suma su altura para la "altura media" y cuenta si llega justo tras perder el balón."""
    if loc:
        s["def_actions"] += 1
        s["def_x_sum"] += loc[0]
    s["counterpress_recoveries"] += after_loss


def match_tables(match_id: int, events: list[dict]) -> dict[str, list[dict]]:
    """Procesa un partido y devuelve sus tablas: players, shots, grids y progressive.

    Es la unidad del pipeline: cada partido se procesa y se descarta, así se
    pueden recorrer ligas enteras sin cargar gigas de JSON en memoria.
    """
    # las tandas de penaltis (periodo 5) no son parte del partido: ni goles, ni tiros, ni minutos
    events = [ev for ev in events if ev.get("period", 1) < 5]
    mins = minutes_played(events)
    stats, grids, progressive = match_player_stats(events)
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
    # portero que recibe cada tiro: el evento "Goal Keeper" relacionado con el tiro
    gk_of_shot = {}
    for ev in events:
        if ev["type"]["name"] == "Goal Keeper" and "player" in ev:
            for rid in ev.get("related_events", []):
                gk_of_shot[rid] = ev["player"]["id"]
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
            # a qué punto de la portería va (solo tiros que llegan a la línea de gol)
            "end_y": shot.get("end_location", [None, None])[1] if len(shot.get("end_location", [])) > 1 else None,
            "end_z": shot["end_location"][2] if len(shot.get("end_location", [])) > 2 else None,
            "xg": shot.get("statsbomb_xg", 0.0),
            "outcome": shot["outcome"]["name"],
            "is_goal": shot["outcome"]["name"] == "Goal",
            "body_part": shot.get("body_part", {}).get("name"),
            "shot_type": shot.get("type", {}).get("name"),
            "technique": shot.get("technique", {}).get("name"),
            "play_pattern": ev.get("play_pattern", {}).get("name"),
            "under_pressure": bool(ev.get("under_pressure", False)),
            "gk_id": gk_of_shot.get(ev["id"]),
            **shot_features(ev, events_by_id),
        })
    grid_rows = [{"match_id": match_id, "player_id": p, "kind": k, "gx": gx, "gy": gy, "n": n}
                 for (p, k, gx, gy), n in grids.items()]
    for row in progressive:
        row["match_id"] = match_id
    nodes, edges = pass_network_rows(match_id, events)
    return {"players": player_rows, "shots": shot_rows, "grids": grid_rows, "progressive": progressive,
            "team_match": team_match_rows(match_id, events), "network_nodes": nodes, "network_edges": edges}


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

    if "possession" in pm:
        # factor = 50 / posesión del rival, acotado para no exagerar partidos extremos
        factor = (50 / (100 - pm["possession"]).clip(lower=1)).clip(0.6, 1.6)
        pm = pd.concat([pm, pd.DataFrame({f"{m}_padj": pm[m] * factor for m in POSSESSION_ADJUSTED})], axis=1)
    adj = [f"{m}_padj" for m in POSSESSION_ADJUSTED if f"{m}_padj" in pm]
    agg = pm.groupby("player_id").agg(
        minutes=("minutes", "sum"), matches=("match_id", "nunique"),
        **{k: (k, "sum") for k in COUNT_METRICS + adj},
    )
    df = agg.join(name).join(team).join(pos).reset_index()
    if "competition" in pm.columns:
        df = df.merge(pm.groupby("player_id")["competition"].first(), on="player_id")
    df["position_group"] = df["position"].map(position_group)
    per90 = {f"{m}_p90": df[m] / df["minutes"] * 90 for m in COUNT_METRICS}
    per90.update({f"{m}_padj_p90": df[f"{m}_padj"] / df["minutes"] * 90
                  for m in POSSESSION_ADJUSTED if f"{m}_padj" in df})
    df = pd.concat([df, pd.DataFrame(per90, index=df.index)], axis=1)
    # ratios (no por 90)
    df["pass_pct"] = (df["passes_completed"] / df["passes_attempted"].where(df["passes_attempted"] > 0) * 100).fillna(0)
    aerials = df["aerials_won"] + df["aerials_lost"]
    df["aerial_pct"] = (df["aerials_won"] / aerials.where(aerials > 0) * 100).fillna(0)
    df["cross_pct"] = (df["crosses"] / df["crosses_attempted"].where(df["crosses_attempted"] > 0) * 100).fillna(0)

    df = df.copy()   # desfragmenta antes de añadir las columnas de ratios

    def ratio(num, den, default=0.0):
        return (df[num] / df[den].where(df[den] > 0) * 100).fillna(default)
    df["pass_pct_up"] = ratio("passes_completed_up", "passes_attempted_up")
    df["passes_attempted_calm"] = df["passes_attempted"] - df["passes_attempted_up"]
    df["passes_completed_calm"] = df["passes_completed"] - df["passes_completed_up"]
    df["pass_pct_calm"] = ratio("passes_completed_calm", "passes_attempted_calm")
    df["pressure_regain_pct"] = ratio("pressure_regains", "pressures")
    df["ground_duels"] = df["tackle_duels"] + df["dribbled_past"]       # duelos defensivos en el suelo
    df["aerials_total"] = df["aerials_won"] + df["aerials_lost"]
    df["ground_duel_pct"] = ratio("tackles_won", "ground_duels")
    df["sot_pct"] = ratio("np_sot", "np_shots")
    df["dribble_pct"] = ratio("dribbles", "dribbles_attempted")
    df["counterpress_share"] = ratio("counterpressures", "pressures")
    df["opp_half_pressure_share"] = ratio("pressures_opp_half", "pressures")
    df["xg_per_shot"] = (df["npxg"] / df["np_shots"].where(df["np_shots"] > 0)).fillna(0)
    df["goals_minus_xg"] = df["goals"] - df["npxg"]                     # goles ya son sin penalti
    df["goals_minus_xg_p90"] = df["goals_minus_xg"] / df["minutes"] * 90
    df["def_height"] = (df["def_x_sum"] / df["def_actions"].where(df["def_actions"] > 0)).fillna(0)
    return df.sort_values("minutes", ascending=False).reset_index(drop=True)
