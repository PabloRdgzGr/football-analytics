"""Porteros: modelo de xG a puerta (xGOT) y goles evitados.

El xG normal dice lo buena que es una ocasión ANTES del tiro. Para juzgar a un
portero solo importan los tiros que van entre los tres palos, así que se entrena
un segundo modelo: probabilidad de gol de un tiro A PUERTA según su contexto.

    goles evitados = goles que "debería" haber encajado (suma de xGOT) − goles encajados

El modelo usa también a qué punto de la portería va el balón (lado y altura, del
end_location del tiro): un disparo pegado al palo vale más que uno al centro. Es un
"post-shot xG" de verdad y mejora mucho al que no lo tiene (log loss 0,411 frente a 0,472).
"""
from __future__ import annotations

import pandas as pd

ON_TARGET = {"Goal", "Saved", "Saved to Post"}


def on_target_shots(shots: pd.DataFrame) -> pd.DataFrame:
    """Tiros a puerta sin penaltis (y con portero identificado)."""
    s = shots[(shots["shot_type"] != "Penalty") & shots["outcome"].isin(ON_TARGET)]
    return s.dropna(subset=["gk_id"]).reset_index(drop=True)


def goalkeeper_table(shots_with_xgot: pd.DataFrame) -> pd.DataFrame:
    """Por portero: tiros a puerta recibidos, paradas, goles, xGOT y goles evitados."""
    s = shots_with_xgot
    keys = ["gk_id", "competition"] if "competition" in s else ["gk_id"]
    g = s.groupby(keys).agg(sot_faced=("is_goal", "size"), goals_conceded=("is_goal", "sum"),
                               xgot_faced=("xgot", "sum"))
    g["saves"] = g["sot_faced"] - g["goals_conceded"]
    g["save_pct"] = g["saves"] / g["sot_faced"] * 100
    g["goals_prevented"] = g["xgot_faced"] - g["goals_conceded"]
    g = g.reset_index().rename(columns={"gk_id": "player_id"})
    g["player_id"] = g["player_id"].astype(int)
    return g


def add_goalkeeper_metrics(players: pd.DataFrame, gk: pd.DataFrame) -> pd.DataFrame:
    keys = ["player_id", "competition"] if "competition" in gk and "competition" in players else ["player_id"]
    df = players.merge(gk, on=keys, how="left")
    for c in ["sot_faced", "goals_conceded", "xgot_faced", "saves", "goals_prevented"]:
        df[c] = df[c].fillna(0.0)
        df[f"{c}_p90"] = df[c] / df["minutes"] * 90
    df["save_pct"] = df["save_pct"].fillna(0.0)
    return df


def shooter_table(shots: pd.DataFrame, on_target_with_xgot: pd.DataFrame) -> pd.DataFrame:
    """Por tirador: calidad de remate = xGOT − xG (sin penaltis).

    xG valora la ocasión antes del tiro; xGOT, el tiro ya hecho (a puerta y dónde va).
    Un tiro fuera vale 0 de xGOT. Si la suma de xGOT supera a la de xG, el jugador
    coloca sus tiros mejor de lo que "pedían" sus ocasiones.
    """
    keys = ["player_id", "competition"] if "competition" in shots else ["player_id"]
    np_shots = shots[shots["shot_type"] != "Penalty"]
    xg = np_shots.groupby(keys)["xg_model"].sum().rename("np_xg_model")
    xgot = on_target_with_xgot.groupby(keys)["xgot"].sum().rename("np_xgot")
    t = pd.concat([xg, xgot], axis=1).fillna(0.0)
    t["shot_placement"] = t["np_xgot"] - t["np_xg_model"]
    return t.reset_index()


def add_shooter_metrics(players: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    keys = ["player_id", "competition"] if "competition" in table else ["player_id"]
    out = players.merge(table, on=keys, how="left")
    out[["np_xg_model", "np_xgot", "shot_placement"]] = out[["np_xg_model", "np_xgot", "shot_placement"]].fillna(0.0)
    out["shot_placement_p90"] = out["shot_placement"] / out["minutes"] * 90
    return out
