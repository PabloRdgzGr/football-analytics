"""Porteros: modelo de xG a puerta (xGOT) y goles evitados.

El xG normal dice lo buena que es una ocasión ANTES del tiro. Para juzgar a un
portero solo importan los tiros que van entre los tres palos, así que se entrena
un segundo modelo: probabilidad de gol de un tiro A PUERTA según su contexto.

    goles evitados = goles que "debería" haber encajado (suma de xGOT) − goles encajados

Limitación honesta: StatsBomb Open Data no trae a qué parte de la portería va el
balón, así que este xGOT no distingue un tiro a la escuadra de uno al centro
(el "post-shot xG" de los proveedores sí). Por eso los goles evitados son
orientativos.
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
