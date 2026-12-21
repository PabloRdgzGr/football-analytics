"""Jugadores similares: similitud del coseno sobre el perfil de percentiles.

Se compara solo dentro del mismo grupo de posición, pero entre todas las ligas
cargadas, que es el caso típico de scouting ("¿quién juega como X en otra liga?").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .percentiles import RADAR_METRICS

PCT_COLS = [f"{col}_pct" for col, _, _ in RADAR_METRICS]


def similar_players(pool: pd.DataFrame, player_id: int, n: int = 10) -> pd.DataFrame:
    target = pool.loc[pool["player_id"] == player_id].iloc[0]
    cands = pool[(pool["position_group"] == target["position_group"])
                 & (pool["player_id"] != player_id)].copy()

    # centrar en 50 para que "medio en todo" no se parezca a todo el mundo
    a = target[PCT_COLS].to_numpy(float) - 50
    b = cands[PCT_COLS].to_numpy(float) - 50
    sim = b @ a / (np.linalg.norm(b, axis=1) * np.linalg.norm(a) + 1e-9)
    cands["similarity"] = (sim * 100).round(1)
    cols = ["player", "team", "competition", "position", "minutes", "similarity"]
    return cands.sort_values("similarity", ascending=False)[cols].head(n).reset_index(drop=True)
