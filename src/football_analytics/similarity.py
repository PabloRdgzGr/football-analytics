"""Jugadores similares: similitud del coseno sobre el perfil de percentiles.

Se usa la plantilla de métricas de la posición y se compara solo dentro del mismo grupo, pero entre todas las ligas
cargadas, que es el caso típico de scouting ("¿quién juega como X en otra liga?").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .percentiles import template


def similar_players(pool: pd.DataFrame, player_id: int, n: int = 10) -> pd.DataFrame:
    target = pool.loc[pool["player_id"] == player_id].iloc[0]
    pct_cols = [f"{col}_pct" for col, _ in template(target["position_group"])]
    cands = pool[(pool["position_group"] == target["position_group"])
                 & (pool["player_id"] != player_id)].copy()

    # centrar en 50 para que "medio en todo" no se parezca a todo el mundo
    a = target[pct_cols].to_numpy(float) - 50
    b = cands[pct_cols].to_numpy(float) - 50
    sim = b @ a / (np.linalg.norm(b, axis=1) * np.linalg.norm(a) + 1e-9)
    cands["similarity"] = (sim * 100).round(1)
    cols = ["player_id", "player", "team", "competition", "position", "minutes", "similarity"]
    return cands.sort_values("similarity", ascending=False)[cols].head(n).reset_index(drop=True)
