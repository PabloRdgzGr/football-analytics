"""Jugadores similares: similitud del coseno sobre el perfil de percentiles.

Se usa la plantilla de métricas de la posición y se compara dentro del mismo grupo,
entre todas las ligas cargadas ("¿quién juega como X en otra liga?").

Fiabilidad: un perfil sacado de 5 partidos de un Mundial tiene mucho más ruido que
uno de 35 de liga, así que:
- por defecto solo se buscan perfiles del mismo tipo de muestra (liga con liga,
  torneo con torneo); el otro tipo va aparte (`scope`);
- un jugador de torneo necesita al menos 450 minutos (5 partidos) para salir;
- el % de parecido se multiplica por la fiabilidad de la muestra del candidato,
  m / (m + 300), relativa a una temporada completa (3.000 min). Un 85 % con 450
  minutos acaba valiendo menos que un 85 % con 3.000.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .percentiles import template

SIMILAR_MIN_TOURNAMENT = 450
RELIABILITY_K = 300.0
FULL_SEASON = 3000.0
SCOPES = ("same", "other", "all", "league")


def is_league(competition: str) -> bool:
    return str(competition).endswith("15/16")


def reliability(minutes) -> np.ndarray:
    """Factor 0-1 de fiabilidad de una muestra (1 = una temporada completa)."""
    m = np.asarray(minutes, float)
    return np.minimum((m / (m + RELIABILITY_K)) / (FULL_SEASON / (FULL_SEASON + RELIABILITY_K)), 1.0)


def reliability_label(minutes: float) -> str:
    return "alta" if minutes >= 1800 else "media" if minutes >= 900 else "baja"


def similar_players(pool: pd.DataFrame, player_id: int, n: int = 10, scope: str = "same") -> pd.DataFrame:
    """`scope`: same (mismo tipo de muestra), other (el otro tipo), all, league (misma competición)."""
    target = pool.loc[pool["player_id"] == player_id].iloc[0]
    pct_cols = [f"{col}_pct" for col, _ in template(target["position_group"])]
    cands = pool[(pool["position_group"] == target["position_group"]) & (pool["player_id"] != player_id)]
    league_c = cands["competition"].map(is_league)
    if scope == "same":
        cands = cands[league_c == is_league(target["competition"])]
    elif scope == "other":
        cands = cands[league_c != is_league(target["competition"])]
    elif scope == "league":
        cands = cands[cands["competition"] == target["competition"]]
    cands = cands[cands["competition"].map(is_league) | (cands["minutes"] >= SIMILAR_MIN_TOURNAMENT)].copy()
    if cands.empty:
        return pd.DataFrame(columns=["player_id", "player", "team", "competition", "position", "minutes",
                                     "similarity", "similarity_raw", "reliability"])

    # centrar en 50 para que "medio en todo" no se parezca a todo el mundo
    a = target[pct_cols].to_numpy(float) - 50
    b = cands[pct_cols].to_numpy(float) - 50
    sim = b @ a / (np.linalg.norm(b, axis=1) * np.linalg.norm(a) + 1e-9) * 100
    cands["similarity_raw"] = sim.round(1)
    cands["similarity"] = (sim * reliability(cands["minutes"])).round(1)
    cands["reliability"] = cands["minutes"].map(reliability_label)
    cands = cands[cands["similarity"] > 0]               # perfiles opuestos no son "similares"
    cols = ["player_id", "player", "team", "competition", "position", "minutes", "similarity",
            "similarity_raw", "reliability"]
    return cands.sort_values("similarity", ascending=False)[cols].head(n).reset_index(drop=True)
