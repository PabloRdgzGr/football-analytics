"""Percentiles de cada jugador frente a los de su misma posición."""
from __future__ import annotations

import pandas as pd

# (columna, etiqueta, grupo) en el orden en que se dibujan en el radar
RADAR_METRICS = [
    ("goals_p90", "Goles", "Ataque"),
    ("npxg_p90", "xG", "Ataque"),
    ("shots_p90", "Tiros", "Ataque"),
    ("box_touches_p90", "Toques\nárea", "Ataque"),
    ("key_passes_p90", "Pases\nclave", "Creación"),
    ("xa_p90", "xA", "Creación"),
    ("progressive_passes_p90", "Pases\nprog.", "Creación"),
    ("dribbles_p90", "Regates", "Creación"),
    ("pressures_p90", "Presiones", "Defensa"),
    ("recoveries_p90", "Robos", "Defensa"),
    ("aerials_won_p90", "Aéreos", "Defensa"),
    ("blocks_p90", "Bloqueos", "Defensa"),
]


def add_percentiles(df: pd.DataFrame, min_minutes: float) -> pd.DataFrame:
    """Calcula percentiles (0-100) dentro de cada grupo de posición.

    Solo entran en la muestra jugadores con al menos `min_minutes`.
    """
    pool = df[df["minutes"] >= min_minutes].copy()
    keys = ["competition", "position_group"] if "competition" in pool.columns else ["position_group"]
    for col, _, _ in RADAR_METRICS:
        pool[f"{col}_pct"] = (
            pool.groupby(keys)[col].rank(pct=True, method="average") * 100
        ).round().astype(int)
    return pool


def player_percentiles(pool: pd.DataFrame, player_id: int) -> pd.DataFrame:
    row = pool.loc[pool["player_id"] == player_id].iloc[0]
    return pd.DataFrame(
        [{"metric": label, "group": group, "value": row[col], "percentile": row[f"{col}_pct"]}
         for col, label, group in RADAR_METRICS]
    )
