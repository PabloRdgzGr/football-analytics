"""Percentiles de cada jugador frente a los de su misma posición.

Cada grupo de posición tiene su propia plantilla de 12 métricas: a un central no
se le mide por sus goles ni a un delantero por sus despejes.
"""
from __future__ import annotations

import pandas as pd

# columna -> (etiqueta, menos_es_mejor)
METRICS = {
    "goals_p90": ("Goles", False),
    "npxg_p90": ("xG", False),
    "shots_p90": ("Tiros", False),
    "box_touches_p90": ("Toques\nárea", False),
    "key_passes_p90": ("Pases\nclave", False),
    "xa_p90": ("xA", False),
    "dribbles_p90": ("Regates", False),
    "progressive_passes_p90": ("Pases\nprog.", False),
    "final_third_passes_p90": ("Pases al\núlt. tercio", False),
    "box_passes_p90": ("Pases\nal área", False),
    "long_passes_p90": ("Pases\nlargos", False),
    "crosses_p90": ("Centros\ncompletados", False),
    "progressive_carries_p90": ("Conducc.\nprog.", False),
    "pass_pct": ("% pase", False),
    "turnovers_p90": ("Pérdidas", True),
    "pressures_p90": ("Presiones", False),
    "high_pressures_p90": ("Presión\nalta", False),
    "recoveries_p90": ("Recup.", False),
    "tackles_won_p90": ("Entradas", False),
    "interceptions_p90": ("Intercep.", False),
    "clearances_p90": ("Despejes", False),
    "blocks_p90": ("Bloqueos", False),
    "aerials_won_p90": ("Aéreos", False),
    "aerial_pct": ("% aéreos", False),
    "dribbled_past_p90": ("Regateado", True),
}

# Plantillas: (columna, bloque). Bloques: Ataque / Creación o Posesión / Defensa
ATTACKER = [
    ("goals_p90", "Ataque"), ("npxg_p90", "Ataque"), ("shots_p90", "Ataque"), ("box_touches_p90", "Ataque"),
    ("key_passes_p90", "Creación"), ("xa_p90", "Creación"), ("progressive_passes_p90", "Creación"),
    ("dribbles_p90", "Creación"),
    ("pressures_p90", "Defensa"), ("high_pressures_p90", "Defensa"), ("recoveries_p90", "Defensa"),
    ("aerials_won_p90", "Defensa"),
]
MIDFIELDER = [
    ("key_passes_p90", "Ataque"), ("xa_p90", "Ataque"), ("dribbles_p90", "Ataque"),
    ("pass_pct", "Posesión"), ("progressive_passes_p90", "Posesión"), ("final_third_passes_p90", "Posesión"),
    ("progressive_carries_p90", "Posesión"), ("turnovers_p90", "Posesión"),
    ("tackles_won_p90", "Defensa"), ("interceptions_p90", "Defensa"), ("recoveries_p90", "Defensa"),
    ("pressures_p90", "Defensa"),
]
FULLBACK = [
    ("crosses_p90", "Ataque"), ("box_passes_p90", "Ataque"), ("xa_p90", "Ataque"), ("dribbles_p90", "Ataque"),
    ("pass_pct", "Posesión"), ("progressive_passes_p90", "Posesión"), ("progressive_carries_p90", "Posesión"),
    ("tackles_won_p90", "Defensa"), ("interceptions_p90", "Defensa"), ("pressures_p90", "Defensa"),
    ("aerials_won_p90", "Defensa"), ("dribbled_past_p90", "Defensa"),
]
CENTREBACK = [
    ("pass_pct", "Posesión"), ("progressive_passes_p90", "Posesión"), ("long_passes_p90", "Posesión"),
    ("progressive_carries_p90", "Posesión"),
    ("aerials_won_p90", "Defensa"), ("aerial_pct", "Defensa"), ("tackles_won_p90", "Defensa"),
    ("interceptions_p90", "Defensa"), ("clearances_p90", "Defensa"), ("blocks_p90", "Defensa"),
    ("recoveries_p90", "Defensa"), ("dribbled_past_p90", "Defensa"),
]
TEMPLATES = {
    "Delanteros": ATTACKER, "Extremos": ATTACKER, "Mediapuntas": ATTACKER,
    "Centrocampistas": MIDFIELDER, "Laterales": FULLBACK, "Centrales": CENTREBACK,
}

# Compatibilidad: plantilla de atacante como (columna, etiqueta, bloque)
RADAR_METRICS = [(c, METRICS[c][0], g) for c, g in ATTACKER]


def template(position_group: str) -> list[tuple[str, str]]:
    return TEMPLATES.get(position_group, ATTACKER)


def add_percentiles(df: pd.DataFrame, min_minutes: float) -> pd.DataFrame:
    """Percentiles (0-100) de todas las métricas, dentro de cada liga y grupo de posición.

    Solo entran en la muestra jugadores con al menos `min_minutes`. En las
    métricas donde menos es mejor (pérdidas, veces regateado) se invierte el orden.
    """
    pool = df[df["minutes"] >= min_minutes].copy()
    keys = ["competition", "position_group"] if "competition" in pool.columns else ["position_group"]
    for col, (_, lower_better) in METRICS.items():
        if col not in pool.columns:
            continue
        rank = pool.groupby(keys)[col].rank(pct=True, method="average", ascending=not lower_better)
        pool[f"{col}_pct"] = (rank * 100).round().astype(int)
    return pool


def player_percentiles(pool: pd.DataFrame, player_id: int) -> pd.DataFrame:
    row = pool.loc[pool["player_id"] == player_id].iloc[0]
    return pd.DataFrame([
        {"metric": METRICS[col][0], "key": col, "group": group, "value": row[col],
         "percentile": row[f"{col}_pct"], "lower_is_better": METRICS[col][1]}
        for col, group in template(row["position_group"])
    ])
