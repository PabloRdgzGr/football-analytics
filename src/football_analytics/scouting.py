"""Buscador de perfiles: jugadores que cumplen varios criterios a la vez.

Cada criterio es un percentil mínimo en una métrica ("≥80 en centros"). Se usan
percentiles y no valores porque son comparables entre ligas y posiciones, y porque
en las métricas donde menos es mejor (pérdidas, veces regateado) el percentil ya
está invertido: "≥70" siempre significa "mejor que el 70 %".

Los resultados se ordenan por la media de los percentiles de los criterios. Si
pocos jugadores cumplen todo, también se devuelven los que se quedan cerca
(fallan un solo criterio por poco), que en scouting suelen ser igual de útiles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .percentiles import METRICS

NEAR_GAP = 10          # "se queda cerca": falla un criterio por 10 puntos de percentil o menos

# Plantillas de búsqueda típicas de un departamento de scouting
PRESETS = [
    {"key": "lateral-ofensivo", "label": "Lateral ofensivo", "groups": ["Laterales"],
     "description": "Llega arriba, centra y genera ocasiones por su banda.",
     "criteria": [("crosses_p90", 75), ("box_passes_p90", 70), ("progressive_carries_p90", 65), ("xa_p90", 65)]},
    {"key": "lateral-defensivo", "label": "Lateral defensivo", "groups": ["Laterales"],
     "description": "Gana duelos, no se deja superar y corta líneas de pase.",
     "criteria": [("ground_duel_pct", 70), ("tackles_won_padj_p90", 65), ("dribbled_past_p90", 60),
                  ("interceptions_padj_p90", 60)]},
    {"key": "central-salida", "label": "Central con salida de balón", "groups": ["Centrales"],
     "description": "Inicia el juego con precisión, también bajo presión.",
     "criteria": [("pass_pct", 75), ("pass_pct_up", 75), ("progressive_passes_p90", 70), ("long_passes_p90", 60)]},
    {"key": "central-dominante", "label": "Central dominante", "groups": ["Centrales"],
     "description": "Manda en el juego aéreo y protege el área.",
     "criteria": [("aerials_won_p90", 75), ("aerial_pct", 70), ("clearances_padj_p90", 65), ("blocks_padj_p90", 60)]},
    {"key": "pivote-recuperador", "label": "Pivote recuperador", "groups": ["Centrocampistas"],
     "description": "Roba, intercepta y reacciona en cuanto su equipo pierde el balón.",
     "criteria": [("recoveries_padj_p90", 75), ("interceptions_padj_p90", 70), ("tackles_won_padj_p90", 70),
                  ("counterpress_recoveries_p90", 65)]},
    {"key": "organizador", "label": "Medio organizador", "groups": ["Centrocampistas"],
     "description": "Hace avanzar al equipo con pase sin perder el balón.",
     "criteria": [("pass_pct_up", 75), ("progressive_passes_p90", 75), ("final_third_passes_p90", 70),
                  ("turnovers_p90", 60)]},
    {"key": "box-to-box", "label": "Box to box", "groups": ["Centrocampistas"],
     "description": "Recorre el campo: conduce, recupera, presiona y pisa el área.",
     "criteria": [("progressive_carries_p90", 65), ("recoveries_padj_p90", 65), ("box_touches_p90", 60),
                  ("pressures_padj_p90", 65)]},
    {"key": "extremo-desequilibrante", "label": "Extremo desequilibrante", "groups": ["Extremos"],
     "description": "Encara, regatea con éxito y lleva el balón hacia el área.",
     "criteria": [("dribbles_p90", 80), ("dribble_pct", 60), ("progressive_carries_p90", 75), ("key_passes_p90", 65)]},
    {"key": "mediapunta-creativo", "label": "Mediapunta creativo", "groups": ["Mediapuntas", "Extremos"],
     "description": "Último pase: genera ocasiones para los demás.",
     "criteria": [("key_passes_p90", 80), ("xa_p90", 75), ("box_passes_p90", 70)]},
    {"key": "delantero-area", "label": "Delantero de área", "groups": ["Delanteros"],
     "description": "Vive en el área y remata ocasiones de calidad.",
     "criteria": [("npxg_p90", 80), ("box_touches_p90", 80), ("box_receptions_p90", 75), ("xg_per_shot", 65)]},
    {"key": "delantero-presionante", "label": "Delantero que presiona", "groups": ["Delanteros", "Extremos"],
     "description": "Primer defensor: presiona arriba y recupera, sin dejar de generar peligro.",
     "criteria": [("high_pressures_padj_p90", 75), ("counterpressures_p90", 70), ("pressure_regains_p90", 70),
                  ("npxg_p90", 60)]},
    {"key": "portero-libero", "label": "Portero líbero", "groups": ["Porteros"],
     "description": "Sale fuera del área y participa con el pie, sin descuidar la portería.",
     "criteria": [("gk_sweeper_p90", 75), ("pass_pct", 65), ("goals_prevented_p90", 50)]},
]


def parse_criteria(raw: list[str]) -> list[tuple[str, int]]:
    """["crosses_p90:80", ...] -> [("crosses_p90", 80), ...]. Ignora métricas desconocidas."""
    out = []
    for item in raw:
        key, _, value = item.partition(":")
        if key in METRICS and key not in {k for k, _ in out}:
            try:
                out.append((key, int(max(0, min(99, float(value or 0))))))
            except ValueError:
                continue
    return out


def search_profiles(pool: pd.DataFrame, groups: list[str], criteria: list[tuple[str, int]],
                    min_minutes: float = 0, limit: int = 50) -> dict:
    """Jugadores del `pool` (con percentiles) que cumplen todos los criterios, y los que se quedan cerca."""
    df = pool[pool["position_group"].isin(groups)] if groups else pool
    df = df[df["minutes"] >= min_minutes]
    if not criteria:
        ranked = df.sort_values("minutes", ascending=False)
        return {"total": len(df), "results": ranked.head(limit), "near": ranked.iloc[0:0], "searched": len(df)}
    cols = [f"{k}_pct" for k, _ in criteria]
    pct = df[cols].to_numpy(float)
    need = np.array([m for _, m in criteria], float)
    gap = need - pct                                 # > 0: le faltan puntos en ese criterio
    n_ok = (gap <= 0).sum(axis=1)
    df = df.assign(score=pct.mean(axis=1).round(1), n_ok=n_ok, worst_gap=gap.max(axis=1))
    full = df[df["n_ok"] == len(criteria)].sort_values(["score", "minutes"], ascending=False)
    near = df[(df["n_ok"] == len(criteria) - 1) & (df["worst_gap"] <= NEAR_GAP)]
    near = near.sort_values(["worst_gap", "score"], ascending=[True, False]).head(8) if len(criteria) > 1 else near.iloc[0:0]
    return {"total": len(full), "results": full.head(limit), "near": near, "searched": len(df)}
