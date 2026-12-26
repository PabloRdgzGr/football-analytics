"""Percentiles de cada jugador frente a los de su misma posición.

Cada grupo de posición tiene su propia plantilla de métricas (12 de campo, 8 de
portero): a un central no se le mide por sus goles ni a un delantero por sus despejes.
Las acciones defensivas (marcadas con *) están ajustadas por posesión.
"""
from __future__ import annotations

import numpy as np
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
    # acciones defensivas ajustadas por posesión (como si el rival tuviera el balón el 50 %)
    "pressures_padj_p90": ("Presiones*", False),
    "high_pressures_padj_p90": ("Presión\nalta*", False),
    "recoveries_padj_p90": ("Recup.*", False),
    "tackles_won_padj_p90": ("Entradas*", False),
    "interceptions_padj_p90": ("Intercep.*", False),
    "clearances_padj_p90": ("Despejes*", False),
    "blocks_padj_p90": ("Bloqueos*", False),
    # porteros
    "goals_prevented_p90": ("Goles\nevitados", False),
    "save_pct": ("% paradas", False),
    "saves_p90": ("Paradas", False),
    "gk_claims_p90": ("Salidas a\ncentros", False),
    "gk_sweeper_p90": ("Salidas\nde líbero", False),
    # contexto (perfil por posición)
    "goals_minus_xg_p90": ("Goles − xG", False),
    "xg_per_shot": ("xG por tiro", False),
    "sot_pct": ("% tiros a puerta", False),
    "shot_placement_p90": ("Calidad de remate", False),
    "box_receptions_p90": ("Recepciones\nen el área", False),
    "dribble_pct": ("% regates", False),
    "pass_pct_up": ("% pase bajo\npresión", False),
    "pass_pct_calm": ("% pase sin\npresión", False),
    "turnovers_own_half_p90": ("Pérdidas en\ncampo propio", True),
    "counterpressures_p90": ("Contrapresiones", False),
    "counterpress_recoveries_p90": ("Recup. tras\npérdida", False),
    "pressure_regains_p90": ("Presiones que\nrecuperan", False),
    "pressure_regain_pct": ("% presiones que\nrecuperan", False),
    "pressures_opp_half_p90": ("Presiones en\ncampo rival", False),
    "opp_half_pressure_share": ("% presión en\ncampo rival", False),
    "counterpress_share": ("% contrapresión", False),
    "ground_duel_pct": ("% duelos en\nel suelo", False),
    "errors_p90": ("Errores", True),
    "def_height": ("Altura\ndefensiva", False),
}

# Plantillas: (columna, bloque). Bloques: Ataque / Creación o Posesión / Defensa
ATTACKER = [
    ("goals_p90", "Ataque"), ("npxg_p90", "Ataque"), ("shots_p90", "Ataque"), ("box_touches_p90", "Ataque"),
    ("key_passes_p90", "Creación"), ("xa_p90", "Creación"), ("progressive_passes_p90", "Creación"),
    ("dribbles_p90", "Creación"),
    ("pressures_padj_p90", "Defensa"), ("high_pressures_padj_p90", "Defensa"), ("recoveries_padj_p90", "Defensa"),
    ("aerials_won_p90", "Defensa"),
]
MIDFIELDER = [
    ("key_passes_p90", "Ataque"), ("xa_p90", "Ataque"), ("dribbles_p90", "Ataque"),
    ("pass_pct", "Posesión"), ("progressive_passes_p90", "Posesión"), ("final_third_passes_p90", "Posesión"),
    ("progressive_carries_p90", "Posesión"), ("turnovers_p90", "Posesión"),
    ("tackles_won_padj_p90", "Defensa"), ("interceptions_padj_p90", "Defensa"), ("recoveries_padj_p90", "Defensa"),
    ("pressures_padj_p90", "Defensa"),
]
FULLBACK = [
    ("crosses_p90", "Ataque"), ("box_passes_p90", "Ataque"), ("xa_p90", "Ataque"), ("dribbles_p90", "Ataque"),
    ("pass_pct", "Posesión"), ("progressive_passes_p90", "Posesión"), ("progressive_carries_p90", "Posesión"),
    ("tackles_won_padj_p90", "Defensa"), ("interceptions_padj_p90", "Defensa"), ("pressures_padj_p90", "Defensa"),
    ("aerials_won_p90", "Defensa"), ("dribbled_past_p90", "Defensa"),
]
CENTREBACK = [
    ("pass_pct", "Posesión"), ("progressive_passes_p90", "Posesión"), ("long_passes_p90", "Posesión"),
    ("progressive_carries_p90", "Posesión"),
    ("aerials_won_p90", "Defensa"), ("aerial_pct", "Defensa"), ("tackles_won_padj_p90", "Defensa"),
    ("interceptions_padj_p90", "Defensa"), ("clearances_padj_p90", "Defensa"), ("blocks_padj_p90", "Defensa"),
    ("recoveries_padj_p90", "Defensa"), ("dribbled_past_p90", "Defensa"),
]
GOALKEEPER = [
    ("goals_prevented_p90", "Defensa"), ("save_pct", "Defensa"), ("saves_p90", "Defensa"),
    ("gk_claims_p90", "Defensa"), ("gk_sweeper_p90", "Defensa"),
    ("pass_pct", "Posesión"), ("long_passes_p90", "Posesión"), ("progressive_passes_p90", "Posesión"),
]
TEMPLATES = {
    "Delanteros": ATTACKER, "Extremos": ATTACKER, "Mediapuntas": ATTACKER,
    "Centrocampistas": MIDFIELDER, "Laterales": FULLBACK, "Centrales": CENTREBACK,
    "Porteros": GOALKEEPER,
}

# Compatibilidad: plantilla de atacante como (columna, etiqueta, bloque)
RADAR_METRICS = [(c, METRICS[c][0], g) for c, g in ATTACKER]


def template(position_group: str) -> list[tuple[str, str]]:
    return TEMPLATES.get(position_group, ATTACKER)


# Grupo de referencia: con quién se compara a cada jugador. Las 4 ligas son la misma
# temporada y se juntan (como el "Big 5" de FBref); los torneos de selecciones (Euro 2024,
# Mundial 2022 y Copa América 2024), igual.
def reference_group(competition: str) -> str:
    return "4 grandes ligas 15/16" if str(competition).endswith("15/16") else "Torneos de selecciones"


# Base de cada métrica para estimar su ruido: (numerador, denominador) en ratios.
RATIOS = {
    "pass_pct": ("passes_completed", "passes_attempted"),
    "aerial_pct": ("aerials_won", None),          # denominador = ganados + perdidos
    "save_pct": ("saves", "sot_faced"),
    "pass_pct_up": ("passes_completed_up", "passes_attempted_up"),
    "pass_pct_calm": ("passes_completed_calm", "passes_attempted_calm"),
    "pressure_regain_pct": ("pressure_regains", "pressures"),
    "ground_duel_pct": ("tackles_won", "ground_duels"),
    "sot_pct": ("np_sot", "np_shots"),
    "dribble_pct": ("dribbles", "dribbles_attempted"),
    "counterpress_share": ("counterpressures", "pressures"),
    "opp_half_pressure_share": ("pressures_opp_half", "pressures"),
}


def _noise(pool: pd.DataFrame, col: str) -> pd.Series | None:
    """Varianza del error de medida de cada jugador en `col` (misma escala que la métrica).

    Recuentos por 90: Poisson -> var = tasa * 90 / minutos. Ratios en %: binomial ->
    p(1-p)/intentos. Goles evitados: ~0,2 por tiro a puerta recibido (Bernoulli de xGOT).
    """
    mins = pool["minutes"].clip(lower=1)
    if col in RATIOS:
        num, den = RATIOS[col]
        if (den or "aerials_lost") not in pool.columns:
            return None
        n = pool["aerials_won"] + pool["aerials_lost"] if col == "aerial_pct" else pool[den]
        p = (pool[col] / 100).clip(0.02, 0.98)
        return (p * (1 - p) / n.clip(lower=1)) * 100 ** 2
    if col == "goals_prevented_p90":
        return 0.2 * pool["sot_faced"] * (90 / mins) ** 2
    if col == "shot_placement_p90" and "np_sot" in pool:      # misma idea con los tiros a puerta propios
        return 0.2 * pool["np_sot"] * (90 / mins) ** 2
    if col == "goals_minus_xg_p90" and "npxg" in pool:        # var(goles − xG) ≈ Σ xG (1 − xG) ≈ 0,9 xG
        return 0.9 * pool["npxg"] * (90 / mins) ** 2
    if col == "xg_per_shot" and "np_shots" in pool:          # varianza típica del xG de un tiro ≈ 0,012
        return 0.012 / pool["np_shots"].clip(lower=1)
    if col.endswith("_p90"):
        # tasa media del grupo (no la del jugador) para que un 0 no tenga varianza 0
        return None if col[:-4] not in pool.columns else pd.Series(90 / mins, index=pool.index)
    return None


def shrink(pool: pd.DataFrame, col: str, keys: list[str]) -> pd.Series:
    """Estimación empírica-bayesiana (normal-normal) de la métrica 'verdadera' de cada jugador.

    valor_ajustado = media + w (valor - media), con w = tau2 / (tau2 + ruido_i).
    tau2 (varianza real entre jugadores) sale del propio grupo por el método de momentos:
    varianza observada - ruido medio. Con muchos minutos/intentos w -> 1 y no cambia nada;
    con pocos, el jugador se acerca a la media y un buen partido suelto no da un percentil 99.
    """
    noise = _noise(pool, col)
    if noise is None:
        return pool[col]
    out = pool[col].astype(float).copy()
    for _, idx in pool.groupby(keys[0] if len(keys) == 1 else keys).groups.items():
        x = pool.loc[idx, col].astype(float)
        nz = noise.loc[idx]
        if col.endswith("_p90") and col not in ("goals_prevented_p90", "shot_placement_p90", "goals_minus_xg_p90"):
            nz = nz * max(x.mean(), 1e-6)          # Poisson: var = tasa * 90 / min
        mu, var = x.mean(), x.var()
        if not var > 0:                            # métrica constante en el grupo (p. ej. paradas de un central)
            continue
        tau2 = max(var - nz.mean(), 0.1 * var)     # nunca menos del 10 % de la varianza
        w = (tau2 / (tau2 + nz)).fillna(1.0)
        out.loc[idx] = mu + w * (x - mu)
    return out


def add_percentiles(df: pd.DataFrame, min_minutes: float | dict, reference: str = "group") -> pd.DataFrame:
    """Percentiles (0-99) de todas las métricas, dentro de cada grupo de referencia y posición.

    1. Solo entran jugadores con al menos `min_minutes` (número o {competición: minutos}).
    2. Cada valor se ajusta por fiabilidad (`shrink`) antes de ordenar.
    3. Percentil de Hazen: (rango - 0,5) / n, truncado. El máximo es 99 ("top 1 %"),
       nunca 100, y el mejor de un grupo pequeño no sale como perfecto.
    En las métricas donde menos es mejor (pérdidas, veces regateado) se invierte el orden.

    `reference`: "group" compara con su grupo (4 ligas juntas / torneos juntos);
    "league" solo con su propia competición.
    """
    if isinstance(min_minutes, dict):   # mínimo distinto por competición (torneos cortos)
        need = df["competition"].map(min_minutes).fillna(min_minutes.get("default", 900))
    else:
        need = min_minutes
    pool = df[df["minutes"] >= need].copy()
    if "competition" in pool.columns:
        pool["reference"] = (pool["competition"] if reference == "league"
                             else pool["competition"].map(reference_group))
        keys = ["reference", "position_group"]
    else:
        keys = ["position_group"]
    size = pool.groupby(keys)["minutes"].transform("size")
    for col, (_, lower_better) in METRICS.items():
        if col not in pool.columns:
            continue
        adj = shrink(pool, col, keys)
        rank = adj.groupby([pool[k] for k in keys]).rank(method="average", ascending=not lower_better)
        pool[f"{col}_pct"] = np.floor((rank - 0.5) / size * 100).clip(0, 99).astype(int)
    pool["pool_size"] = size
    return pool


def player_percentiles(pool: pd.DataFrame, player_id: int) -> pd.DataFrame:
    row = pool.loc[pool["player_id"] == player_id].iloc[0]
    return pd.DataFrame([
        {"metric": METRICS[col][0], "key": col, "group": group, "value": row[col],
         "percentile": row[f"{col}_pct"], "lower_is_better": METRICS[col][1]}
        for col, group in template(row["position_group"])
    ])
