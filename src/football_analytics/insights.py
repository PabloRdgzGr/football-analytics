"""Conclusión automática en lenguaje natural a partir de los números."""
from __future__ import annotations

import pandas as pd

ATTACKING_GROUPS = {"Delanteros", "Extremos", "Mediapuntas"}


def fmt(x: float, decimals: int = 1, sign: bool = False) -> str:
    """Número con coma decimal (formato español)."""
    out = f"{x:+.{decimals}f}" if sign else f"{x:.{decimals}f}"
    return out.replace(".", ",")


# Nombres completos para usar dentro de una frase (en el radar van abreviados)
PROSE = {
    "Toques área": "toques en el área", "Centros completados": "centros completados", "Pases clave": "pases clave", "Pases prog.": "pases progresivos",
    "Pases al últ. tercio": "pases al último tercio", "Pases al área": "pases al área",
    "Pases largos": "pases largos", "Conducc. prog.": "conducciones progresivas", "% pase": "% de pase",
    "Pérdidas": "conservar el balón", "Presión alta": "presión alta", "Recup.": "recuperaciones",
    "Intercep.": "intercepciones", "Aéreos": "duelos aéreos", "% aéreos": "% de duelos aéreos ganados",
    "Regateado": "que no le regateen", "Goles evitados": "goles evitados", "% paradas": "% de paradas",
    "Salidas a centros": "salidas a centros", "Salidas de líbero": "salidas de líbero",
    "Entradas": "entradas ganadas", "Errores": "errores que acaban en tiro rival",
    "Pérdidas en campo propio": "no perder balones en campo propio", "Recup. tras pérdida": "recuperaciones tras pérdida",
    "Toques área": "toques en el área", "% presión en campo rival": "% de presión en campo rival",
}


def _label(metric: str) -> str:
    label = metric.replace("\n", " ").rstrip("*")
    if label in PROSE:
        return PROSE[label]
    return label if label.startswith(("x", "%")) else label.lower()


def _strength(row: pd.Series) -> str:
    p, label = int(row["percentile"]), _label(row["metric"])
    if p >= 90:
        return f"es élite en {label} (percentil {p})"
    if p >= 75:
        return f"destaca en {label} (percentil {p})"
    return f"su mejor registro es {label} (percentil {p})"


def _finishing(player_shots: pd.DataFrame) -> str:
    np_shots = player_shots[player_shots["shot_type"] != "Penalty"]
    if len(np_shots) < 5:
        return f"Apenas remata ({len(np_shots)} tiros)"
    diff = int(np_shots["is_goal"].sum()) - np_shots["xg"].sum()
    if diff >= 0.75:
        return f"Marca por encima de su xG ({fmt(diff, 1, sign=True)})"
    if diff <= -0.75:
        return f"Marca por debajo de su xG ({fmt(diff, 1, sign=True)})"
    return f"Marca en línea con su xG ({fmt(diff, 1, sign=True)})"


def conclusion(player_shots: pd.DataFrame, pct: pd.DataFrame, position_group: str = "Delanteros") -> str:
    ranked = pct.sort_values("percentile", ascending=False)
    if position_group in ATTACKING_GROUPS:
        return f"{_finishing(player_shots)} y {_strength(ranked.iloc[0])}."

    # defensas y centrocampistas: dos fortalezas y el punto débil
    best, second, worst = ranked.iloc[0], ranked.iloc[1], ranked.iloc[-1]
    text = f"{_strength(best).capitalize()}"
    if second["percentile"] >= 75:
        text += f" y en {_label(second['metric'])} ({int(second['percentile'])})"
    if worst["percentile"] <= 30:
        text += f". Margen de mejora: {_label(worst['metric'])} (percentil {int(worst['percentile'])})"
    return text + "."
