"""Conclusión automática en lenguaje natural a partir de los números."""
from __future__ import annotations

import pandas as pd


def fmt(x: float, decimals: int = 1, sign: bool = False) -> str:
    """Número con coma decimal (formato español)."""
    out = f"{x:+.{decimals}f}" if sign else f"{x:.{decimals}f}"
    return out.replace(".", ",")


def conclusion(player_shots: pd.DataFrame, pct: pd.DataFrame) -> str:
    np_shots = player_shots[player_shots["shot_type"] != "Penalty"]
    goals, xg = int(np_shots["is_goal"].sum()), np_shots["xg"].sum()
    diff = goals - xg

    if len(np_shots) < 5:
        finishing = f"Apenas remata ({len(np_shots)} tiros)"
    elif diff >= 0.75:
        finishing = f"Marca por encima de su xG ({fmt(diff, 1, sign=True)})"
    elif diff <= -0.75:
        finishing = f"Marca por debajo de su xG ({fmt(diff, 1, sign=True)})"
    else:
        finishing = f"Marca en línea con su xG ({fmt(diff, 1, sign=True)})"

    top = pct.sort_values("percentile", ascending=False).iloc[0]
    label = top["metric"].replace("\n", " ")
    label = label if label.startswith("x") else label.lower()
    if top["percentile"] >= 90:
        strength = f"es élite en {label} (percentil {top['percentile']})"
    elif top["percentile"] >= 75:
        strength = f"destaca en {label} (percentil {top['percentile']})"
    else:
        strength = f"su mejor registro es {label} (percentil {top['percentile']})"
    return f"{finishing} y {strength}."
