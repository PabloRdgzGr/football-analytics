"""Informe de jugador en una sola imagen: radar + mapa de tiros + KPIs + conclusión."""
from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from ..insights import conclusion, fmt
from ..metrics import position_es
from . import style
from .radar import draw_percentile_radar
from .shotmap import draw_shot_map

POSITION_ES = {
    "Delanteros": "delanteros", "Extremos": "extremos", "Mediapuntas": "mediapuntas",
    "Centrocampistas": "centrocampistas", "Laterales": "laterales",
    "Centrales": "centrales", "Porteros": "porteros",
}


def _panel(fig, rect):
    fig.add_artist(FancyBboxPatch(
        (rect[0], rect[1]), rect[2], rect[3], transform=fig.transFigure,
        boxstyle="round,pad=0,rounding_size=0.012", facecolor=style.PANEL,
        edgecolor=style.GRID, linewidth=1, zorder=0))


def player_report(player: pd.Series, pct: pd.DataFrame, shots: pd.DataFrame,
                  min_minutes: int, out_path: str) -> str:
    style.apply()
    fig = plt.figure(figsize=(16, 9), dpi=150)

    # Cabecera
    fig.text(0.04, 0.935, player["player"], fontsize=30, fontweight="bold", color=style.TEXT)
    fig.text(0.04, 0.895,
             f"{player['team']}  ·  {player['competition']}  ·  {position_es(player['position'])}  ·  "
             f"{int(player['minutes'])} min en {int(player['matches'])} partidos",
             fontsize=13, color=style.MUTED)

    # Panel izquierdo: radar
    _panel(fig, (0.03, 0.08, 0.50, 0.78))
    group = POSITION_ES.get(player["position_group"], player["position_group"].lower())
    fig.text(0.05, 0.82, f"Percentiles vs. {group}", fontsize=15, fontweight="bold")
    fig.text(0.05, 0.79, f"De {player.get('reference', 'la misma competición')} · mínimo {min_minutes} min · valores por 90 · percentil ajustado por fiabilidad",
             fontsize=10.5, color=style.MUTED)
    ax_radar = fig.add_axes((0.105, 0.17, 0.35, 0.56), projection="polar")
    draw_percentile_radar(ax_radar, pct)
    # leyenda de grupos (texto en tinta neutra, el marcador lleva el color)
    handles = [Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=c,
                      markeredgecolor=c, label=g) for g, c in style.GROUP_COLORS.items()
               if g in set(pct["group"])]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.04, 0.09), ncol=3,
               frameon=False, labelcolor=style.TEXT, fontsize=10.5, handletextpad=0.3)

    # Panel derecho: mapa de tiros + KPIs + conclusión
    _panel(fig, (0.55, 0.08, 0.42, 0.78))
    fig.text(0.57, 0.82, "Mapa de tiros", fontsize=15, fontweight="bold")
    fig.text(0.57, 0.79, "Tamaño = xG · relleno = gol · sin penaltis",
             fontsize=10.5, color=style.MUTED)
    np_shots = shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)
    ax_shots = fig.add_axes((0.585, 0.37, 0.35, 0.41))
    draw_shot_map(ax_shots, np_shots)

    kpis = [
        (f"{len(np_shots)}", "Tiros"),
        (f"{int(np_shots['is_goal'].sum())}", "Goles"),
        (fmt(np_shots["xg"].sum(), 1), "xG"),
        (fmt(np_shots["xg"].mean(), 2) if len(np_shots) else "-", "xG / tiro"),
    ]
    for i, (val, lab) in enumerate(kpis):
        x = 0.575 + i * 0.095
        fig.text(x, 0.27, val, fontsize=26, fontweight="bold", color=style.TEXT)
        fig.text(x, 0.245, lab, fontsize=10.5, color=style.MUTED)

    fig.text(0.575, 0.19, "CONCLUSIÓN", fontsize=10, fontweight="bold", color=style.ACCENT)
    text = textwrap.fill(conclusion(shots, pct, player["position_group"]), width=62)
    fig.text(0.575, 0.175, text, fontsize=12.5, color=style.TEXT, va="top", linespacing=1.4)

    fig.text(0.97, 0.035, "Datos: StatsBomb Open Data", fontsize=9.5,
             color=style.MUTED, ha="right")
    fig.text(0.03, 0.035, "football-analytics", fontsize=9.5, color=style.MUTED)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
