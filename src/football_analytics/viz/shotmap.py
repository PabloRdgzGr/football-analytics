"""Mapa de tiros: tamaño = xG, relleno = gol."""
from __future__ import annotations

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from mplsoccer import VerticalPitch

from . import style


def draw_shot_map(ax: Axes, shots: pd.DataFrame, show_legend: bool = True) -> None:
    pitch = VerticalPitch(
        pitch_type="statsbomb", half=True, pad_bottom=-8,
        pitch_color=style.PANEL, line_color=style.GRID, linewidth=1.2, goal_type="box",
    )
    pitch.draw(ax=ax)

    size = 40 + shots["xg"] * 900          # área proporcional al xG
    misses, goals = shots[~shots["is_goal"]], shots[shots["is_goal"]]
    pitch.scatter(misses["x"], misses["y"], s=size[misses.index], ax=ax,
                  facecolor="none", edgecolor=style.MUTED, linewidth=1.4, alpha=0.85, zorder=2)
    pitch.scatter(goals["x"], goals["y"], s=size[goals.index], ax=ax,
                  facecolor=style.ACCENT, edgecolor=style.BG, linewidth=1.5, zorder=3)

    if show_legend:
        handles = [
            Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=style.ACCENT,
                   markeredgecolor=style.BG, label="Gol"),
            Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor="none",
                   markeredgecolor=style.MUTED, label="Sin gol"),
            Line2D([], [], marker="o", ls="", markersize=4, markerfacecolor="none",
                   markeredgecolor=style.MUTED, label="xG bajo"),
            Line2D([], [], marker="o", ls="", markersize=13, markerfacecolor="none",
                   markeredgecolor=style.MUTED, label="xG alto"),
        ]
        ax.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
                  labelcolor=style.MUTED, fontsize=9, bbox_to_anchor=(0.5, -0.12),
                  handletextpad=0.3, columnspacing=1.2)
