"""Radar de percentiles (pizza chart) agrupado por Ataque / Creación / Defensa."""
from __future__ import annotations

import pandas as pd
from matplotlib.axes import Axes
from mplsoccer import PyPizza

from . import style


def draw_percentile_radar(ax: Axes, pct: pd.DataFrame, param_size: float = 10.5, value_size: float = 10) -> None:
    """Dibuja el radar en un eje polar. `pct` sale de percentiles.player_percentiles."""
    colors = [style.GROUP_COLORS[g] for g in pct["group"]]
    baker = PyPizza(
        params=pct["metric"].tolist(),
        background_color=style.BG,
        straight_line_color=style.BG,
        straight_line_lw=2,            # hueco de 2 px entre porciones
        last_circle_color=style.GRID,
        last_circle_lw=1,
        other_circle_color=style.GRID,
        other_circle_lw=0.6,
        other_circle_ls="--",
        inner_circle_size=14,
    )
    baker.make_pizza(
        pct["percentile"].astype(int).tolist(),
        ax=ax,
        color_blank_space="same",
        blank_alpha=0.10,
        slice_colors=colors,
        value_colors=[style.BG] * len(pct),
        value_bck_colors=[style.TEXT] * len(pct),
        param_location=116,
        kwargs_slices=dict(edgecolor=style.BG, zorder=2, linewidth=2),
        kwargs_params=dict(color=style.MUTED, fontsize=param_size, va="center"),
        kwargs_values=dict(
            color=style.BG, fontsize=value_size, fontweight="bold", zorder=3,
            bbox=dict(edgecolor="none", boxstyle="round,pad=0.25", lw=0),
        ),
    )
