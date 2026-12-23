"""Gráficos del modelo de xG (tema oscuro, mismos colores que los informes)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from mplsoccer import VerticalPitch

from ..viz import style
from .features import distance, goal_angle
from .model import CATEGORICAL, FEATURE_LABELS_ES, design_matrix

SERIES = ["#86AE27", "#9C78F5", "#1F8CC9"]  # paleta validada para fondo oscuro


def _axes_style(ax, title: str, subtitle: str) -> None:
    ax.set_facecolor(style.BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(style.GRID)
    ax.tick_params(colors=style.MUTED, labelsize=10)
    ax.grid(color=style.GRID, linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=16, fontweight="bold", color=style.TEXT, pad=30)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=10.5, color=style.MUTED)


def _footer(fig) -> None:
    fig.text(0.99, 0.015, "Datos: StatsBomb Open Data · 4 ligas 15/16", ha="right",
             fontsize=9, color=style.MUTED)


def plot_calibration(test: pd.DataFrame, models: list[str], out: Path, bins: int = 10) -> None:
    """Curva de calibración: xG medio predicho frente a % real de goles, por deciles."""
    style.apply()
    fig, ax = plt.subplots(figsize=(8, 7), dpi=150)
    ax.plot([0, 0.6], [0, 0.6], ls="--", lw=1.2, color=style.MUTED, label="Calibración perfecta")
    series = [*models, "StatsBomb"]
    preds = {**{m: test[m] for m in models}, "StatsBomb": test["xg"]}
    for name, color in zip(series, SERIES):
        df = pd.DataFrame({"p": preds[name], "y": test["is_goal"].astype(int)})
        df["bin"] = pd.qcut(df["p"], bins, duplicates="drop")
        g = df.groupby("bin", observed=True).agg(p=("p", "mean"), y=("y", "mean"))
        ax.plot(g["p"], g["y"], marker="o", ms=8, lw=2, color=color, label=name,
                markeredgecolor=style.BG, markeredgewidth=2)
    ax.set_xlim(0, 0.6)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("xG medio predicho", color=style.MUTED, fontsize=11)
    ax.set_ylabel("% de goles real", color=style.MUTED, fontsize=11)
    _axes_style(ax, "¿Se cumple lo que predice el modelo?",
                "Tiros de test agrupados en deciles de xG · cuanto más cerca de la diagonal, mejor")
    ax.legend(frameon=False, labelcolor=style.TEXT, fontsize=10.5, loc="upper left")
    _footer(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def plot_feature_importance(model, columns: list[str], out: Path, top: int = 12) -> None:
    """Importancia (ganancia media) de cada variable, sumando las columnas one-hot."""
    style.apply()
    gain = model.get_booster().get_score(importance_type="total_gain")
    imp = pd.Series({c: gain.get(c, 0.0) for c in columns})
    def base(c: str) -> str:
        for cat in CATEGORICAL:
            if c.startswith(cat + "_"):
                return cat
        return c
    imp = imp.groupby(imp.index.map(base)).sum()
    imp = (imp / imp.sum() * 100).sort_values().tail(top)

    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)
    labels = [FEATURE_LABELS_ES.get(c, c) for c in imp.index]
    ax.barh(labels, imp.values, color=SERIES[0], height=0.6)
    for i, v in enumerate(imp.values):
        ax.text(v + 0.4, i, f"{v:.1f} %".replace(".", ","), va="center", fontsize=10, color=style.TEXT)
    ax.set_xlabel("% de la ganancia total del modelo", color=style.MUTED, fontsize=11)
    _axes_style(ax, "¿Qué decide si un tiro acaba en gol?",
                "Importancia de cada variable en el modelo XGBoost")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", colors=style.TEXT, labelsize=10.5)
    _footer(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def synthetic_shots(xs, ys, shots: pd.DataFrame, defenders_in_cone: int = 1) -> pd.DataFrame:
    """Tiros ficticios en posiciones dadas, con un contexto 'típico' de jugada abierta."""
    df = pd.DataFrame({"x": xs, "y": ys})
    df["distance"] = [distance(x, y) for x, y in zip(xs, ys)]
    df["angle"] = [goal_angle(x, y) for x, y in zip(xs, ys)]
    df["defenders_in_cone"] = defenders_in_cone
    df["defenders_within_3y"] = 0
    df["nearest_defender_dist"] = float(shots["nearest_defender_dist"].median())
    df["gk_dist_to_goal"] = float(shots.loc[shots["gk_dist_to_goal"] > 0, "gk_dist_to_goal"].median())
    # portero en su sitio (no ha salido a achicar): nunca "encima" del tirador
    df["gk_dist_to_shot"] = (df["distance"] - df["gk_dist_to_goal"]).clip(lower=3.5)
    df["teammates_in_cone"] = 0
    for b in ["is_header", "first_time", "one_on_one", "open_goal", "follows_dribble",
              "aerial_won", "under_pressure"]:
        df[b] = False
    df["gk_in_cone"] = True
    df["has_freeze_frame"] = True
    df["assist_type"] = "pass"
    df["play_pattern"] = "Regular Play"
    df["shot_type"] = "Open Play"
    df["technique"] = "Normal"
    return df


def plot_xg_map(model, columns: list[str], shots: pd.DataFrame, out: Path) -> None:
    """Probabilidad de gol según la posición (tiro con el pie, jugada abierta, 1 defensor tapando)."""
    style.apply()
    gx, gy = np.meshgrid(np.arange(80.5, 120, 1.0), np.arange(0.5, 80, 1.0))
    syn = synthetic_shots(gx.ravel(), gy.ravel(), shots)
    p = model.predict_proba(design_matrix(syn, columns))[:, 1]

    pitch = VerticalPitch(pitch_type="statsbomb", half=True, pitch_color=style.BG,
                          line_color=style.GRID, linewidth=1.2, line_zorder=3, pad_bottom=-20)
    fig, ax = pitch.draw(figsize=(10, 6.8))
    fig.subplots_adjust(top=0.86, bottom=0.04, left=0.03, right=0.97)
    fig.set_dpi(150)
    stats = pitch.bin_statistic(syn["x"], syn["y"], values=p, statistic="mean", bins=(120, 80))
    cmap = LinearSegmentedColormap.from_list("xg", [style.BG, "#3B4A1C", "#86AE27", style.ACCENT])
    mesh = pitch.heatmap(stats, ax=ax, cmap=cmap, vmin=0, vmax=0.5, zorder=1)
    cbar = fig.colorbar(mesh, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02, aspect=40)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=style.MUTED, labelsize=9)
    cbar.set_label("Probabilidad de gol (xG)", color=style.MUTED, fontsize=10)

    for x, y in [(108, 40), (102, 40), (96, 40), (114, 40), (106, 22)]:
        val = model.predict_proba(design_matrix(synthetic_shots([x], [y], shots), columns))[:, 1][0]
        pitch.annotate(f"{val:.2f}".replace(".", ","), (x, y), ax=ax, ha="center", va="center",
                       fontsize=10, fontweight="bold", color=style.BG, zorder=4,
                       bbox=dict(boxstyle="round,pad=0.25", fc=style.TEXT, ec="none"))
    fig.text(0.04, 0.94, "Mapa de probabilidad de gol", fontsize=16, fontweight="bold", color=style.TEXT)
    fig.text(0.04, 0.9, "Modelo propio · tiro con el pie en jugada abierta, portero en su sitio y un defensor tapando",
             fontsize=10, color=style.MUTED)
    _footer(fig)
    fig.savefig(out)
    plt.close(fig)


def plot_defence_effect(model, columns: list[str], shots: pd.DataFrame, out: Path) -> None:
    """Cómo cae el xG al haber más defensores en el cono de tiro, a distintas distancias."""
    style.apply()
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    n_def = np.arange(0, 5)
    for (dist, color) in zip([8, 12, 18], SERIES):
        vals = [model.predict_proba(design_matrix(
            synthetic_shots([120 - dist], [40], shots, defenders_in_cone=int(n)), columns))[:, 1][0]
            for n in n_def]
        ax.plot(n_def, vals, marker="o", ms=8, lw=2, color=color,
                markeredgecolor=style.BG, markeredgewidth=2)
        ax.text(n_def[-1] + 0.12, vals[-1], f"a {dist} yardas", va="center", fontsize=10.5, color=style.TEXT)
    ax.set_xticks(n_def)
    ax.set_xlim(-0.2, 4.9)
    ax.set_ylim(0, None)
    ax.set_xlabel("Defensores entre el balón y la portería", color=style.MUTED, fontsize=11)
    ax.set_ylabel("xG", color=style.MUTED, fontsize=11)
    _axes_style(ax, "El mismo tiro vale menos con la defensa delante",
                "Tiro centrado, con el pie y en jugada abierta · predicción del modelo propio")
    _footer(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)
