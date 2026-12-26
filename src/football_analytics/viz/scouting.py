"""Informe de scouting: PDF de 2 páginas (A4 horizontal) e imagen resumen (PNG).

Página 1 · Resumen: cabecera, números clave, radar, puntos fuertes y débiles,
conclusión y jugadores similares.
Página 2 · Detalle según su posición: las tarjetas de métricas en contexto, dos
gráficos propios de su rol y una nota de metodología.

Todo se dibuja a partir del `bundle` de DataService.report_bundle, el mismo que
alimenta la web, así que el informe y la web siempre cuentan lo mismo.
"""
from __future__ import annotations

import math
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from mplsoccer import Pitch, VerticalPitch  # noqa: E402

from ..insights import PROSE, _finishing, fmt  # noqa: E402
from . import style  # noqa: E402
from .radar import draw_percentile_radar  # noqa: E402
from .shotmap import draw_shot_map  # noqa: E402

A4 = (11.69, 8.27)
ELITE, ABOVE, AVERAGE, BELOW, STYLE_GREY = style.PCT_ELITE, style.PCT_ABOVE, style.PCT_AVG, style.PCT_BELOW, style.PCT_STYLE
HEAT = style.HEAT
CONCEDED = style.BAD
DISPLAY = style.DISPLAY
SIGNED = {"goals_minus_xg_p90", "shot_placement_p90", "goals_prevented_p90"}
PLURAL = {"Delanteros": "delanteros", "Extremos": "extremos", "Mediapuntas": "mediapuntas",
          "Centrocampistas": "centrocampistas", "Laterales": "laterales", "Centrales": "centrales",
          "Porteros": "porteros"}


# ---------------------------------------------------------------- utilidades
def pct_color(p: float, is_style: bool = False) -> str:
    if is_style:
        return STYLE_GREY
    return ELITE if p >= 90 else ABOVE if p >= 65 else AVERAGE if p >= 35 else BELOW


def metric_value(m: dict, v: float | None = None) -> str:
    v = m["value"] if v is None else v
    if v is None:
        return "–"
    if m["unit"] == "%":
        return f"{fmt(v, 1)} %"
    if m["unit"] == "yardas":
        return f"{fmt(v, 1)} yd"
    txt = fmt(v, 2)
    return f"+{txt}" if m["key"] in SIGNED and v > 0 else txt


def _lower(label: str) -> str:
    """'Pases clave' -> 'pases clave', pero 'xG por tiro' o 'PPDA' se quedan igual."""
    label = label.replace("*", "").strip()
    if label in PROSE:
        return PROSE[label]
    return label if len(label) > 1 and (label[1].isupper() or label[0] == "x") else label[:1].lower() + label[1:]


def _cut(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def strengths_weaknesses(profile: dict, n: int = 3) -> tuple[list[dict], list[dict]]:
    """Sus `n` mejores y peores métricas en contexto (sin las de estilo, sin repetir)."""
    seen, items = set(), []
    for card in profile["cards"]:
        for m in card["metrics"]:
            if not m["style"] and m["key"] not in seen:
                seen.add(m["key"])
                items.append(m)
    ranked = sorted(items, key=lambda m: m["percentile"], reverse=True)
    best = ranked[:n]
    worst = [m for m in sorted(items, key=lambda m: m["percentile"]) if m not in best][:n]
    return best, worst


def summary_text(bundle: dict) -> str:
    """Conclusión de 2-3 frases: definición (atacantes), puntos fuertes, punto débil y estilo."""
    p, pr = bundle["player"], bundle["profile"]
    best, worst = strengths_weaknesses(pr)
    group = PLURAL.get(pr["position_group"], pr["position_group"].lower())
    parts = []
    if pr["role"] == "delantero":
        parts.append(_finishing(bundle["shots"]) + ".")       # con el xG propio, como los números clave
    top = [m for m in best if m["percentile"] >= 65]
    if top:
        names = [f"{_lower(m['label'])} ({m['percentile']})" for m in top]
        joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " y " + names[-1]
        parts.append(f"Frente a otros {group}, destaca en {joined}.")
    low = worst[0] if worst else None
    if low is not None and low["percentile"] < 35:
        parts.append(f"Su punto más flojo: {_lower(low['label'])} (percentil {low['percentile']}).")
    elif low is not None:
        parts.append(f"No tiene ninguna métrica claramente por debajo de su posición; la más baja es "
                     f"{_lower(low['label'])} (percentil {low['percentile']}).")
    if pr["role"] in ("defensa", "medio") and pr.get("def_height"):
        diff = pr["def_height"] - pr["def_height_avg"]
        where = ("más adelantado que" if diff > 2 else "más atrasado que" if diff < -2
                 else "a una altura parecida a")
        parts.append(f"Defiende {where} la media de su posición "
                     f"({fmt(pr['def_height'], 1)} yd frente a {fmt(pr['def_height_avg'], 1)}).")
    return " ".join(parts)


def context_note(bundle: dict) -> str:
    """Línea del informe que dice si está filtrado (p. ej. "Solo partidos de visitante · 1630 min")."""
    c = bundle["player"].get("context") or {}
    skipped = bundle.get("context_skipped")
    if skipped:
        return f"Filtro «{skipped['label']}» sin muestra suficiente: informe de temporada"
    if c.get("active"):
        return f"Solo partidos {c['label']} · {int(c['minutes'])} min en {c['matches']} partidos"
    if c.get("reference_mode") == "league":
        return "Percentiles solo frente a su competición"
    return ""


def _panel(fig, rect, title: str | None = None, subtitle: str | None = None, size: float = 11.5):
    x, y, w, h = rect
    fig.add_artist(FancyBboxPatch((x, y), w, h, transform=fig.transFigure,
                                  boxstyle="round,pad=0,rounding_size=0.008",
                                  facecolor=style.PANEL, edgecolor=style.GRID, linewidth=0.8, zorder=0))
    if title:
        fig.text(x + 0.012, y + h - 0.03, title, fontsize=size + 1.5, fontweight="semibold", color=style.TEXT, fontfamily=DISPLAY)
    if subtitle:
        fig.text(x + 0.012, y + h - 0.052, subtitle, fontsize=7.6, color=style.MUTED)


def _bar(fig, x, y, w, pct, color, h=0.0055):
    fig.add_artist(Rectangle((x, y), w, h, transform=fig.transFigure, facecolor=style.GRID,
                             edgecolor="none", zorder=1))
    fig.add_artist(Rectangle((x, y), w * max(pct, 2) / 100, h, transform=fig.transFigure,
                             facecolor=color, edgecolor="none", zorder=2))


def _header(fig, bundle: dict, page: int, subtitle: str, big: bool = True):
    p, pr = bundle["player"], bundle["profile"]
    fig.text(0.03, 0.93, p["player"], fontsize=26 if big else 19, fontweight="semibold", color=style.TEXT, fontfamily=DISPLAY)
    fig.text(0.03, 0.895 if big else 0.902, subtitle, fontsize=10 if big else 9, color=style.MUTED)
    fig.text(0.97, 0.938, "Informe de scouting", fontsize=10, fontweight="semibold", fontfamily=DISPLAY,
             color=style.ACCENT, ha="right")
    fig.text(0.97, 0.912, f"{pr['role_label']} · {p['competition']}", fontsize=8.5, color=style.MUTED, ha="right")
    note = context_note(bundle)
    if note:
        fig.text(0.97, 0.888, note, fontsize=8.5, color=style.VIZ, ha="right")
    fig.text(0.03, 0.025, "football-analytics · Datos: StatsBomb Open Data", fontsize=7.5, color=style.MUTED)
    fig.text(0.97, 0.025, f"Página {page} de 2", fontsize=7.5, color=style.MUTED, ha="right")


# ---------------------------------------------------------------- gráficos por rol
def _heatmap(ax, heat: dict, title_line: float | None = None, avg_line: float | None = None):
    pitch = Pitch(pitch_type="statsbomb", pitch_color=style.PANEL, line_color=style.GRID, linewidth=0.9,
                  line_zorder=3)
    pitch.draw(ax=ax)
    dens = np.array(heat["density"], dtype=float)
    if heat["total"] > 0:
        cell = heat["cell"]
        xs = (np.arange(dens.shape[1]) + 0.5) * cell
        ys = (np.arange(dens.shape[0]) + 0.5) * cell
        levels = np.linspace(0.12, 1.0, 9)
        ax.contourf(xs, ys, dens, levels=levels, cmap=HEAT, alpha=0.9, zorder=2)
    if avg_line is not None:
        ax.axvline(avg_line, color=style.MUTED, ls=(0, (4, 3)), lw=1.4, zorder=4)
    if title_line is not None:
        ax.axvline(title_line, color=style.TEXT, lw=2.2, zorder=4)
    ax.annotate("", xy=(70, 84), xytext=(50, 84), annotation_clip=False,
                arrowprops=dict(arrowstyle="->", color=style.MUTED, lw=0.9))
    ax.text(60, 88.5, "ataque", color=style.MUTED, fontsize=6.5, ha="center", va="center")


def _progressive(ax, passes: pd.DataFrame, carries: pd.DataFrame):
    pitch = Pitch(pitch_type="statsbomb", pitch_color=style.PANEL, line_color=style.GRID, linewidth=0.9)
    pitch.draw(ax=ax)
    if len(carries):
        pitch.lines(carries["x"], carries["y"], carries["end_x"], carries["end_y"], ax=ax,
                    color=style.VIZ_2, lw=1.1, alpha=0.75, comet=True, zorder=2)
    if len(passes):
        pitch.arrows(passes["x"], passes["y"], passes["end_x"], passes["end_y"], ax=ax,
                     color=style.VIZ, width=1.1, headwidth=4, headlength=4, alpha=0.7, zorder=3)
    handles = [Line2D([], [], color=style.VIZ, lw=2, label=f"Pases ({len(passes)})"),
               Line2D([], [], color=style.VIZ_2, lw=2, label=f"Conducciones ({len(carries)})")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
              labelcolor=style.MUTED, fontsize=7, handlelength=1.5)


def _cumulative(ax, shots: pd.DataFrame):
    ax.set_facecolor(style.PANEL)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(style.GRID)
    ax.tick_params(colors=style.MUTED, labelsize=7)
    if not len(shots):
        ax.text(0.5, 0.5, "Sin tiros", color=style.MUTED, ha="center", transform=ax.transAxes)
        return
    per = shots.groupby("date").agg(g=("is_goal", "sum"), xg=("xg", "sum")).reset_index()
    x = np.arange(1, len(per) + 1)
    ax.step(x, per["g"].cumsum(), where="post", color=style.VIZ, lw=2, label="Goles")
    ax.plot(x, per["xg"].cumsum(), color=style.MUTED, lw=1.6, ls=(0, (4, 2)), label="xG")
    ax.set_xlabel("partidos con algún tiro", color=style.MUTED, fontsize=7)
    ax.grid(axis="y", color=style.GRID, lw=0.5)
    g, xg = per["g"].sum(), per["xg"].sum()
    ax.text(x[-1], per["g"].sum(), f" {int(g)}", color=style.VIZ, fontsize=8, va="center", fontweight="bold")
    ax.text(x[-1], xg, f" {fmt(xg, 1)}", color=style.MUTED, fontsize=8, va="center")
    ax.legend(loc="upper left", frameon=False, labelcolor=style.MUTED, fontsize=7)
    ax.set_xlim(0.5, x[-1] * 1.08 + 1)


def _goal_face(ax, faced: pd.DataFrame):
    """Portería vista de frente: dónde iban los tiros a puerta que recibió (paradas vs. goles)."""
    ax.set_facecolor(style.PANEL)
    ax.set_xlim(35, 45)
    ax.set_ylim(-0.4, 3.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([36, 36, 44, 44], [0, 2.67, 2.67, 0], color=style.TEXT, lw=2.2, solid_capstyle="round")
    ax.plot([35, 45], [0, 0], color=style.GRID, lw=1)
    d = faced.dropna(subset=["end_y", "end_z"])
    d = d[(d["end_y"].between(35.5, 44.5)) & (d["end_z"] <= 3)]
    size = 15 + d["xgot"] * 140
    saved, goals = d[~d["is_goal"]], d[d["is_goal"]]
    # el portero mira al campo: se dibuja desde detrás del tirador (y crece de izquierda a derecha)
    ax.scatter(saved["end_y"], saved["end_z"], s=size[saved.index], facecolor="none",
               edgecolor=style.MUTED, lw=0.9, alpha=0.85, zorder=2)
    ax.scatter(goals["end_y"], goals["end_z"], s=size[goals.index], facecolor=CONCEDED,
               edgecolor=style.BG, lw=0.8, zorder=3)
    handles = [Line2D([], [], marker="o", ls="", ms=6, markerfacecolor="none", markeredgecolor=style.MUTED,
                      label=f"Paradas ({len(saved)})"),
               Line2D([], [], marker="o", ls="", ms=6, markerfacecolor=CONCEDED, markeredgecolor=style.BG,
                      label=f"Goles ({len(goals)})")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.06), ncol=2, frameon=False,
              labelcolor=style.MUTED, fontsize=7)


def _faced_map(ax, faced: pd.DataFrame):
    pitch = VerticalPitch(pitch_type="statsbomb", half=True, pad_bottom=-8, pitch_color=style.PANEL,
                          line_color=style.GRID, linewidth=0.9, goal_type="box")
    pitch.draw(ax=ax)
    size = 20 + faced["xgot"] * 260
    saved, goals = faced[~faced["is_goal"]], faced[faced["is_goal"]]
    pitch.scatter(saved["x"], saved["y"], s=size[saved.index], ax=ax, facecolor="none",
                  edgecolor=style.MUTED, lw=0.9, alpha=0.85, zorder=2)
    pitch.scatter(goals["x"], goals["y"], s=size[goals.index], ax=ax, facecolor=CONCEDED,
                  edgecolor=style.BG, lw=0.8, zorder=3)


def _role_graphics(bundle: dict) -> list[tuple[str, str, callable]]:
    """Los dos gráficos de su rol: (título, subtítulo, función que dibuja en un eje)."""
    role, pr = bundle["profile"]["role"], bundle["profile"]
    if role == "delantero":
        return [
            ("Mapa de tiros", "Sin penaltis · tamaño = xG propio · relleno = gol",
             lambda ax: draw_shot_map(ax, bundle["shots"], show_legend=False)),
            ("Goles vs. xG acumulados", "Por encima de la línea discontinua: marca más de lo esperado",
             lambda ax: _cumulative(ax, bundle["shots"])),
        ]
    if role == "medio":
        return [
            ("Mapa de calor: toques", f"{bundle['touches']['total']} acciones con balón · densidad suavizada",
             lambda ax: _heatmap(ax, bundle["touches"])),
            ("Pases y conducciones progresivas", "Acercan el balón al menos un 25 % a la portería rival",
             lambda ax: _progressive(ax, bundle["prog_passes"], bundle["prog_carries"])),
        ]
    if role == "defensa":
        return [
            ("Mapa de calor: acciones defensivas",
             "Línea continua: su altura media · discontinua: media de su posición",
             lambda ax: _heatmap(ax, bundle["defensive"], pr["def_height"], pr["def_height_avg"])),
            ("Pases y conducciones progresivas", "Lo que aporta con balón",
             lambda ax: _progressive(ax, bundle["prog_passes"], bundle["prog_carries"])),
        ]
    faced = bundle.get("faced", pd.DataFrame(columns=["x", "y", "xgot", "is_goal", "end_y", "end_z"]))
    return [
        ("Dónde iban los tiros que recibió", "Portería vista desde el tirador · tamaño = xGOT",
         lambda ax: _goal_face(ax, faced)),
        ("Desde dónde le tiraron", "Tiros a puerta sin penaltis · relleno = gol encajado",
         lambda ax: _faced_map(ax, faced)),
    ]


# ---------------------------------------------------------------- página 1
def _kpi_row(fig, kpis: list[dict], y: float, x0: float = 0.03, x1: float = 0.97, size: float = 18,
             label_size: float = 7.8, wrap: int = 40):
    step = (x1 - x0) / len(kpis)
    for i, k in enumerate(kpis):
        v = k["value"]
        txt = fmt(v, 1) if isinstance(v, float) else str(v)
        fig.text(x0 + i * step, y, txt, fontsize=size + 3, fontweight="semibold", color=style.TEXT, fontfamily=DISPLAY)
        fig.text(x0 + i * step, y - 0.022, textwrap.fill(k["label"], wrap), fontsize=label_size,
                 color=style.MUTED, va="top", linespacing=1.25)


def _page_summary(bundle: dict):
    p, pr = bundle["player"], bundle["profile"]
    fig = plt.figure(figsize=A4)
    _header(fig, bundle, 1, f"{p['team']}  ·  {p['competition']}  ·  {p['position']}  ·  "
                            f"{p['minutes']:,} min en {p['matches']} partidos".replace(",", "."))
    _kpi_row(fig, p["kpis"], 0.815)
    fig.add_artist(Line2D([0.03, 0.97], [0.765, 0.765], transform=fig.transFigure, color=style.GRID, lw=0.8))

    group = PLURAL.get(pr["position_group"], pr["position_group"].lower())
    # radar
    _panel(fig, (0.03, 0.07, 0.45, 0.67), f"Percentiles vs. {group}",
           f"{pr['pool_size']} {group} · {pr['reference']} · mín. {p['min_minutes']} min · por 90 · máx. 99")
    ax = fig.add_axes((0.095, 0.165, 0.32, 0.45), projection="polar")
    draw_percentile_radar(ax, bundle["percentiles"], param_size=7.6, value_size=7.2)
    handles = [Line2D([], [], marker="o", ls="", ms=6, markerfacecolor=c, markeredgecolor=c, label=g)
               for g, c in style.GROUP_COLORS.items() if g in set(bundle["percentiles"]["group"])]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.04, 0.075), ncol=3, frameon=False,
               labelcolor=style.TEXT, fontsize=7.5, handletextpad=0.3)

    # puntos fuertes y débiles
    best, worst = strengths_weaknesses(pr)
    _panel(fig, (0.50, 0.475, 0.47, 0.265), "Puntos fuertes y margen de mejora",
           "Sus métricas en contexto con el percentil más alto y más bajo frente a su posición")
    for col, (title, items, color) in enumerate([("Puntos fuertes", best, ELITE),
                                                  ("Margen de mejora", worst, BELOW)]):
        x = 0.515 + col * 0.23
        fig.text(x, 0.655, title, fontsize=9, fontweight="semibold", color=color)
        for i, m in enumerate(items):
            y = 0.618 - i * 0.05
            fig.text(x, y, m["label"] + (" ↓" if m["lower_is_better"] else ""), fontsize=8.6, color=style.TEXT)
            fig.text(x + 0.205, y, str(m["percentile"]), fontsize=8.6, fontweight="bold",
                     color=style.TEXT, ha="right")
            _bar(fig, x, y - 0.013, 0.205, m["percentile"], pct_color(m["percentile"]))
            fig.text(x, y - 0.03, f"{metric_value(m)} · media {metric_value(m, m['avg'])}"
                     + (f" · {m['detail']}" if m.get("detail") else ""), fontsize=6.8, color=style.MUTED)

    # conclusión
    _panel(fig, (0.50, 0.30, 0.47, 0.16))
    fig.text(0.512, 0.425, "Conclusión", fontsize=10, fontweight="semibold", color=style.TEXT, fontfamily=DISPLAY)
    fig.text(0.512, 0.405, textwrap.fill(summary_text(bundle), width=92), fontsize=8.6, color=style.TEXT,
             va="top", linespacing=1.45)

    # similares
    _panel(fig, (0.50, 0.07, 0.47, 0.215), "Jugadores similares",
           "Perfil de percentiles más parecido entre todas las ligas y torneos (misma posición)")
    for i, s in enumerate(bundle["similar"][:5]):
        y = 0.188 - i * 0.026
        fig.text(0.512, y, _cut(s["player"], 27), fontsize=8.4, fontweight="bold", color=style.TEXT)
        fig.text(0.512 + 0.19, y, _cut(f"{s['team']} · {s['competition']}", 34), fontsize=7.4, color=style.MUTED)
        fig.text(0.958, y, f"{fmt(s['similarity'], 0)} %", fontsize=8.4, fontweight="bold",
                 color=style.TEXT, ha="right")
        _bar(fig, 0.862, y + 0.002, 0.06, s["similarity"], AVERAGE if s["similarity"] < 65 else ABOVE,
             h=0.006)
    return fig


# ---------------------------------------------------------------- página 2
def _card(fig, rect, card: dict, pr: dict):
    x, y, w, h = rect
    _panel(fig, rect)
    fig.text(x + 0.01, y + h - 0.026, card["title"], fontsize=11, fontweight="semibold", color=style.TEXT, fontfamily=DISPLAY)
    fig.text(x + 0.01, y + h - 0.044, card["question"], fontsize=7, color=style.MUTED)
    cols = {"value": x + w * 0.66, "avg": x + w * 0.82, "pct": x + w - 0.01}
    top = y + h - 0.068
    for key, lab in (("value", "valor"), ("avg", "media pos."), ("pct", "pct.")):
        fig.text(cols[key], top, lab, fontsize=6, color=style.MUTED, ha="right")
    rows = card["metrics"]
    step = min(0.039, (h - 0.085) / max(len(rows), 1))
    for i, m in enumerate(rows):
        ry = top - 0.02 - i * step
        fig.text(x + 0.01, ry, m["label"] + (" ↓" if m["lower_is_better"] else ""), fontsize=7.6, color=style.TEXT)
        fig.text(cols["value"], ry, metric_value(m), fontsize=7.6, fontweight="bold", color=style.TEXT, ha="right")
        fig.text(cols["avg"], ry, metric_value(m, m["avg"]), fontsize=7.2, color=style.MUTED, ha="right")
        fig.text(cols["pct"], ry, "estilo" if m["style"] else str(m["percentile"]), fontsize=7.4,
                 color=style.TEXT if not m["style"] else style.MUTED, ha="right", fontweight="bold")
        _bar(fig, x + 0.01, ry - 0.011, w - 0.02, m["percentile"], pct_color(m["percentile"], m["style"]),
             h=0.0045)
    if any(m["key"] == "def_height" for m in rows):        # campo con su altura y la media
        ax = fig.add_axes((x + 0.012, y + 0.012, w - 0.024, max(h - 0.15, 0.06)))
        Pitch(pitch_type="statsbomb", pitch_color=style.PANEL, line_color=style.GRID, linewidth=0.7).draw(ax=ax)
        ax.axvspan(0, pr["def_height"], color=style.VIZ, alpha=0.08)
        ax.axvline(pr["def_height_avg"], color=style.MUTED, ls=(0, (4, 3)), lw=1.2)
        ax.axvline(pr["def_height"], color=style.VIZ, lw=2)


def _page_detail(bundle: dict):
    p, pr = bundle["player"], bundle["profile"]
    fig = plt.figure(figsize=A4)
    group = PLURAL.get(pr["position_group"], pr["position_group"].lower())
    _header(fig, bundle, 2, f"Detalle · {pr['role_label']} — métricas en contexto frente a {pr['pool_size']} "
                            f"{group} de {pr['reference']}", big=False)

    # tarjetas: 2 columnas
    cards = pr["cards"]
    rows = math.ceil(len(cards) / 2)
    x0, x1, y0, y1, gap = 0.03, 0.625, 0.15, 0.875, 0.012
    w = (x1 - x0 - gap) / 2
    h = (y1 - y0 - gap * (rows - 1)) / rows
    for i, card in enumerate(cards):
        r, c = divmod(i, 2)
        _card(fig, (x0 + c * (w + gap), y1 - (r + 1) * h - r * gap, w, h), card, pr)

    # dos gráficos de su rol
    gx, gw = 0.64, 0.33
    gh = (y1 - y0 - gap) / 2
    for i, (title, sub, draw) in enumerate(_role_graphics(bundle)):
        gy = y1 - (i + 1) * gh - i * gap
        _panel(fig, (gx, gy, gw, gh), title, sub, size=10)
        chart = "acumulados" in title          # gráfico con ejes: necesita margen para las etiquetas
        rect = (gx + 0.04, gy + 0.05, gw - 0.06, gh - 0.12) if chart else (gx + 0.015, gy + 0.03, gw - 0.03, gh - 0.1)
        ax = fig.add_axes(rect)
        draw(ax)

    # contexto de equipo y metodología
    tc = pr["team_context"]
    _panel(fig, (0.03, 0.045, 0.94, 0.093))
    team = (f"Contexto de equipo: {tc['team']} · PPDA {fmt(tc['ppda'], 1)} (mediana de la competición "
            f"{fmt(tc['ppda_league'], 1)}; menos = presiona más) · {fmt(tc['possession'], 0)} % de posesión.  "
            if tc.get("ppda") is not None else "")
    method = (team + "Metodología: datos de eventos de StatsBomb Open Data. Valores por 90 minutos; * = ajustado "
              "por posesión (como si su equipo tuviera el 50 %). Percentiles frente a su misma posición con un "
              f"mínimo de {p['min_minutes']} minutos, ajustados por fiabilidad (empirical Bayes) y con máximo 99. "
              "xG y xGOT: modelos propios (XGBoost) entrenados con 4 ligas 15/16; el xGOT tiene en cuenta a qué "
              "punto de la portería va el tiro. Presiones que recuperan y recuperaciones tras pérdida: ventana de "
              "5 segundos. ↓ = menos es mejor.")
    fig.text(0.04, 0.125, textwrap.fill(method, width=215), fontsize=6.4, color=style.MUTED, va="top",
             linespacing=1.4)
    return fig


# ---------------------------------------------------------------- salidas
def scouting_pdf(bundle: dict, out_path: str) -> str:
    style.apply()
    matplotlib.rcParams["pdf.fonttype"] = 42          # fuentes incrustadas (texto seleccionable)
    with PdfPages(out_path, metadata={"Title": f"Informe de scouting · {bundle['player']['player']}",
                                      "Author": "football-analytics"}) as pdf:
        for page in (_page_summary, _page_detail):
            fig = page(bundle)
            pdf.savefig(fig, facecolor=style.BG)
            plt.close(fig)
    return out_path


def summary_png(bundle: dict, out_path: str) -> str:
    """Imagen resumen 16:9: radar, el gráfico principal de su rol, números clave y conclusión."""
    style.apply()
    p, pr = bundle["player"], bundle["profile"]
    fig = plt.figure(figsize=(16, 9), dpi=150)
    fig.text(0.04, 0.935, p["player"], fontsize=36, fontweight="semibold", color=style.TEXT, fontfamily=DISPLAY)
    fig.text(0.04, 0.895, f"{p['team']}  ·  {p['competition']}  ·  {p['position']}  ·  "
                          f"{p['minutes']} min en {p['matches']} partidos", fontsize=13, color=style.MUTED)
    note = context_note(bundle)
    if note:
        fig.text(0.97, 0.935, note, fontsize=12, color=style.VIZ, ha="right")
    group = PLURAL.get(pr["position_group"], pr["position_group"].lower())

    _panel(fig, (0.03, 0.08, 0.50, 0.78))
    fig.text(0.05, 0.82, f"Percentiles vs. {group}", fontsize=18, fontweight="semibold", fontfamily=DISPLAY)
    fig.text(0.05, 0.79, f"De {pr['reference']} · mínimo {p['min_minutes']} min · valores por 90 · "
                         "percentil ajustado por fiabilidad", fontsize=10.5, color=style.MUTED)
    ax = fig.add_axes((0.11, 0.17, 0.34, 0.53), projection="polar")
    draw_percentile_radar(ax, bundle["percentiles"])
    handles = [Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=c, markeredgecolor=c, label=g)
               for g, c in style.GROUP_COLORS.items() if g in set(bundle["percentiles"]["group"])]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.04, 0.09), ncol=3, frameon=False,
               labelcolor=style.TEXT, fontsize=10.5, handletextpad=0.3)

    title, sub, draw = _role_graphics(bundle)[0]
    _panel(fig, (0.55, 0.08, 0.42, 0.78))
    fig.text(0.57, 0.82, title, fontsize=18, fontweight="semibold", fontfamily=DISPLAY)
    fig.text(0.57, 0.79, sub, fontsize=10.5, color=style.MUTED)
    ax2 = fig.add_axes((0.585, 0.40, 0.35, 0.37))
    draw(ax2)
    _kpi_row(fig, p["kpis"][:4], 0.31, x0=0.575, x1=0.955, size=24, label_size=9.5, wrap=17)
    fig.text(0.575, 0.19, "Conclusión", fontsize=14, fontweight="semibold", color=style.TEXT, fontfamily=DISPLAY)
    fig.text(0.575, 0.165, textwrap.fill(summary_text(bundle), width=66), fontsize=11.5, color=style.TEXT,
             va="top", linespacing=1.4)
    fig.text(0.97, 0.035, "Datos: StatsBomb Open Data", fontsize=9.5, color=style.MUTED, ha="right")
    fig.text(0.03, 0.035, "football-analytics", fontsize=9.5, color=style.MUTED)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
