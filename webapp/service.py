"""Capa de datos de la web: carga los Parquet y el modelo una sola vez al arrancar.

Todas las consultas de la web son lecturas en memoria (milisegundos), por eso
la API es síncrona y no necesita base de datos ni cola de trabajos.
"""
from __future__ import annotations

import math
import threading
import unicodedata
from collections import OrderedDict
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from football_analytics.goalkeepers import (ON_TARGET, add_goalkeeper_metrics, add_shooter_metrics, goalkeeper_table,
                                            on_target_shots, shooter_table)
from football_analytics.insights import conclusion
from football_analytics.metrics import position_es
from scipy.ndimage import gaussian_filter

from football_analytics.metrics import CELL, GRID_X, GRID_Y, aggregate_players
from football_analytics.percentiles import METRICS, RATIOS, TEMPLATES, add_percentiles, player_percentiles
from football_analytics.profiles import DETAIL, ROLES, STYLE, cards_for, role_of
from football_analytics.scouting import PRESETS, search_profiles
from football_analytics.similarity import SCOPES, is_league, reliability_label, similar_players
from football_analytics.teams import expected_points
from football_analytics.xg.model import GK_TYPICAL_DIST, design_matrix, explain_shot, load_xgboost, predict_xg
from football_analytics.xg.plots import synthetic_shots

ROOT = Path(__file__).resolve().parents[1]
TOURNAMENTS = ("Euro 2024", "Mundial 2022", "Copa América 2024")
MIN_MINUTES = {"default": 900, **{t: 270 for t in TOURNAMENTS}}   # torneos: 3 partidos completos
# orden fijo para el id único (raw_id*10 + índice): añadir una competición no cambia los ids existentes
COMP_ORDER = ["Euro 2024", "LaLiga 15/16", "Ligue 1 15/16", "Mundial 2022", "Premier League 15/16",
              "Serie A 15/16", "Copa América 2024"]


def min_minutes(competition: str) -> int:
    return MIN_MINUTES.get(competition, MIN_MINUTES["default"])


# ---------- filtros de contexto ----------
CONTEXT_KEYS = ("campo", "rival", "fase")
CONTEXT_VALUES = {"campo": {"local", "visitante"}, "rival": {"alta", "media", "baja", "resto"},
                  "fase": {"grupos", "eliminatorias"}}
CONTEXT_LABEL = {
    ("campo", "local"): "de local", ("campo", "visitante"): "de visitante",
    ("rival", "alta"): "contra la zona alta", ("rival", "media"): "contra la zona media",
    ("rival", "baja"): "contra la zona baja", ("rival", "resto"): "contra rivales que no llegaron a cuartos",
    ("fase", "grupos"): "en la fase de grupos", ("fase", "eliminatorias"): "en eliminatorias",
}
TOURNAMENT_ALTA = "contra rivales que llegaron a cuartos"
MIN_CONTEXT_MINUTES = 180            # suelo del mínimo de minutos en un contexto
MIN_POOL = 20                        # con menos jugadores para comparar, un percentil no significa nada


def parse_context(campo: str | None = None, rival: str | None = None, fase: str | None = None) -> tuple:
    """Normaliza el filtro de contexto a una tupla ordenada y hashable (vacía = sin filtro)."""
    raw = {"campo": campo, "rival": rival, "fase": fase}
    return tuple((k, raw[k]) for k in CONTEXT_KEYS if raw[k] in CONTEXT_VALUES[k])


def context_label(ctx: tuple, competition: str = "") -> str:
    parts = []
    for k, v in ctx:
        if (k, v) == ("rival", "alta") and not is_league(competition):
            parts.append(TOURNAMENT_ALTA)
        else:
            parts.append(CONTEXT_LABEL[(k, v)])
    return ", ".join(parts)


SCOPE_GROUPS = {"ligas": "4 grandes ligas 15/16", "selecciones": "Torneos de selecciones"}


def in_scope(df: pd.DataFrame, scope: str | None) -> pd.DataFrame:
    """Filtro de competición de las listas: una competición, "ligas" o "selecciones" (o nada = todas)."""
    if not scope:
        return df
    if scope == "ligas":
        return df[df["competition"].map(is_league)]
    if scope == "selecciones":
        return df[~df["competition"].map(is_league)]
    return df[df["competition"] == scope]


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def _clean(v):
    """Convierte tipos de numpy/pandas a tipos JSON."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if math.isnan(v) else round(float(v), 4)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict("records")]


class DataService:
    def __init__(self, root: Path = ROOT):
        folder = root / "data" / "processed"
        files = sorted(folder.glob("*/players.parquet"))
        if not files:
            raise RuntimeError(
                "No hay datos procesados. Ejecuta antes: python scripts/build_dataset.py --comp all"
            )
        players = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        players["player"] = players["player"].str.replace("''", "'", regex=False)  # "N''Golo" en los datos
        # jugador-partido de todas las competiciones (para los filtros de contexto)
        self.player_match = pd.concat([pd.read_parquet(f.parent / "player_match.parquet") for f in files],
                                      ignore_index=True)
        self.player_match["player"] = self.player_match["player"].str.replace("''", "'", regex=False)

        # rejillas y acciones progresivas, con su competición (un jugador puede estar en varias)
        label = {f.parent: pd.read_parquet(f, columns=["competition"])["competition"].iloc[0] for f in files}
        self.grids = pd.concat([pd.read_parquet(f.parent / "grids.parquet").assign(competition=label[f.parent])
                                for f in files], ignore_index=True)
        self.progressive = pd.concat([pd.read_parquet(f.parent / "progressive.parquet").assign(competition=label[f.parent])
                                      for f in files], ignore_index=True)
        shots = pd.concat([pd.read_parquet(f.parent / "shots.parquet") for f in files], ignore_index=True)
        matches = pd.concat([pd.read_parquet(f.parent / "matches.parquet") for f in files], ignore_index=True)
        self.model, self.columns = load_xgboost(root / "models")
        shots["xg_model"] = predict_xg(shots, self.model, self.columns)
        m = matches[["match_id", "match_date", "home_team_home_team_name", "away_team_away_team_name"]]
        m.columns = ["match_id", "date", "home", "away"]
        shots = shots.merge(m, on="match_id", how="left")
        self.matches = matches
        self.team_match = pd.concat([pd.read_parquet(f.parent / "team_match.parquet") for f in files],
                                    ignore_index=True)
        self.net_nodes = pd.concat([pd.read_parquet(f.parent / "network_nodes.parquet") for f in files],
                                   ignore_index=True)
        self.net_edges = pd.concat([pd.read_parquet(f.parent / "network_edges.parquet") for f in files],
                                   ignore_index=True)
        shots["opponent"] = np.where(shots["team"] == shots["home"], shots["away"], shots["home"])
        # porteros: xG a puerta y goles evitados (necesita los tiros, por eso va aquí)
        xgot_model, xgot_cols = load_xgboost(root / "models" / "xgot")
        ot = on_target_shots(shots)
        ot["xgot"] = xgot_model.predict_proba(design_matrix(ot, xgot_cols))[:, 1]
        self.on_target = ot                      # tiros a puerta con su xGOT (porteros)
        # tiradores: calidad de remate (xGOT − xG) con todos sus tiros a puerta sin penalti
        own = shots[(shots["shot_type"] != "Penalty") & shots["outcome"].isin(ON_TARGET)].copy()
        own["xgot"] = xgot_model.predict_proba(design_matrix(own, xgot_cols))[:, 1]
        self.own_on_target = own
        self.shots = shots
        # id único por jugador Y competición (Messi está en LaLiga 15/16, el Mundial 2022 y la Copa América 2024)
        extra = sorted(set(players["competition"]) - set(COMP_ORDER))
        self._comp_idx = {c: i for i, c in enumerate(COMP_ORDER + extra)}
        assert len(self._comp_idx) <= 10, "el id único admite 10 competiciones como máximo"
        self.all_rows = self._finish(players, shots, own, ot)
        self.pool = add_percentiles(self.all_rows, MIN_MINUTES)
        self._uid = dict(zip(zip(self.pool["raw_id"], self.pool["competition"]), self.pool["player_id"]))
        self._ctx_cache: OrderedDict = OrderedDict()
        self._ctx_lock = threading.Lock()      # la web pide ficha, perfil y tiros a la vez: se calcula una vez
        self._build_match_table()
        self._build_context_table()

    def _finish(self, players: pd.DataFrame, shots: pd.DataFrame, own: pd.DataFrame, ot: pd.DataFrame) -> pd.DataFrame:
        """Métricas de porteros y tiradores + id único. Mismo camino para la temporada y para un contexto."""
        players = add_goalkeeper_metrics(players, goalkeeper_table(ot))
        players = add_shooter_metrics(players, shooter_table(shots, own))
        players["raw_id"] = players["player_id"]
        players["player_id"] = players["raw_id"] * 10 + players["competition"].map(self._comp_idx)
        players["search"] = players["player"].map(_norm) + " " + players["team"].map(_norm)
        return players

    # ---------- consultas ----------
    @cached_property
    def leagues(self) -> list[str]:
        comps = self.pool["competition"].unique().tolist()
        return sorted(comps, key=lambda c: (not c.endswith("15/16"), c))   # ligas primero, luego torneos

    @cached_property
    def groups(self) -> list[str]:
        order = ["Delanteros", "Extremos", "Mediapuntas", "Centrocampistas", "Laterales", "Centrales", "Porteros"]
        return [g for g in order if g in set(self.pool["position_group"])]

    def search(self, q: str, league: str | None, limit: int, role: str | None = None) -> list[dict]:
        """Busca en TODAS las competiciones; si hay una elegida (`league`), sus jugadores salen primero."""
        df = self.pool
        if role in ROLES:
            df = df[df["position_group"].isin(ROLES[role]["groups"])]
        tokens = _norm(q).split() if q else []
        for token in tokens:
            df = df[df["search"].str.contains(token, regex=False)]
        if not tokens and league:                       # sin texto: solo la competición elegida
            df = in_scope(df, league)
        in_name = df["player"].map(_norm).map(lambda n: all(t in n for t in tokens)) if tokens else True
        in_comp = df.index.isin(in_scope(df, league).index) if league else True
        df = df.assign(_name=in_name, _comp=in_comp).sort_values(["_name", "_comp", "minutes"], ascending=False)
        out = df.head(limit)[["player_id", "player", "team", "competition", "position", "minutes"]].copy()
        out["position"] = out["position"].map(position_es)
        return _records(out)

    def _row(self, player_id: int) -> pd.Series | None:
        hit = self.pool[self.pool["player_id"] == player_id]
        return None if hit.empty else hit.iloc[0]

    def _view(self, player_id: int, ctx: tuple = (), reference: str = "group") -> dict | None:
        """Jugador visto en un contexto: su fila (temporada y contexto) y si entra en los percentiles."""
        base = self._row(player_id)
        if base is None:
            return None
        pool, rows = self.pool_for(ctx, reference)
        hit = pool[pool["player_id"] == player_id]
        reason = None
        if len(hit):
            row, eligible = hit.iloc[0], True
            # con filtros o comparando solo con su liga, el grupo puede quedar muy pequeño
            if (ctx or reference == "league") and int(row["pool_size"]) < MIN_POOL:
                eligible, reason = False, "pool"
        else:
            r2 = rows[rows["player_id"] == player_id]
            row, eligible, reason = (r2.iloc[0] if len(r2) else None), False, "minutes"
        matches = None
        if ctx:
            pairs = self._context_pairs(ctx)
            ok = set(zip(pairs["match_id"], pairs["team"]))
            pm = self._of(self.player_match, base)
            matches = {m for m, t in zip(pm["match_id"], pm["team"]) if (m, t) in ok}
        return {"base": base, "row": row, "eligible": eligible, "pool": pool, "ctx": ctx,
                "reference": reference, "matches": matches, "reason": reason}

    def _ctx_filter(self, df: pd.DataFrame, v: dict) -> pd.DataFrame:
        """Filas (de un partido) que entran en el contexto del jugador."""
        return df if v["matches"] is None else df[df["match_id"].isin(v["matches"])]

    def other_competitions(self, player_id: int) -> list[dict]:
        base = self._row(player_id)
        if base is None:
            return []
        same = self.pool[(self.pool["raw_id"] == base["raw_id"])]
        return _records(same[["player_id", "competition", "team", "minutes"]].sort_values(
            "competition", key=lambda c: c.map(lambda x: (not is_league(x), x))))

    def player(self, player_id: int, ctx: tuple = (), reference: str = "group") -> dict | None:
        v = self._view(player_id, ctx, reference)
        if v is None:
            return None
        base, row = v["base"], v["row"]
        pshots = self._ctx_filter(self._of(self.shots, base), v)
        np_shots = pshots[pshots["shot_type"] != "Penalty"]
        season_pct = player_percentiles(self.pool, player_id)
        if v["eligible"]:
            pct = player_percentiles(v["pool"], player_id)
        else:                     # muestra insuficiente en este contexto: valores sí, percentiles no
            pct = season_pct.copy()
            pct["value"] = [float(row[k]) if row is not None else None for k in pct["key"]]
            pct["percentile"] = None
        pct_out = pct.copy()
        pct_out["season_value"] = season_pct["value"].to_numpy()
        pct_out["metric"] = pct_out["metric"].str.replace("\n", " ")
        pct_out["unit"] = np.where(pct_out["key"].str.endswith("_pct"), "%", "por 90")
        ref_row = row if v["eligible"] else base
        out = {
            "player_id": int(base["player_id"]),
            "player": base["player"],
            "team": base["team"],
            "competition": base["competition"],
            "position": position_es(base["position"]),
            "position_group": base["position_group"],
            "minutes": int(row["minutes"]) if row is not None else 0,
            "matches": int(row["matches"]) if row is not None else 0,
            "pool_size": int(ref_row["pool_size"]),
            "role": role_of(base["position_group"]),
            "reference": ref_row["reference"],
            "reference_mode": reference,
            "min_minutes": self.context_min_minutes(ctx, base["competition"]),
            "percentiles": _records(pct_out),
            "kpis": self._kpis(row, pshots, np_shots) if row is not None else [],
            "conclusion": (conclusion(pshots.assign(xg=pshots["xg_model"]), pct, base["position_group"])
                           if v["eligible"] else ""),
            "other_competitions": self.other_competitions(player_id),
            "context": self._context_info(v),
        }
        return out

    def _context_info(self, v: dict) -> dict:
        base, row = v["base"], v["row"]
        comp = base["competition"]
        return {
            "active": bool(v["ctx"]),
            "filters": dict(v["ctx"]),
            "label": context_label(v["ctx"], comp),
            "minutes": int(row["minutes"]) if row is not None else 0,
            "matches": int(row["matches"]) if row is not None else 0,
            "season_minutes": int(base["minutes"]),
            "season_matches": int(base["matches"]),
            "min_minutes": self.context_min_minutes(v["ctx"], comp),
            "eligible": bool(v["eligible"]),
            "reason": v["reason"],
            "pool_size": int(row["pool_size"]) if row is not None and "pool_size" in row.index and not pd.isna(row["pool_size"]) else 0,
            "min_pool": MIN_POOL,
            "is_league": is_league(comp),
            "reference_mode": v["reference"],
        }

    @staticmethod
    def _kpis(row: pd.Series, pshots: pd.DataFrame, np_shots: pd.DataFrame) -> list[dict]:
        """Números clave de la cabecera, distintos según la posición."""
        n = lambda v: int(round(float(v)))  # noqa: E731
        pen = int(pshots.loc[pshots["shot_type"] == "Penalty", "is_goal"].sum())
        group = row["position_group"]
        if group in ("Delanteros", "Extremos", "Mediapuntas"):
            return [
                {"value": n(np_shots["is_goal"].sum()), "label": "Goles sin penalti" + (f" (+{pen} pen.)" if pen else "")},
                {"value": round(float(np_shots["xg_model"].sum()), 1), "label": "xG propio"},
                {"value": len(np_shots), "label": "Tiros"},
                {"value": round(float(row["xa"]), 1), "label": "xA"},
                {"value": n(row["key_passes"]), "label": "Pases clave"},
            ]
        if group == "Centrocampistas":
            return [
                {"value": round(float(row["pass_pct"]), 1), "label": "% de pase"},
                {"value": n(row["progressive_passes"]), "label": "Pases progresivos"},
                {"value": n(row["recoveries"]), "label": "Recuperaciones"},
                {"value": n(row["tackles_won"]), "label": "Entradas ganadas"},
                {"value": round(float(row["xa"]), 1), "label": "xA"},
            ]
        if group == "Laterales":
            return [
                {"value": f"{n(row['crosses'])}/{n(row['crosses_attempted'])}",
                 "label": f"Centros completados ({round(float(row['cross_pct']))} %)"},
                {"value": n(row["progressive_carries"]), "label": "Conducciones prog."},
                {"value": n(row["tackles_won"]), "label": "Entradas ganadas"},
                {"value": n(row["interceptions"]), "label": "Intercepciones"},
                {"value": round(float(row["xa"]), 1), "label": "xA"},
            ]
        if group == "Porteros":
            gp = float(row["goals_prevented"])
            return [
                {"value": f"{gp:+.1f}".replace(".", ","), "label": "Goles evitados (xG a puerta)"},
                {"value": round(float(row["save_pct"]), 1), "label": "% de paradas"},
                {"value": n(row["saves"]), "label": f"Paradas de {n(row['sot_faced'])} tiros a puerta"},
                {"value": n(row["gk_claims"]), "label": "Salidas a centros"},
                {"value": round(float(row["pass_pct"]), 1), "label": "% de pase"},
            ]
        return [  # centrales
            {"value": n(row["aerials_won"]), "label": "Duelos aéreos ganados"},
            {"value": round(float(row["aerial_pct"]), 1), "label": "% aéreos ganados"},
            {"value": n(row["clearances"]), "label": "Despejes"},
            {"value": n(row["interceptions"]), "label": "Intercepciones"},
            {"value": round(float(row["pass_pct"]), 1), "label": "% de pase"},
        ]

    # Zonas de "juego de posición": 6 alturas x 5 carriles (bandas, carriles interiores, centro)
    ZONE_X = [0, 18, 40, 60, 80, 102, 120]
    ZONE_Y = [0, 18, 30, 50, 62, 80]
    SMOOTH_YARDS = 4.0   # radio (sigma) del suavizado gaussiano, en yardas

    @staticmethod
    def _of(df: pd.DataFrame, row: pd.Series) -> pd.DataFrame:
        """Filas de una tabla que son de este jugador en esta competición."""
        return df[(df["player_id"] == row["raw_id"]) & (df["competition"] == row["competition"])]

    def report_bundle(self, player_id: int, ctx: tuple = (), reference: str = "group") -> dict | None:
        """Todo lo que necesita el informe de scouting (PDF y PNG) de un jugador, en su contexto."""
        v = self._view(player_id, ctx, reference)
        if v is None:
            return None
        base = v["base"]
        pshots = self._ctx_filter(self._of(self.shots, base), v)
        np_shots = pshots[pshots["shot_type"] != "Penalty"].copy()
        np_shots["xg"] = np_shots["xg_model"]          # el informe usa siempre el xG propio
        player = self.player(player_id, ctx, reference)
        if not v["eligible"]:                           # sin percentiles en este contexto: informe de temporada
            return self.report_bundle(player_id, (), reference) | {"context_skipped": player["context"]}
        bundle = {
            "player": player,
            "percentiles": player_percentiles(v["pool"], player_id),
            "profile": self.profile(player_id, ctx, reference),
            "similar": self.similar(player_id, 5),
            "shots": np_shots.sort_values("date").reset_index(drop=True),
            "touches": self.heatmap(player_id, "touches", ctx),
            "defensive": self.heatmap(player_id, "defensive", ctx),
            "prog_passes": pd.DataFrame(self.progressive_actions(player_id, "pass", ctx)),
            "prog_carries": pd.DataFrame(self.progressive_actions(player_id, "carry", ctx)),
        }
        if role_of(base["position_group"]) == "portero":
            faced = self.on_target[(self.on_target["gk_id"] == base["raw_id"])
                                   & (self.on_target["competition"] == base["competition"])]
            bundle["faced"] = self._ctx_filter(faced, v).reset_index(drop=True)
        return bundle

    def report(self, player_id: int, kind: str = "pdf", ctx: tuple = (), reference: str = "group") -> bytes | None:
        """Informe de scouting: PDF de 2 páginas (`pdf`) o imagen resumen (`png`)."""
        import tempfile

        from football_analytics.viz.scouting import scouting_pdf, summary_png
        bundle = self.report_bundle(player_id, ctx, reference)
        if bundle is None:
            return None
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / f"informe.{kind}"
            (scouting_pdf if kind == "pdf" else summary_png)(bundle, str(out))
            return out.read_bytes()

    def report_png(self, player_id: int) -> bytes | None:
        return self.report(player_id, "png")

    def heatmap(self, player_id: int, kind: str, ctx: tuple = ()) -> dict:
        """Densidad suavizada (rejilla de 2 yardas + filtro gaussiano) y reparto por zonas."""
        v = self._view(player_id, ctx)
        g = self._ctx_filter(self._of(self.grids, v["base"]), v)
        g = g[g["kind"] == kind].groupby(["gx", "gy"], as_index=False)["n"].sum()
        grid = np.zeros((GRID_Y, GRID_X), dtype=float)
        grid[g["gy"].to_numpy(), g["gx"].to_numpy()] = g["n"].to_numpy()
        total = float(grid.sum())
        # mode="constant": fuera del campo no hay acciones (no se "reflejan" en las bandas)
        density = gaussian_filter(grid, sigma=self.SMOOTH_YARDS / CELL, mode="constant")
        density = density / density.max() if density.max() > 0 else density

        c = lambda yards: yards // CELL  # noqa: E731  (yardas -> índice de celda)
        zones = []
        for x0, x1 in zip(self.ZONE_X[:-1], self.ZONE_X[1:]):
            for y0, y1 in zip(self.ZONE_Y[:-1], self.ZONE_Y[1:]):
                n = float(grid[c(y0):c(y1), c(x0):c(x1)].sum())
                zones.append({"x0": x0, "x1": x1, "y0": y0, "y1": y1, "n": int(n),
                              "pct": round(n / total * 100, 1) if total else 0.0})
        thirds = [int(grid[:, :c(40)].sum()), int(grid[:, c(40):c(80)].sum()), int(grid[:, c(80):].sum())]
        lanes = [int(grid[:c(30)].sum()), int(grid[c(30):c(50)].sum()), int(grid[c(50):].sum())]
        return {"kind": kind, "cell": CELL, "nx": GRID_X, "ny": GRID_Y, "total": int(total),
                "density": np.round(density, 3).tolist(), "zones": zones, "thirds": thirds, "lanes": lanes}

    def progressive_actions(self, player_id: int, kind: str, ctx: tuple = ()) -> list[dict]:
        v = self._view(player_id, ctx)
        df = self._ctx_filter(self._of(self.progressive, v["base"]), v)
        df = df[df["kind"] == kind]
        return _records(df[["x", "y", "end_x", "end_y"]])

    def player_shots(self, player_id: int, ctx: tuple = ()) -> list[dict]:
        v = self._view(player_id, ctx)
        if v is None:
            return []
        df = self._ctx_filter(self._of(self.shots, v["base"]), v)
        df = df[df["shot_type"] != "Penalty"]
        cols = ["x", "y", "xg", "xg_model", "is_goal", "outcome", "body_part", "minute",
                "opponent", "date", "assist_type", "defenders_in_cone"]
        return _records(df[cols])

    # ---------- perfil por posición ----------
    def roles(self) -> list[dict]:
        out = []
        for key, r in ROLES.items():
            n = int(self.pool["position_group"].isin(r["groups"]).sum())
            out.append({"key": key, "label": r["label"], "description": r["description"],
                        "groups": r["groups"], "players": n})
        return out

    def featured(self, role: str, league: str | None, limit: int) -> list[dict]:
        """Jugadores destacados de un rol: media de los percentiles de su radar."""
        if role not in ROLES:
            return []
        df = in_scope(self.pool[self.pool["position_group"].isin(ROLES[role]["groups"])], league)
        score = pd.Series(0.0, index=df.index)
        for g, part in df.groupby("position_group"):
            cols = [f"{c}_pct" for c, _ in TEMPLATES[g]]
            score.loc[part.index] = part[cols].mean(axis=1)
        df = df.assign(score=score.round(0)).sort_values(["score", "minutes"], ascending=False).head(limit)
        out = df[["player_id", "player", "team", "competition", "position", "minutes", "score"]].copy()
        out["position"] = out["position"].map(position_es)
        return _records(out)

    def profile(self, player_id: int, ctx: tuple = (), reference: str = "group") -> dict | None:
        """Tarjetas de métricas en contexto según el rol del jugador."""
        v = self._view(player_id, ctx, reference)
        if v is None:
            return None
        base, row = v["base"], v["row"]
        group = base["position_group"]
        ref_row = row if v["eligible"] else self._row(player_id)
        pool = v["pool"] if v["eligible"] else self.pool
        peers = pool[(pool["reference"] == ref_row["reference"]) & (pool["position_group"] == group)]
        season = self._row(player_id)
        cards = []
        for title, question, cols in cards_for(group):
            items = []
            for c in cols:
                if row is None or c not in row.index:
                    continue
                label, lower = METRICS[c]
                pct_unit = c in RATIOS or c.endswith(("_pct", "_share"))
                item = {"key": c, "label": label.replace("\n", " "),
                        "value": _clean(float(row[c])), "avg": _clean(float(peers[c].mean())),
                        "season_value": _clean(float(season[c])),
                        "percentile": int(row[f"{c}_pct"]) if v["eligible"] else None,
                        "lower_is_better": lower,
                        "style": c in STYLE, "adjusted": c.endswith("_padj_p90"),
                        "unit": "%" if pct_unit else ("yardas" if c == "def_height" else "por 90")}
                if c == "xg_per_shot":
                    item["unit"] = "por tiro"
                if c in DETAIL:
                    num, den = DETAIL[c]
                    item["detail"] = f"{int(round(row[num]))}/{int(round(row[den]))}"
                items.append(item)
            cards.append({"title": title, "question": question, "metrics": items})
        games = self._ctx_filter(self.team_match[(self.team_match["team"] == base["team"])
                                                 & (self.team_match["competition"] == base["competition"])], v)
        league = self.team_match[self.team_match["competition"] == base["competition"]]
        context = {
            "team": base["team"],
            "ppda": _clean(float(games["ppda"].median())) if len(games) else None,
            "ppda_league": _clean(float(league.groupby("team")["ppda"].median().median())),
            "possession": _clean(float(games["possession"].mean())) if len(games) else None,
        }
        return {"player_id": int(base["player_id"]), "role": role_of(group), "role_label": ROLES[role_of(group)]["label"],
                "position_group": group, "pool_size": int(ref_row["pool_size"]), "reference": ref_row["reference"],
                "cards": cards, "team_context": context, "context": self._context_info(v),
                "def_height": _clean(float(row["def_height"])) if row is not None else None,
                "def_height_avg": _clean(float(peers["def_height"].mean()))}

    def similar(self, player_id: int, n: int, scope: str = "same") -> list[dict]:
        if self._row(player_id) is None:
            return []
        out = similar_players(self.pool, player_id, n, scope if scope in SCOPES else "same")
        out["position"] = out["position"].map(position_es)
        return _records(out)

    # ---------- buscador de perfiles ----------
    def scouting_presets(self) -> list[dict]:
        return [{**p, "criteria": [{"key": k, "min": m, "label": METRICS[k][0].replace("\n", " "),
                                    "lower_is_better": METRICS[k][1]} for k, m in p["criteria"]]}
                for p in PRESETS]

    def scout(self, groups: list[str], criteria: list[tuple[str, int]], min_minutes: float, scope: str | None,
              ctx: tuple = (), reference: str = "group", limit: int = 50) -> dict:
        """Jugadores que cumplen todos los criterios (percentil mínimo), en una competición y un contexto."""
        pool, _ = self.pool_for(ctx, reference)
        pool = in_scope(pool, scope)
        if ctx or reference == "league":            # grupos de comparación demasiado pequeños: fuera
            pool = pool[pool["pool_size"] >= MIN_POOL]
        found = search_profiles(pool, groups, criteria, min_minutes, limit)

        def rows(df: pd.DataFrame) -> list[dict]:
            out = []
            for _, r in df.iterrows():
                crit = []
                for k, m in criteria:
                    label, lower = METRICS[k]
                    crit.append({"key": k, "label": label.replace("\n", " "), "min": m,
                                 "value": _clean(float(r[k])), "percentile": int(r[f"{k}_pct"]),
                                 "ok": int(r[f"{k}_pct"]) >= m, "lower_is_better": lower,
                                 "unit": "%" if k in RATIOS or k.endswith(("_pct", "_share")) else "por 90"})
                out.append({"player_id": int(r["player_id"]), "player": r["player"], "team": r["team"],
                            "competition": r["competition"], "position": position_es(r["position"]),
                            "position_group": r["position_group"], "minutes": int(r["minutes"]),
                            "matches": int(r["matches"]), "score": _clean(r.get("score", None)),
                            "reliability": reliability_label(float(r["minutes"])), "criteria": crit})
            return out

        return {"total": int(found["total"]), "searched": int(found["searched"]),
                "results": rows(found["results"]), "near": rows(found["near"]),
                "context": {"active": bool(ctx), "label": context_label(ctx), "filters": dict(ctx),
                            "reference_mode": reference},
                "scope": scope or "", "scope_label": SCOPE_GROUPS.get(scope, scope or "Todas las competiciones")}

    def ranking(self, metric: str, league: str | None, group: str | None, limit: int) -> list[dict]:
        df = in_scope(self.pool, league)
        if group:
            df = df[df["position_group"] == group]
        df = df.sort_values(metric, ascending=METRICS[metric][1]).head(limit)
        out = df[["player_id", "player", "team", "competition", "position", "minutes", metric, f"{metric}_pct"]]
        out = out.rename(columns={metric: "value", f"{metric}_pct": "percentile"})
        out["position"] = out["position"].map(position_es)
        return _records(out)

    def predict_shot(self, params: dict) -> dict:
        """xG de un tiro construido de forma coherente a partir de los controles del simulador."""
        p, notes = dict(params), []
        shot = synthetic_shots([p["x"]], [p["y"]], self.shots)
        dist = float(shot["distance"].iloc[0])

        # 1) Un mano a mano, por definición, no tiene defensores delante
        if p["one_on_one"] and (p["defenders_in_cone"] or p["defenders_close"]):
            p["defenders_in_cone"] = p["defenders_close"] = 0
            notes.append("Mano a mano: sin defensores entre el balón y la portería")
        # 2) El portero no puede salir más allá del tirador
        gk = min(p["gk_dist_to_goal"], max(dist - 1.0, 0.0))
        if gk < p["gk_dist_to_goal"]:
            notes.append(f"Portero limitado a {gk:.1f} yardas (no puede pasar al tirador)".replace(".", ","))

        # 3) El portero se coloca en la línea balón–centro de la portería (su posición natural)
        shot["gk_dist_to_goal"] = max(gk, 0.3)          # 0 = bajo palos (no "portero ausente")
        # "Portero encima" solo si ha salido a achicar: un tiro a 4 yardas con el portero
        # en su sitio no debe contar como portero saliendo a los pies.
        # (salir a achicar = adelantarse claramente más allá de su posición habitual, ~3 yardas)
        shot["gk_dist_to_shot"] = max(dist - gk, 0.5) if gk > GK_TYPICAL_DIST + 1 else max(dist - gk, 3.5)
        shot["gk_in_cone"] = True
        # 4) Defensor más cercano coherente con lo elegido (valores típicos de los datos reales)
        shot["defenders_in_cone"] = p["defenders_in_cone"]
        shot["defenders_within_3y"] = p["defenders_close"]
        shot["nearest_defender_dist"] = (self._near_def["close"] if p["defenders_close"]
                                         else self._near_def["cone"] if p["defenders_in_cone"]
                                         else self._near_def["free"])
        for k in ("is_header", "first_time", "one_on_one"):
            shot[k] = p[k]
        shot["assist_type"] = p["assist_type"]

        X = design_matrix(shot, self.columns)
        xg = float(self.model.predict_proba(X)[:, 1][0])
        expl = explain_shot(self.model, X)
        # texto del valor de cada variable para la explicación
        ASSIST = {"none": "sin asistencia", "pass": "pase", "cross": "centro", "through_ball": "pase filtrado",
                  "cutback": "pase atrás", "set_piece": "balón parado"}
        shown_value = {
            "distance": f"{dist:.1f} yd", "angle": f"{math.degrees(float(shot['angle'].iloc[0])):.0f}°",
            "defenders_in_cone": str(p["defenders_in_cone"]), "defenders_within_3y": str(p["defenders_close"]),
            "nearest_defender_dist": f"{float(shot['nearest_defender_dist'].iloc[0]):.1f} yd",
            "gk_dist_to_goal": f"{gk:.1f} yd", "assist_type": ASSIST.get(p["assist_type"], p["assist_type"]),
            "is_header": "sí" if p["is_header"] else "no", "first_time": "sí" if p["first_time"] else "no",
            "one_on_one": "sí" if p["one_on_one"] else "no",
            "gk_closing_down": "sí" if float(X["gk_closing_down"].iloc[0]) else "no",
            "technique": "normal", "play_pattern": "jugada", "shot_type": "jugada abierta",
        }
        for st in expl["steps"]:
            st["value"] = shown_value.get(st["feature"], "").replace(".", ",")
        return {
            "explanation": expl,
            "xg": round(xg, 4),
            "distance": round(dist, 1),
            "angle_deg": round(math.degrees(float(shot["angle"].iloc[0])), 1),
            "gk_max": round(max(dist - 1.0, 0.0), 1),
            "notes": notes,
        }

    @cached_property
    def _near_def(self) -> dict:
        """Mediana real de la distancia al defensor más cercano en cada situación."""
        s = self.shots[self.shots["has_freeze_frame"]]
        return {
            "close": float(s.loc[s["defenders_within_3y"] > 0, "nearest_defender_dist"].median()),
            "cone": float(s.loc[(s["defenders_within_3y"] == 0) & (s["defenders_in_cone"] > 0), "nearest_defender_dist"].median()),
            "free": float(s.loc[(s["defenders_within_3y"] == 0) & (s["defenders_in_cone"] == 0), "nearest_defender_dist"].median()),
        }

    # ------------------------------------------------------------------ comparador
    def compare(self, a: int, b: int, ctx: tuple = (), reference: str = "group") -> dict | None:
        """Dos jugadores con las 12 métricas de la posición del primero, en el mismo contexto.

        Cada percentil es frente al grupo de referencia de su jugador, así que se pueden
        comparar jugadores de ligas distintas. Si las muestras son muy distintas (35 partidos
        de liga frente a 6 de un Mundial), se avisa.
        """
        va_, vb_ = self._view(a, ctx, reference), self._view(b, ctx, reference)
        if va_ is None or vb_ is None:
            return None
        ra, rb = va_["row"], vb_["row"]
        if ra is None or rb is None:
            return {"error": "Uno de los dos no tiene minutos en este contexto",
                    "a": self._compare_info(va_), "b": self._compare_info(vb_)}
        tmpl = [(c, g) for c, g in TEMPLATES.get(va_["base"]["position_group"], TEMPLATES["Delanteros"])]
        both = va_["eligible"] and vb_["eligible"]
        metrics = []
        for col, group in tmpl:
            label, lower = METRICS[col]
            metrics.append({
                "key": col, "label": label.replace("\n", " "), "group": group, "lower_is_better": lower,
                "unit": "%" if col.endswith("_pct") else "por 90",
                "a_value": round(float(ra[col]), 3), "a_pct": int(ra[f"{col}_pct"]) if va_["eligible"] else None,
                "b_value": round(float(rb[col]), 3), "b_pct": int(rb[f"{col}_pct"]) if vb_["eligible"] else None,
            })
        sim = None
        if both:
            pa = np.array([m["a_pct"] for m in metrics], float) - 50
            pb = np.array([m["b_pct"] for m in metrics], float) - 50
            sim = round(float(pa @ pb / (np.linalg.norm(pa) * np.linalg.norm(pb) + 1e-9) * 100), 1)
        ma, mb = int(ra["minutes"]), int(rb["minutes"])
        warning = None
        if max(ma, mb) >= 2.5 * max(min(ma, mb), 1):
            warning = (f"Muestras muy distintas: {ma:,} min frente a {mb:,} min. ".replace(",", ".")
                       + "Los percentiles del que tiene menos minutos son menos fiables.")
        return {"a": self._compare_info(va_), "b": self._compare_info(vb_), "metrics": metrics,
                "similarity": sim, "warning": warning,
                "same_group": va_["base"]["position_group"] == vb_["base"]["position_group"],
                "context": {"active": bool(ctx), "label": context_label(ctx, va_["base"]["competition"]),
                            "filters": dict(ctx), "reference_mode": reference},
                "wins": {"a": sum((m["a_pct"] or 0) > (m["b_pct"] or 0) for m in metrics) if both else None,
                         "b": sum((m["b_pct"] or 0) > (m["a_pct"] or 0) for m in metrics) if both else None}}

    def _compare_info(self, v: dict) -> dict:
        b, r = v["base"], v["row"]
        return {"player_id": int(b["player_id"]), "player": b["player"], "team": b["team"],
                "competition": b["competition"], "position": position_es(b["position"]),
                "position_group": b["position_group"], "minutes": int(r["minutes"]) if r is not None else 0,
                "matches": int(r["matches"]) if r is not None else 0, "eligible": bool(v["eligible"]),
                "min_minutes": self.context_min_minutes(v["ctx"], b["competition"])}

    # ------------------------------------------------------------------ equipos
    STYLE = [  # (columna, etiqueta, menos_es_mejor, unidad)
        ("possession", "Posesión", False, "%"), ("pass_pct", "% de pase", False, "%"),
        ("ppda", "PPDA (presión)", True, ""), ("field_tilt", "Field tilt", False, "%"),
        ("directness", "Verticalidad", False, "%"), ("def_line_height", "Altura defensiva", False, "yd"),
        ("xg_for", "xG a favor / partido", False, ""), ("xg_against", "xG en contra / partido", True, ""),
    ]

    def _build_match_table(self) -> None:
        """Una fila por equipo y partido: resultado, xG (modelo propio) y xPts."""
        m = self.matches
        # nombre de liga del pipeline ("LaLiga 15/16"), no el de StatsBomb ("La Liga")
        league_of = dict(zip(self.team_match["match_id"], self.team_match["competition"]))
        xg = self.shots.groupby(["match_id", "team"])["xg_model"].apply(list)
        rows = []
        for r in m.itertuples():
            home, away = r.home_team_home_team_name, r.away_team_away_team_name
            xh, xa = xg.get((r.match_id, home), []), xg.get((r.match_id, away), [])
            pts_h, pts_a, pr = expected_points(xh, xa)
            for team, opp, gf, ga, xgf, xga, xpts, venue, pwin in (
                (home, away, r.home_score, r.away_score, sum(xh), sum(xa), pts_h, "Local", pr["win"]),
                (away, home, r.away_score, r.home_score, sum(xa), sum(xh), pts_a, "Visitante", pr["loss"]),
            ):
                pts = 3 if gf > ga else 1 if gf == ga else 0
                rows.append({"match_id": r.match_id, "competition": league_of[r.match_id], "date": r.match_date,
                             "week": r.match_week, "team": team, "opponent": opp, "venue": venue,
                             "gf": gf, "ga": ga, "xg_for": xgf, "xg_against": xga,
                             "points": pts, "xpts": xpts, "p_win": pwin})
        tm = pd.DataFrame(rows)
        self.team_games = tm.merge(self.team_match.drop(columns=["opponent", "competition"]),
                                   on=["match_id", "team"], how="left")

    def _build_context_table(self) -> None:
        """Contexto de cada partido para cada equipo: campo, zona del rival y fase.

        Ligas: zona del rival según la clasificación REAL final (1.º-6.º alta, 7.º-14.º media, resto baja).
        Torneos: campo neutral (no se filtra por local), rival "alta" si llegó a cuartos, y fase.
        """
        g = self.team_games[["match_id", "team", "opponent", "competition", "venue"]].copy()
        g["campo"] = g["venue"].str.lower()
        stage = dict(zip(self.matches["match_id"], self.matches["competition_stage_name"]))
        g["fase"] = np.where(g["match_id"].map(stage).eq("Group Stage"), "grupos", "eliminatorias")
        tier = {}
        for comp in g["competition"].unique():
            if is_league(comp):
                for row in self.league_table(comp):
                    tier[(comp, row["team"])] = "alta" if row["pos"] <= 6 else "media" if row["pos"] <= 14 else "baja"
            else:
                ids = self.matches.loc[self.matches["competition_stage_name"].isin(
                    ["Quarter-finals", "Semi-finals", "3rd Place Final", "Final"]), "match_id"]
                qf = set(g.loc[g["match_id"].isin(ids) & g["competition"].eq(comp), "team"])
                for t in g.loc[g["competition"] == comp, "team"].unique():
                    tier[(comp, t)] = "alta" if t in qf else "resto"
        g["rival"] = [tier.get((c, o)) for c, o in zip(g["competition"], g["opponent"])]
        self.match_ctx = g

    def _context_pairs(self, ctx: tuple) -> pd.DataFrame:
        """(match_id, team, opponent) de los partidos que cumplen el filtro."""
        g = self.match_ctx
        mask = pd.Series(True, index=g.index)
        for k, v in ctx:
            if k == "campo":                       # en torneos el campo es neutral: no se filtra
                mask &= (g["campo"] == v) | ~g["competition"].map(is_league)
            elif k == "fase":                      # en ligas no hay fases
                mask &= (g["fase"] == v) | g["competition"].map(is_league)
            else:
                mask &= g["rival"] == v
        return g.loc[mask, ["match_id", "team", "opponent", "competition"]]

    def context_min_minutes(self, ctx: tuple, competition: str) -> int:
        """Mínimo de minutos en un contexto: el de la competición × la parte de partidos que entra en él."""
        base = min_minutes(competition)
        if not ctx:
            return base
        g = self.match_ctx[self.match_ctx["competition"] == competition]
        share = (self._context_pairs(ctx).query("competition == @competition").groupby("team").size()
                 / g.groupby("team").size()).median()
        share = 0.0 if pd.isna(share) else float(share)
        return int(max(round(base * share / 10) * 10, MIN_CONTEXT_MINUTES))

    def pool_for(self, ctx: tuple = (), reference: str = "group") -> tuple[pd.DataFrame, pd.DataFrame]:
        """(pool con percentiles, todas las filas) para un contexto y una referencia. Con caché."""
        if not ctx and reference == "group":
            return self.pool, self.all_rows
        key = (ctx, reference)
        with self._ctx_lock:
            if key not in self._ctx_cache:
                self._ctx_cache[key] = self._compute_pool(ctx, reference)
                if len(self._ctx_cache) > 16:
                    self._ctx_cache.popitem(last=False)
            self._ctx_cache.move_to_end(key)
            return self._ctx_cache[key]

    def _compute_pool(self, ctx: tuple, reference: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        if ctx:
            pairs = self._context_pairs(ctx)
            ok = set(zip(pairs["match_id"], pairs["team"]))
            vs = set(zip(pairs["match_id"], pairs["opponent"]))     # tiros del rival = los que defiende
            pm = self.player_match[[k in ok for k in zip(self.player_match["match_id"], self.player_match["team"])]]
            rows = pd.concat([aggregate_players(part) for _, part in pm.groupby("competition")], ignore_index=True)
            rows["player"] = rows["player"].str.replace("''", "'", regex=False)
            # misma posición y equipo que en la temporada (para comparar con su grupo de siempre)
            base = self.all_rows.set_index(["player_id", "competition"])
            idx = list(zip(rows["player_id"], rows["competition"]))
            rows = rows[[(p * 10 + self._comp_idx[c], c) in base.index for p, c in idx]].copy()
            uid = [p * 10 + self._comp_idx[c] for p, c in zip(rows["player_id"], rows["competition"])]
            for col in ("position", "position_group", "team"):
                rows[col] = base.loc[list(zip(uid, rows["competition"])), col].to_numpy()
            key_sh = list(zip(self.shots["match_id"], self.shots["team"]))
            shots = self.shots[[k in ok for k in key_sh]]
            own = self.own_on_target[[k in ok for k in zip(self.own_on_target["match_id"], self.own_on_target["team"])]]
            ot = self.on_target[[k in vs for k in zip(self.on_target["match_id"], self.on_target["team"])]]
            all_rows = self._finish(rows, shots, own, ot)
            need = {c: self.context_min_minutes(ctx, c) for c in all_rows["competition"].unique()}
        else:
            all_rows, need = self.all_rows, MIN_MINUTES
        pool = add_percentiles(all_rows, {**need, "default": MIN_MINUTES["default"]} if ctx else need,
                               reference=reference)
        return pool, all_rows

    def league_table(self, league: str) -> list[dict]:
        g = self.team_games[self.team_games["competition"] == league]
        t = g.groupby("team").agg(pj=("match_id", "count"), pts=("points", "sum"), gf=("gf", "sum"),
                                  ga=("ga", "sum"), xg=("xg_for", "sum"), xga=("xg_against", "sum"),
                                  xpts=("xpts", "sum"), possession=("possession", "mean"), ppda=("ppda", "mean"))
        t["dg"] = t["gf"] - t["ga"]
        t = t.sort_values(["pts", "dg", "gf"], ascending=False).reset_index()
        t["pos"] = range(1, len(t) + 1)
        t["xpos"] = t["xpts"].rank(ascending=False, method="first").astype(int)
        return _records(t.round(2))

    def teams_list(self) -> list[dict]:
        t = self.team_games[["team", "competition"]].drop_duplicates().sort_values(["competition", "team"])
        return _records(t)

    def team(self, team: str, league: str) -> dict | None:
        g = self.team_games[(self.team_games["competition"] == league) & (self.team_games["team"] == team)]
        if g.empty:
            return None
        lg = self.team_games[self.team_games["competition"] == league]
        season = lg.groupby("team")[[c for c, *_ in self.STYLE]].mean()
        style = []
        for col, label, lower, unit in self.STYLE:
            pct = season[col].rank(pct=True, ascending=not lower)[team] * 100
            style.append({"key": col, "label": label, "value": round(float(season.loc[team, col]), 2),
                          "unit": unit, "percentile": int(round(pct)), "lower_is_better": lower,
                          "league_avg": round(float(season[col].mean()), 2)})
        table = {r["team"]: r for r in self.league_table(league)}[team]
        entries = g[["entries_left", "entries_centre", "entries_right"]].sum()
        games = g.sort_values("date")[["match_id", "date", "week", "opponent", "venue", "gf", "ga",
                                       "xg_for", "xg_against", "points", "xpts", "possession"]]
        squad = self.pool[(self.pool["team"] == team) & (self.pool["competition"] == league)]
        squad = squad.sort_values("minutes", ascending=False)[
            ["player_id", "player", "position", "minutes", "goals", "npxg", "xa", "progressive_passes"]].copy()
        squad["position"] = squad["position"].map(position_es)
        n = len(lg["team"].unique())
        return {
            "team": team, "competition": league, "table": table, "n_teams": n, "style": style,
            "entries": {"left": int(entries.iloc[0]), "centre": int(entries.iloc[1]), "right": int(entries.iloc[2])},
            "games": _records(games.round(3)), "squad": _records(squad.head(14).round(2)),
        }

    def match(self, match_id: int) -> dict | None:
        g = self.team_games[self.team_games["match_id"] == match_id]
        if g.empty:
            return None
        home = g[g["venue"] == "Local"].iloc[0]
        away = g[g["venue"] == "Visitante"].iloc[0]
        meta = self.matches[self.matches["match_id"] == match_id].iloc[0]
        stats_cols = ["possession", "pass_pct", "passes", "ppda", "field_tilt", "directness",
                      "def_line_height", "pressures", "crosses"]
        sh = self.shots[self.shots["match_id"] == match_id].sort_values(["period", "minute"])
        shots = sh[["team", "player", "player_id", "period", "minute", "x", "y", "xg_model", "xg",
                    "is_goal", "outcome", "body_part", "shot_type"]]
        nets = {}
        for side in (home, away):
            nodes = self.net_nodes[(self.net_nodes["match_id"] == match_id) & (self.net_nodes["team"] == side["team"])]
            e = self.net_edges[(self.net_edges["match_id"] == match_id) & (self.net_edges["team"] == side["team"])].copy()
            # combinar A→B y B→A en una sola arista
            e["a"], e["b"] = e[["passer", "recipient"]].min(axis=1), e[["passer", "recipient"]].max(axis=1)
            e = e.groupby(["a", "b"], as_index=False)["n"].sum()
            nodes = nodes.assign(uid=[self._uid.get((pid, home["competition"])) for pid in nodes["player_id"]])
            nets[side["team"]] = {"nodes": _records(nodes.drop(columns=["match_id", "team"])),
                                  "edges": _records(e)}
        side = lambda r: {  # noqa: E731
            "team": r["team"], "goals": int(r["gf"]), "xg": round(float(r["xg_for"]), 2),
            "xpts": round(float(r["xpts"]), 2), "p_win": round(float(r["p_win"]), 3),
            "shots": int((sh["team"] == r["team"]).sum()),
            **{c: (None if pd.isna(r[c]) else round(float(r[c]), 1)) for c in stats_cols},
        }
        return {
            "match_id": int(match_id), "competition": home["competition"], "date": home["date"],
            "week": int(home["week"]), "stadium": meta.get("stadium_name"),
            "home": side(home), "away": side(away),
            "p_draw": round(1 - float(home["p_win"]) - float(away["p_win"]), 3),
            "shots": _records(shots.round(3)), "networks": nets,
        }

    @staticmethod
    def metrics() -> list[dict]:
        """Todas las métricas, con su bloque (para el color) y si menos es mejor."""
        block = {}
        for tmpl in TEMPLATES.values():
            for col, grp in tmpl:
                block.setdefault(col, grp)
        return [{"key": c, "label": label.replace("\n", " "), "group": block.get(c, "Ataque"),
                 "lower_is_better": low, "unit": "%" if c.endswith("_pct") else "por 90"}
                for c, (label, low) in METRICS.items()]
