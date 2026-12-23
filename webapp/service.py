"""Capa de datos de la web: carga los Parquet y el modelo una sola vez al arrancar.

Todas las consultas de la web son lecturas en memoria (milisegundos), por eso
la API es síncrona y no necesita base de datos ni cola de trabajos.
"""
from __future__ import annotations

import math
import unicodedata
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from football_analytics.insights import conclusion
from football_analytics.metrics import position_es
from scipy.ndimage import gaussian_filter

from football_analytics.metrics import CELL, GRID_X, GRID_Y
from football_analytics.percentiles import METRICS, TEMPLATES, add_percentiles, player_percentiles
from football_analytics.similarity import similar_players
from football_analytics.xg.model import GK_TYPICAL_DIST, design_matrix, load_xgboost, predict_xg
from football_analytics.xg.plots import synthetic_shots

ROOT = Path(__file__).resolve().parents[1]
MIN_MINUTES = 900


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
                "No hay datos procesados. Ejecuta antes: python scripts/build_dataset.py --comp all-2015"
            )
        players = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        players["player"] = players["player"].str.replace("''", "'", regex=False)  # "N''Golo" en los datos
        self.pool = add_percentiles(players, MIN_MINUTES)
        self.pool = self.pool[self.pool["position_group"] != "Porteros"].reset_index(drop=True)
        self.pool["search"] = self.pool["player"].map(_norm) + " " + self.pool["team"].map(_norm)

        self.grids = pd.concat([pd.read_parquet(f.parent / "grids.parquet") for f in files], ignore_index=True)
        self.progressive = pd.concat([pd.read_parquet(f.parent / "progressive.parquet") for f in files],
                                     ignore_index=True)
        shots = pd.concat([pd.read_parquet(f.parent / "shots.parquet") for f in files], ignore_index=True)
        matches = pd.concat([pd.read_parquet(f.parent / "matches.parquet") for f in files], ignore_index=True)
        self.model, self.columns = load_xgboost(root / "models")
        shots["xg_model"] = predict_xg(shots, self.model, self.columns)
        m = matches[["match_id", "match_date", "home_team_home_team_name", "away_team_away_team_name"]]
        m.columns = ["match_id", "date", "home", "away"]
        shots = shots.merge(m, on="match_id", how="left")
        shots["opponent"] = np.where(shots["team"] == shots["home"], shots["away"], shots["home"])
        self.shots = shots

    # ---------- consultas ----------
    @cached_property
    def leagues(self) -> list[str]:
        return sorted(self.pool["competition"].unique().tolist())

    @cached_property
    def groups(self) -> list[str]:
        order = ["Delanteros", "Extremos", "Mediapuntas", "Centrocampistas", "Laterales", "Centrales"]
        return [g for g in order if g in set(self.pool["position_group"])]

    def search(self, q: str, league: str | None, limit: int) -> list[dict]:
        df = self.pool
        if league:
            df = df[df["competition"] == league]
        if q:
            for token in _norm(q).split():
                df = df[df["search"].str.contains(token, regex=False)]
        df = df.sort_values("minutes", ascending=False).head(limit)
        out = df[["player_id", "player", "team", "competition", "position", "minutes"]].copy()
        out["position"] = out["position"].map(position_es)
        return _records(out)

    def _row(self, player_id: int) -> pd.Series | None:
        hit = self.pool[self.pool["player_id"] == player_id]
        return None if hit.empty else hit.iloc[0]

    def player(self, player_id: int) -> dict | None:
        row = self._row(player_id)
        if row is None:
            return None
        pct = player_percentiles(self.pool, player_id)
        pshots = self.shots[self.shots["player_id"] == player_id]
        np_shots = pshots[pshots["shot_type"] != "Penalty"]
        pct_out = pct.copy()
        pct_out["metric"] = pct_out["metric"].str.replace("\n", " ")
        pct_out["unit"] = np.where(pct_out["key"].str.endswith("_pct"), "%", "por 90")
        return {
            "player_id": int(row["player_id"]),
            "player": row["player"],
            "team": row["team"],
            "competition": row["competition"],
            "position": position_es(row["position"]),
            "position_group": row["position_group"],
            "minutes": int(row["minutes"]),
            "matches": int(row["matches"]),
            "pool_size": int(((self.pool["competition"] == row["competition"])
                              & (self.pool["position_group"] == row["position_group"])).sum()),
            "min_minutes": MIN_MINUTES,
            "percentiles": _records(pct_out),
            "kpis": self._kpis(row, pshots, np_shots),
            "conclusion": conclusion(pshots, pct, row["position_group"]),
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

    def heatmap(self, player_id: int, kind: str) -> dict:
        """Densidad suavizada (rejilla de 2 yardas + filtro gaussiano) y reparto por zonas."""
        g = self.grids[(self.grids["player_id"] == player_id) & (self.grids["kind"] == kind)]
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

    def progressive_actions(self, player_id: int, kind: str) -> list[dict]:
        df = self.progressive[(self.progressive["player_id"] == player_id) & (self.progressive["kind"] == kind)]
        return _records(df[["x", "y", "end_x", "end_y"]])

    def player_shots(self, player_id: int) -> list[dict]:
        df = self.shots[(self.shots["player_id"] == player_id) & (self.shots["shot_type"] != "Penalty")]
        cols = ["x", "y", "xg", "xg_model", "is_goal", "outcome", "body_part", "minute",
                "opponent", "date", "assist_type", "defenders_in_cone"]
        return _records(df[cols])

    def similar(self, player_id: int, n: int) -> list[dict]:
        if self._row(player_id) is None:
            return []
        out = similar_players(self.pool, player_id, n)
        out = out.merge(self.pool[["player", "team", "player_id"]], on=["player", "team"], how="left")
        out["position"] = out["position"].map(position_es)
        return _records(out.drop_duplicates("player_id"))

    def ranking(self, metric: str, league: str | None, group: str | None, limit: int) -> list[dict]:
        df = self.pool
        if league:
            df = df[df["competition"] == league]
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

        xg = float(self.model.predict_proba(design_matrix(shot, self.columns))[:, 1][0])
        return {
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
