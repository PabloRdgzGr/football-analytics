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
from football_analytics.percentiles import RADAR_METRICS, add_percentiles, player_percentiles
from football_analytics.similarity import similar_players
from football_analytics.xg.model import design_matrix, load_xgboost, predict_xg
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
        self.pool = add_percentiles(players, MIN_MINUTES)
        self.pool = self.pool[self.pool["position_group"] != "Porteros"].reset_index(drop=True)
        self.pool["search"] = self.pool["player"].map(_norm) + " " + self.pool["team"].map(_norm)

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
            "kpis": {
                "shots": int(len(np_shots)),
                "goals": int(np_shots["is_goal"].sum()),
                "penalty_goals": int(pshots.loc[pshots["shot_type"] == "Penalty", "is_goal"].sum()),
                "xg_model": round(float(np_shots["xg_model"].sum()), 2),
                "xg_statsbomb": round(float(np_shots["xg"].sum()), 2),
                "xa": round(float(row["xa"]), 2),
                "key_passes": int(row["key_passes"]),
            },
            "conclusion": conclusion(pshots, pct),
        }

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
        df = df.sort_values(metric, ascending=False).head(limit)
        out = df[["player_id", "player", "team", "competition", "position", "minutes", metric, f"{metric}_pct"]]
        out = out.rename(columns={metric: "value", f"{metric}_pct": "percentile"})
        out["position"] = out["position"].map(position_es)
        return _records(out)

    def predict_shot(self, params: dict) -> dict:
        shot = synthetic_shots([params["x"]], [params["y"]], self.shots,
                               defenders_in_cone=params["defenders_in_cone"])
        shot["is_header"] = params["is_header"]
        shot["first_time"] = params["first_time"]
        shot["one_on_one"] = params["one_on_one"]
        shot["defenders_within_3y"] = params["defenders_close"]
        shot["nearest_defender_dist"] = 1.5 if params["defenders_close"] else float(
            self.shots["nearest_defender_dist"].median())
        shot["assist_type"] = params["assist_type"]
        shot["gk_dist_to_goal"] = params["gk_dist_to_goal"]
        shot["gk_dist_to_shot"] = max(float(shot["distance"].iloc[0]) - params["gk_dist_to_goal"], 0.5)
        xg = float(self.model.predict_proba(design_matrix(shot, self.columns))[:, 1][0])
        return {
            "xg": round(xg, 4),
            "distance": round(float(shot["distance"].iloc[0]), 1),
            "angle_deg": round(math.degrees(float(shot["angle"].iloc[0])), 1),
        }

    @staticmethod
    def metrics() -> list[dict]:
        return [{"key": c, "label": l.replace("\n", " "), "group": g} for c, l, g in RADAR_METRICS]
