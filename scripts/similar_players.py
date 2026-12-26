"""Busca los jugadores más parecidos a uno dado en todas las ligas procesadas.

Uso:
    python scripts/similar_players.py --player "Kanté"
    python scripts/similar_players.py --player "Dybala" --n 15
"""
from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from football_analytics.percentiles import add_percentiles  # noqa: E402
from football_analytics.similarity import similar_players  # noqa: E402


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--min-minutes", type=int, default=900)
    args = ap.parse_args()

    files = sorted((ROOT / "data" / "processed").glob("*/players.parquet"))
    if not files:
        sys.exit("No hay datos procesados. Ejecuta antes scripts/build_dataset.py")
    players = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    pool = add_percentiles(players, args.min_minutes)

    hits = pool[pool["player"].map(_norm).str.contains(_norm(args.player))]
    if hits.empty:
        sys.exit(f"No encuentro a '{args.player}' con ≥{args.min_minutes} minutos.")
    target = hits.iloc[0]
    print(f"\nMás parecidos a {target['player']} ({target['team']}, {target['competition']}):\n")
    out = similar_players(pool, target["player_id"], args.n)
    out["minutes"] = out["minutes"].round().astype(int)
    print(out.drop(columns="player_id").to_string())


if __name__ == "__main__":
    main()
