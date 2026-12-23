"""Genera el informe visual de un jugador.

Uso:
    python scripts/player_report.py --comp premier-league-2015 --player "Vardy"
    python scripts/player_report.py --comp premier-league-2015 --player "Kane" --min-minutes 1200
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from football_analytics.percentiles import add_percentiles, player_percentiles  # noqa: E402
from football_analytics.viz import player_report  # noqa: E402


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comp", required=True, help="slug de data/processed/")
    ap.add_argument("--player", required=True, help="nombre o parte del nombre")
    ap.add_argument("--min-minutes", type=int, default=900)
    args = ap.parse_args()

    folder = ROOT / "data" / "processed" / args.comp
    players = pd.read_parquet(folder / "players.parquet")
    players["player"] = players["player"].str.replace("''", "'", regex=False)
    shots = pd.read_parquet(folder / "shots.parquet")
    pool = add_percentiles(players, args.min_minutes)

    hits = pool[pool["player"].map(_norm).str.contains(_norm(args.player))]
    if hits.empty:
        sys.exit(f"No hay ningún jugador con '{args.player}' y ≥{args.min_minutes} minutos.")
    if len(hits) > 1:
        print("Varios resultados, uso el de más minutos:", ", ".join(hits["player"].head(5)))
    player = hits.iloc[0]

    pct = player_percentiles(pool, player["player_id"])
    pshots = shots[shots["player_id"] == player["player_id"]]
    slug = re.sub(r"[^a-z0-9]+", "-", _norm(player["player"])).strip("-")
    out = ROOT / "reports" / f"{args.comp}_{slug}.png"
    out.parent.mkdir(exist_ok=True)
    player_report(player, pct, pshots, args.min_minutes, str(out))
    print(f"✓ {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
