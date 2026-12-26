"""Construye el dataset procesado de una o varias competiciones.

Uso:
    python scripts/build_dataset.py --comp premier-league-2015
    python scripts/build_dataset.py --comp all-2015            # las 4 ligas 15/16
    python scripts/build_dataset.py --comp all                 # ligas + Euro 2024 + Mundial 2022 + Copa América 2024

Genera en data/processed/<slug>/:
    player_match.parquet  (una fila por jugador y partido)
    shots.parquet         (una fila por tiro)
    grids.parquet         (mapas de calor: toques y acciones defensivas por celda de 2 yardas)
    progressive.parquet   (pases y conducciones progresivas, con origen y destino)
    team_match.parquet    (estilo de juego de cada equipo en cada partido: posesión, PPDA, field tilt…)
    network_nodes/edges   (redes de pases: posición media de cada titular y pases entre ellos)
    players.parquet       (temporada agregada, por 90)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from football_analytics import data  # noqa: E402
from football_analytics.metrics import aggregate_players, match_tables  # noqa: E402

COMPETITIONS = {
    "premier-league-2015": (2, 27, "Premier League 15/16"),
    "la-liga-2015": (11, 27, "LaLiga 15/16"),
    "serie-a-2015": (12, 27, "Serie A 15/16"),
    "ligue-1-2015": (7, 27, "Ligue 1 15/16"),
    "bundesliga-2023-leverkusen": (9, 281, "Bundesliga 23/24 (Leverkusen)"),
    "euro-2024": (55, 282, "Euro 2024"),
    "world-cup-2022": (43, 106, "Mundial 2022"),
    "copa-america-2024": (223, 282, "Copa América 2024"),
}
GROUPS = {
    "all-2015": ["premier-league-2015", "la-liga-2015", "serie-a-2015", "ligue-1-2015"],
    "all": ["premier-league-2015", "la-liga-2015", "serie-a-2015", "ligue-1-2015", "euro-2024", "world-cup-2022",
            "copa-america-2024"],
}

OUT_DIR = ROOT / "data" / "processed"
MIN_GRID_MINUTES = 600


def canonical_team_names(tables: dict, matches: pd.DataFrame) -> int:
    """Unifica los nombres de equipo de los eventos con los del calendario.

    StatsBomb llama a veces de dos formas al mismo equipo en los eventos ("Marseille" y
    "Olympique de Marseille"), lo que partía su temporada en dos. En cada partido, el
    nombre de los eventos que no está en el calendario se cambia por el que falta.
    """
    names = {r.match_id: {r.home_team_home_team_name, r.away_team_away_team_name} for r in matches.itertuples()}
    seen = {}
    for name in ("players", "shots", "team_match", "network_nodes"):
        for row in tables[name]:
            seen.setdefault(row["match_id"], set()).add(row["team"])
    alias = {}
    for mid, ev in seen.items():
        extra, missing = ev - names.get(mid, ev), names.get(mid, set()) - ev
        if len(extra) == 1 and len(missing) == 1:
            alias[(mid, next(iter(extra)))] = next(iter(missing))
    for name in ("players", "shots", "team_match", "network_nodes", "network_edges"):
        for row in tables[name]:
            for col in ("team", "opponent"):
                if col in row and (row["match_id"], row[col]) in alias:
                    row[col] = alias[(row["match_id"], row[col])]
    return len({v for v in alias.values()})


def build(slug: str, workers: int) -> None:
    comp_id, season_id, label = COMPETITIONS[slug]
    matches = data.matches(comp_id, season_id)
    ids = matches["match_id"].tolist()
    print(f"[{label}] {len(ids)} partidos")

    tables = {"players": [], "shots": [], "grids": [], "progressive": [],
              "team_match": [], "network_nodes": [], "network_edges": []}
    t0 = time.time()
    for i, (mid, evs) in enumerate(data.iter_events(ids, workers=workers), 1):
        for name, rows in match_tables(mid, evs).items():
            tables[name] += rows
        if i % 25 == 0 or i == len(ids):
            print(f"  {i}/{len(ids)} partidos · {time.time() - t0:.0f}s", flush=True)

    fixed = canonical_team_names(tables, matches)
    if fixed:
        print(f"  nombres de equipo unificados con el calendario: {fixed}")
    out = OUT_DIR / slug
    out.mkdir(parents=True, exist_ok=True)
    pm = pd.DataFrame(tables["players"]).assign(competition=label)
    # posesión de su equipo en cada partido (para el ajuste por posesión)
    poss = pd.DataFrame(tables["team_match"])[["match_id", "team", "possession"]]
    pm = pm.merge(poss, on=["match_id", "team"], how="left")
    sh = pd.DataFrame(tables["shots"]).assign(competition=label)
    pm.to_parquet(out / "player_match.parquet", index=False)
    sh.to_parquet(out / "shots.parquet", index=False)
    # rejillas de mapas de calor POR PARTIDO (para poder filtrar por local/visitante, rival...)
    grids = pd.DataFrame(tables["grids"])
    # solo jugadores con minutos suficientes para salir en la web (ahorra espacio)
    min_grid = MIN_GRID_MINUTES if label.endswith("15/16") else 0
    regulars = pm.groupby("player_id")["minutes"].sum().loc[lambda m: m >= min_grid].index
    grids = grids[grids["player_id"].isin(regulars)]
    grids.astype({"match_id": "int32", "player_id": "int32", "kind": "category", "gx": "int8", "gy": "int8",
                  "n": "int16"}).to_parquet(out / "grids.parquet", index=False)
    prog = pd.DataFrame(tables["progressive"]).round(1)
    prog.to_parquet(out / "progressive.parquet", index=False)
    pd.DataFrame(tables["team_match"]).assign(competition=label).to_parquet(out / "team_match.parquet", index=False)
    pd.DataFrame(tables["network_nodes"]).to_parquet(out / "network_nodes.parquet", index=False)
    pd.DataFrame(tables["network_edges"]).to_parquet(out / "network_edges.parquet", index=False)
    aggregate_players(pm).to_parquet(out / "players.parquet", index=False)
    matches.to_parquet(out / "matches.parquet", index=False)
    print(f"  ✓ guardado en {out.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comp", required=True, choices=[*COMPETITIONS, *GROUPS])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    for slug in GROUPS.get(args.comp, [args.comp]):
        build(slug, args.workers)


if __name__ == "__main__":
    main()
