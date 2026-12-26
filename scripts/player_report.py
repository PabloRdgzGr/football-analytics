"""Genera el informe de scouting de un jugador: PDF de 2 páginas + imagen resumen.

Uso:
    python scripts/player_report.py --player "Vardy"
    python scripts/player_report.py --player "Messi" --comp "Mundial 2022"

Los ficheros se guardan en reports/ (ignorado por git). Es el mismo informe que se
descarga desde la web.
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from football_analytics.viz.scouting import scouting_pdf, summary_png  # noqa: E402
from webapp.service import DataService  # noqa: E402


def _slug(s: str) -> str:
    ascii_ = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", ascii_).strip("-")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", required=True, help="nombre o parte del nombre")
    ap.add_argument("--comp", default=None, help='competición, p. ej. "LaLiga 15/16" o "Euro 2024"')
    args = ap.parse_args()

    data = DataService()
    hits = data.search(args.player, args.comp, 5)
    if not hits:
        sys.exit(f"No hay ningún jugador con '{args.player}'" + (f" en {args.comp}" if args.comp else "") + ".")
    if len(hits) > 1:
        print("Varios resultados, uso el primero:", " | ".join(f"{h['player']} ({h['competition']})" for h in hits))
    hit = hits[0]
    bundle = data.report_bundle(hit["player_id"])

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    base = out / f"{_slug(hit['competition'])}_{_slug(hit['player'])}"
    scouting_pdf(bundle, str(base.with_suffix(".pdf")))
    summary_png(bundle, str(base.with_suffix(".png")))
    print(f"✓ {base.with_suffix('.pdf').relative_to(ROOT)}\n✓ {base.with_suffix('.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
