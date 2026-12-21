"""Descarga y caché de StatsBomb Open Data.

Los JSON se guardan en data/raw/ para no volver a descargarlos.
Fuente: https://github.com/statsbomb/open-data (licencia de uso no comercial).
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


_session = requests.Session()


def _get_json(rel_path: str, cache: bool = True) -> list | dict:
    """Devuelve el JSON de StatsBomb, usando la copia local si existe.

    Con cache=False no se guarda en disco (útil para ligas enteras: los
    eventos se procesan y se descartan, y solo se guardan las tablas Parquet).
    """
    local = RAW_DIR / rel_path
    if local.exists():
        return json.loads(local.read_text(encoding="utf-8"))
    for attempt in range(3):
        try:
            resp = _session.get(f"{BASE_URL}/{rel_path}", timeout=60)
            resp.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 2:
                raise
    if cache:
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(resp.text, encoding="utf-8")
    return resp.json()


def competitions() -> pd.DataFrame:
    return pd.DataFrame(_get_json("competitions.json"))


def matches(competition_id: int, season_id: int) -> pd.DataFrame:
    data = _get_json(f"matches/{competition_id}/{season_id}.json")
    return pd.json_normalize(data, sep="_")


def events(match_id: int, cache: bool = True) -> list[dict]:
    """Eventos crudos de un partido (lista de dicts, tal como los da StatsBomb)."""
    return _get_json(f"events/{match_id}.json", cache=cache)


def iter_events(match_ids: list[int], workers: int = 8, cache: bool = False):
    """Descarga en paralelo y va entregando (match_id, eventos) según llegan."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(events, mid, cache): mid for mid in match_ids}
        for fut in as_completed(futures):
            yield futures[fut], fut.result()
