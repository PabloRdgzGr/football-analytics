"""Descarga y caché de StatsBomb Open Data.

Los JSON se guardan en data/raw/ para no volver a descargarlos.
Fuente: https://github.com/statsbomb/open-data (licencia de uso no comercial).
"""
from __future__ import annotations

import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


_session = requests.Session()


def _get_json(rel_path: str, cache: bool = True) -> list | dict:
    """Devuelve el JSON de StatsBomb, usando la copia local si existe.

    La caché se guarda comprimida (.json.gz, ~8 veces menos espacio), así que
    reprocesar las ligas no vuelve a descargar nada. Si GitHub limita las
    descargas (HTTP 429), se espera y se reintenta.
    """
    gz = RAW_DIR / (rel_path + ".gz")
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            return json.load(f)
    plain = RAW_DIR / rel_path
    if plain.exists():
        return json.loads(plain.read_text(encoding="utf-8"))
    for attempt in range(6):
        try:
            resp = _session.get(f"{BASE_URL}/{rel_path}", timeout=60)
            if resp.status_code == 429:
                time.sleep(15 * (attempt + 1))
                continue
            resp.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(2 * (attempt + 1))
    else:
        resp.raise_for_status()
    if cache:
        # escritura atómica: si se interrumpe, no queda un archivo a medias en la caché
        gz.parent.mkdir(parents=True, exist_ok=True)
        tmp = gz.with_suffix(".gz.tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            f.write(resp.text)
        tmp.replace(gz)
    return resp.json()


def competitions() -> pd.DataFrame:
    return pd.DataFrame(_get_json("competitions.json"))


def matches(competition_id: int, season_id: int) -> pd.DataFrame:
    data = _get_json(f"matches/{competition_id}/{season_id}.json")
    return pd.json_normalize(data, sep="_")


def events(match_id: int, cache: bool = True) -> list[dict]:
    """Eventos crudos de un partido (lista de dicts, tal como los da StatsBomb)."""
    return _get_json(f"events/{match_id}.json", cache=cache)


def iter_events(match_ids: list[int], workers: int = 8, cache: bool = True):
    """Descarga en paralelo y va entregando (match_id, eventos) según llegan."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(events, mid, cache): mid for mid in match_ids}
        for fut in as_completed(futures):
            yield futures[fut], fut.result()
