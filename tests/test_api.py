"""Tests de la API. Necesitan los datos procesados y el modelo; si no están, se saltan."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if not list((ROOT / "data" / "processed").glob("*/players.parquet")) or not (ROOT / "models" / "xg_xgboost.json").exists():
    pytest.skip("Sin datos procesados (ejecuta scripts/build_dataset.py)", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from webapp.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_search_and_player_flow(client):
    hits = client.get("/api/jugadores", params={"q": "vardy"}).json()
    assert hits and hits[0]["player"] == "Jamie Vardy"
    pid = hits[0]["player_id"]

    p = client.get(f"/api/jugadores/{pid}").json()
    assert p["kpis"][0]["value"] == 19 and len(p["percentiles"]) == 12
    assert all(0 <= x["percentile"] <= 100 for x in p["percentiles"])

    shots = client.get(f"/api/jugadores/{pid}/tiros").json()
    assert len(shots) == p["kpis"][2]["value"]
    assert client.get(f"/api/jugadores/{pid}/similares", params={"n": 5}).status_code == 200


def test_unknown_player_is_404(client):
    assert client.get("/api/jugadores/999999999").status_code == 404


def test_ranking_validates_metric(client):
    assert client.get("/api/ranking", params={"metrica": "xa_p90"}).status_code == 200
    assert client.get("/api/ranking", params={"metrica": "nope"}).status_code == 400


def test_xg_endpoint(client):
    near = client.post("/api/xg", json={"x": 114, "y": 40, "defenders_in_cone": 0}).json()["xg"]
    far = client.post("/api/xg", json={"x": 90, "y": 40, "defenders_in_cone": 0}).json()["xg"]
    blocked = client.post("/api/xg", json={"x": 114, "y": 40, "defenders_in_cone": 4}).json()["xg"]
    assert near > far and near > blocked
    assert client.post("/api/xg", json={"x": 200}).status_code == 422


def test_defender_gets_defensive_radar_and_heatmap(client):
    pid = client.get("/api/jugadores", params={"q": "van dijk"}).json()[0]["player_id"]
    p = client.get(f"/api/jugadores/{pid}").json()
    keys = {m["key"] for m in p["percentiles"]}
    assert "clearances_p90" in keys and "goals_p90" not in keys
    heat = client.get(f"/api/jugadores/{pid}/mapa-calor", params={"tipo": "defensive"}).json()
    assert heat["total"] > 0 and heat["thirds"][0] > heat["thirds"][2]   # defiende en su campo
    assert client.get(f"/api/jugadores/{pid}/progresivos", params={"tipo": "carry"}).status_code == 200
