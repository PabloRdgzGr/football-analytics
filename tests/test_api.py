"""Tests de la API. Necesitan los datos procesados y el modelo; si no están, se saltan."""
import re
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
    assert "clearances_padj_p90" in keys and "goals_p90" not in keys   # despejes ajustados por posesión
    heat = client.get(f"/api/jugadores/{pid}/mapa-calor", params={"tipo": "defensive"}).json()
    assert heat["total"] > 0 and heat["thirds"][0] > heat["thirds"][2]   # defiende en su campo
    assert client.get(f"/api/jugadores/{pid}/progresivos", params={"tipo": "carry"}).status_code == 200


def test_league_table_and_team(client):
    table = client.get("/api/clasificacion", params={"liga": "Premier League 15/16"}).json()
    assert table[0]["team"] == "Leicester City" and table[0]["pts"] == 81     # campeón real
    assert len(table) == 20 and all(0 <= r["xpts"] <= 114 for r in table)
    laliga = client.get("/api/clasificacion", params={"liga": "LaLiga 15/16"}).json()
    assert laliga[0]["team"] == "Barcelona"
    team = client.get("/api/equipo", params={"nombre": "Leicester City", "liga": "Premier League 15/16"}).json()
    assert len(team["games"]) == 38 and team["style"]
    assert client.get("/api/equipo", params={"nombre": "Nope", "liga": "LaLiga 15/16"}).status_code == 404


def test_match_detail(client):
    team = client.get("/api/equipo", params={"nombre": "Leicester City", "liga": "Premier League 15/16"}).json()
    m = client.get(f"/api/partidos/{team['games'][0]['match_id']}").json()
    assert (m["home"]["goals"], m["away"]["goals"]) == (4, 2)                 # Leicester 4-2 Sunderland, J1
    assert abs(m["home"]["p_win"] + m["p_draw"] + m["away"]["p_win"] - 1) < 1e-6
    assert len(m["networks"][m["home"]["team"]]["nodes"]) == 11


def test_compare_players(client):
    find = lambda q: client.get("/api/jugadores", params={"q": q}).json()[0]["player_id"]  # noqa: E731
    r = client.get("/api/comparar", params={"a": find("kante"), "b": find("busquets")}).json()
    assert len(r["metrics"]) == 12 and r["same_group"]
    assert -100 <= r["similarity"] < 50       # perfiles distintos (Kanté conduce y recupera; Busquets organiza)
    assert r["wins"]["a"] + r["wins"]["b"] <= 12
    same = client.get("/api/comparar", params={"a": find("kante"), "b": find("kante")}).json()
    assert same["similarity"] > 99
    assert client.get("/api/comparar", params={"a": 1, "b": 2}).status_code == 404


def test_xg_explanation_adds_up(client):
    r = client.post("/api/xg", json={"x": 112, "y": 40, "is_header": True, "assist_type": "cross"}).json()
    e = r["explanation"]
    assert abs(e["base"] + sum(s["delta"] for s in e["steps"]) - r["xg"]) < 1e-4
    header = next(s for s in e["steps"] if s["feature"] == "is_header")
    assert header["delta"] < 0                       # rematar de cabeza resta


def test_goalkeepers(client):
    pid = client.get("/api/jugadores", params={"q": "oblak"}).json()[0]["player_id"]
    p = client.get(f"/api/jugadores/{pid}").json()
    assert p["position_group"] == "Porteros" and len(p["percentiles"]) == 8
    assert {m["key"] for m in p["percentiles"]} >= {"goals_prevented_p90", "save_pct"}


def test_tournaments_and_unique_ids(client):
    hits = [h for h in client.get("/api/jugadores", params={"q": "messi"}).json()]
    comps = {h["competition"]: h["player_id"] for h in hits}
    assert {"LaLiga 15/16", "Mundial 2022"} <= set(comps)
    assert comps["LaLiga 15/16"] != comps["Mundial 2022"]                 # una ficha por competición
    wc = client.get(f"/api/jugadores/{comps['Mundial 2022']}").json()
    assert wc["min_minutes"] == 270
    assert wc["kpis"][0]["value"] == 3 and "+4 pen." in wc["kpis"][0]["label"]   # 7 goles, sin tandas de penaltis
    liga = client.get(f"/api/jugadores/{comps['LaLiga 15/16']}").json()
    assert liga["kpis"][0]["value"] == 23                                  # 26 goles, 3 de penalti


def test_report_download(client):
    pid = client.get("/api/jugadores", params={"q": "vardy"}).json()[0]["player_id"]
    r = client.get(f"/api/jugadores/{pid}/informe.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"
    r = client.get(f"/api/jugadores/{pid}/informe.pdf")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf" and r.content[:4] == b"%PDF"
    assert len(re.findall(rb"/Type\s*/Page[^s]", r.content)) == 2               # dos páginas
    assert 'filename="informe-jamie-vardy.pdf"' in r.headers["content-disposition"]


def test_report_every_role_and_non_ascii_names(client):
    # un portero (gráficos propios) y un nombre con letras fuera de ASCII (cabecera HTTP)
    for q in ("oblak", "livakovic", "busquets", "pique"):
        pid = client.get("/api/jugadores", params={"q": q}).json()[0]["player_id"]
        r = client.get(f"/api/jugadores/{pid}/informe.pdf")
        assert r.status_code == 200 and r.content[:4] == b"%PDF", q


def test_roles_and_role_search(client):
    roles = {r["key"]: r for r in client.get("/api/roles").json()}
    assert set(roles) == {"delantero", "medio", "defensa", "portero"}
    assert roles["defensa"]["groups"] == ["Centrales", "Laterales"]
    # "pique" encuentra a Piqué antes que a jugadores del Olympique
    assert client.get("/api/jugadores", params={"q": "pique"}).json()[0]["player"].startswith("Gerard Piqué")
    # con rol, solo jugadores de esa posición
    hits = client.get("/api/jugadores", params={"q": "marseille", "rol": "portero"}).json()
    assert hits and all(h["position"] == "Portero" for h in hits)
    feat = client.get("/api/roles/medio/destacados", params={"limit": 5}).json()
    assert len(feat) == 5 and feat[0]["score"] >= feat[-1]["score"]


def test_profile_cards_by_role(client):
    kante = client.get("/api/jugadores", params={"q": "kante", "liga": "Premier League 15/16"}).json()[0]
    pr = client.get(f"/api/jugadores/{kante['player_id']}/perfil").json()
    assert pr["role"] == "medio" and [c["title"] for c in pr["cards"]][:2] == ["Progresión", "Bajo presión"]
    metrics = {m["key"]: m for c in pr["cards"] for m in c["metrics"]}
    assert metrics["pass_pct_up"]["unit"] == "%" and "/" in metrics["pass_pct_up"]["detail"]
    assert metrics["counterpress_recoveries_p90"]["percentile"] >= 90      # Kanté: élite tras pérdida
    assert pr["team_context"]["ppda"] > 0
    pique = client.get("/api/jugadores", params={"q": "pique"}).json()[0]
    pr = client.get(f"/api/jugadores/{pique['player_id']}/perfil").json()
    assert "Salida de balón" in [c["title"] for c in pr["cards"]]          # central, no lateral
    assert pr["def_height"] > 0


def test_similar_players_are_unique(client):
    pid = client.get("/api/jugadores", params={"q": "koulou"}).json()[0]["player_id"]
    sims = client.get(f"/api/jugadores/{pid}/similares", params={"n": 10}).json()
    ids = [s["player_id"] for s in sims]
    assert len(ids) == len(set(ids)) and pid not in ids
