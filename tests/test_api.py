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


# ---------------------------------------------------------------- filtros de contexto
def _pid(client, q, liga=None):
    params = {"q": q} | ({"liga": liga} if liga else {})
    return client.get("/api/jugadores", params=params).json()[0]["player_id"]


def test_context_home_away_split_adds_up(client):
    pid = _pid(client, "vardy")
    season = client.get(f"/api/jugadores/{pid}").json()
    home = client.get(f"/api/jugadores/{pid}", params={"campo": "local"}).json()
    away = client.get(f"/api/jugadores/{pid}", params={"campo": "visitante"}).json()
    assert abs(home["minutes"] + away["minutes"] - season["minutes"]) <= 1
    assert home["matches"] + away["matches"] == season["matches"]
    assert home["kpis"][0]["value"] + away["kpis"][0]["value"] == season["kpis"][0]["value"]   # goles
    assert away["context"]["active"] and away["context"]["label"] == "de visitante"
    assert away["context"]["min_minutes"] < season["min_minutes"]          # mínimo proporcional
    assert not season["context"]["active"]
    shots = client.get(f"/api/jugadores/{pid}/tiros", params={"campo": "visitante"}).json()
    assert len(shots) == away["kpis"][2]["value"]                           # mapa de tiros filtrado
    heat_all = client.get(f"/api/jugadores/{pid}/mapa-calor").json()["total"]
    heat_away = client.get(f"/api/jugadores/{pid}/mapa-calor", params={"campo": "visitante"}).json()["total"]
    assert 0 < heat_away < heat_all                                         # mapa de calor filtrado


def test_context_without_effect_is_identical(client):
    # un filtro de torneo en un jugador de liga no cambia nada: mismos números y percentiles
    pid = _pid(client, "messi", "LaLiga 15/16")
    a = client.get(f"/api/jugadores/{pid}").json()
    b = client.get(f"/api/jugadores/{pid}", params={"fase": "grupos"}).json()
    assert [m["percentile"] for m in a["percentiles"]] == [m["percentile"] for m in b["percentiles"]]
    assert a["minutes"] == b["minutes"]


def test_context_rival_tier_and_small_groups(client):
    pid = _pid(client, "kante")
    top = client.get(f"/api/jugadores/{pid}/perfil", params={"rival": "alta"}).json()
    assert top["context"]["label"] == "contra la zona alta" and top["context"]["eligible"]
    assert all("season_value" in m for c in top["cards"] for m in c["metrics"])
    # Messi en eliminatorias contra cuartofinalistas: grupo de comparación demasiado pequeño
    wc = _pid(client, "messi", "Mundial 2022")
    r = client.get(f"/api/jugadores/{wc}", params={"fase": "eliminatorias", "rival": "alta"}).json()
    assert not r["context"]["eligible"] and r["context"]["reason"] == "pool"
    assert all(m["percentile"] is None for m in r["percentiles"]) and r["minutes"] > 0
    assert client.get(f"/api/jugadores/{wc}", params={"campo": "otro"}).status_code == 422


def test_reference_league_only(client):
    pid = _pid(client, "vardy")
    grp = client.get(f"/api/jugadores/{pid}").json()
    lg = client.get(f"/api/jugadores/{pid}", params={"ref": "liga"}).json()
    assert grp["reference"] == "4 grandes ligas 15/16" and lg["reference"] == "Premier League 15/16"
    assert lg["pool_size"] < grp["pool_size"]


def test_compare_cross_league_with_context(client):
    a, b = _pid(client, "messi", "LaLiga 15/16"), _pid(client, "kane")
    r = client.get("/api/comparar", params={"a": a, "b": b, "rival": "alta"}).json()
    assert r["a"]["competition"] != r["b"]["competition"]                  # ligas distintas
    assert r["context"]["label"] == "contra la zona alta" and r["similarity"] is not None
    full = client.get("/api/comparar", params={"a": a, "b": b}).json()
    assert r["a"]["minutes"] < full["a"]["minutes"]
    wc = _pid(client, "messi", "Mundial 2022")
    assert "Muestras muy distintas" in client.get("/api/comparar", params={"a": a, "b": wc}).json()["warning"]


def test_similar_players_reliability(client):
    pid = _pid(client, "messi", "LaLiga 15/16")
    same = client.get(f"/api/jugadores/{pid}/similares", params={"n": 10}).json()
    assert same and all(s["competition"].endswith("15/16") for s in same)    # liga con liga por defecto
    other = client.get(f"/api/jugadores/{pid}/similares", params={"n": 10, "ambito": "other"}).json()
    assert other and all(not s["competition"].endswith("15/16") and s["minutes"] >= 450 for s in other)
    assert all(s["similarity"] < s["similarity_raw"] and s["reliability"] == "baja" for s in other)


def test_competition_scope_for_lists(client):
    feat = client.get("/api/roles/defensa/destacados", params={"liga": "ligas", "limit": 30}).json()
    assert all(f["competition"].endswith("15/16") for f in feat)
    rk = client.get("/api/ranking", params={"metrica": "goals_p90", "liga": "selecciones"}).json()
    assert rk and all(not r["competition"].endswith("15/16") for r in rk)
    # el buscador sigue encontrando a cualquiera, con la competición elegida primero
    hits = client.get("/api/jugadores", params={"q": "messi", "liga": "Mundial 2022"}).json()
    assert hits[0]["competition"] == "Mundial 2022" and len({h["competition"] for h in hits}) == 3
    comps = client.get(f"/api/jugadores/{hits[0]['player_id']}/competiciones").json()
    assert {c["competition"] for c in comps} == {"LaLiga 15/16", "Mundial 2022", "Copa América 2024"}


def test_marseille_is_one_team(client):
    teams = [t for t in client.get("/api/equipos").json() if t["competition"] == "Ligue 1 15/16"]
    names = {t["team"] for t in teams}
    assert "Marseille" not in names and "Olympique de Marseille" in names and len(names) == 20


# ---------------------------------------------------------------- buscador de perfiles
def test_scouting_presets_are_valid(client):
    presets = client.get("/api/scouting/plantillas").json()
    assert len(presets) >= 10
    for p in presets:
        r = client.get("/api/scouting", params={"pos": ",".join(p["groups"]), "liga": "ligas", "min_minutos": 900,
                                                "c": [f"{c['key']}:{c['min']}" for c in p["criteria"]]}).json()
        assert r["total"] >= 3, p["key"]                                  # cada plantilla encuentra gente
        for x in r["results"]:
            assert x["position_group"] in p["groups"] and x["minutes"] >= 900
            assert all(c["ok"] and c["percentile"] >= c["min"] for c in x["criteria"])


def test_scouting_known_profiles_and_near(client):
    r = client.get("/api/scouting", params={"pos": "Centrales", "liga": "ligas", "min_minutos": 900,
                                            "c": ["pass_pct:75", "pass_pct_up:75", "progressive_passes_p90:70",
                                                  "long_passes_p90:60"]}).json()
    names = " ".join(x["player"] for x in r["results"][:6])
    assert "Mascherano" in names and "Bonucci" in names
    scores = [x["score"] for x in r["results"]]
    assert scores == sorted(scores, reverse=True)
    assert r["near"] and all(sum(not c["ok"] for c in x["criteria"]) == 1 for x in r["near"])
    # rol en lugar de grupos, y criterios desconocidos ignorados
    r2 = client.get("/api/scouting", params={"pos": "defensa", "c": ["no_existe:50", "aerial_pct:90"]}).json()
    assert {x["position_group"] for x in r2["results"]} <= {"Centrales", "Laterales"}
    assert all(len(x["criteria"]) == 1 for x in r2["results"])


def test_scouting_respects_scope_and_context(client):
    base = {"pos": "Delanteros", "c": ["npxg_p90:70"]}
    laliga = client.get("/api/scouting", params=base | {"liga": "LaLiga 15/16"}).json()
    assert laliga["results"] and all(x["competition"] == "LaLiga 15/16" for x in laliga["results"])
    away = client.get("/api/scouting", params=base | {"liga": "ligas", "campo": "visitante"}).json()
    full = client.get("/api/scouting", params=base | {"liga": "ligas"}).json()
    assert away["context"]["label"] == "de visitante" and away["searched"] <= full["searched"]


def test_copa_america_2024(client):
    meta = client.get("/api/meta").json()
    assert "Copa América 2024" in meta["leagues"]
    hits = client.get("/api/jugadores", params={"q": "messi", "liga": "Copa América 2024"}).json()
    copa, liga = hits[0], next(h for h in hits if h["competition"] == "LaLiga 15/16")
    assert copa["competition"] == "Copa América 2024"
    # ids estables: añadir la Copa no cambia los de antes (LaLiga = índice 1, Copa = índice 6)
    assert liga["player_id"] % 10 == 1 and copa["player_id"] % 10 == 6
    # se compara con los demás torneos de selecciones
    ranking = client.get("/api/ranking", params={"metrica": "goals_p90", "liga": "selecciones", "limit": 100}).json()
    assert {"Euro 2024", "Mundial 2022", "Copa América 2024"} <= {r["competition"] for r in ranking}
    teams = [t for t in client.get("/api/equipos").json() if t["competition"] == "Copa América 2024"]
    assert len(teams) == 16
