"""API y web de Football Analytics (FastAPI).

Arranque: python run.py   (o F5 en VS Code → "Lanzar la web")
Documentación interactiva de la API: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import sys
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from football_analytics.percentiles import TEMPLATES  # noqa: E402
from webapp.service import SCOPE_GROUPS, DataService, parse_context  # noqa: E402

STATIC = Path(__file__).parent / "static"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["data"] = DataService()       # carga Parquet + modelo una sola vez
    yield
    state.clear()


app = FastAPI(
    title="Football Analytics API",
    description="Percentiles, tiros, jugadores similares y modelo de xG propio "
                "(StatsBomb Open Data, 4 ligas 15/16).",
    version="0.3.0",
    lifespan=lifespan,
)


def data() -> DataService:
    return state["data"]


# ---------- modelos de entrada (la validación la hace Pydantic) ----------
class ShotIn(BaseModel):
    x: float = Field(108, ge=60, le=120, description="Coordenada StatsBomb (portería en x=120)")
    y: float = Field(40, ge=0, le=80)
    is_header: bool = False
    first_time: bool = False
    one_on_one: bool = False
    defenders_in_cone: int = Field(1, ge=0, le=6, description="Defensores entre balón y portería")
    defenders_close: int = Field(0, ge=0, le=4, description="Defensores a menos de 3 yardas")
    gk_dist_to_goal: float = Field(3.0, ge=0, le=20, description="Cuánto ha salido el portero (yardas)")
    assist_type: Literal["none", "pass", "cross", "through_ball", "cutback", "set_piece"] = "pass"


# ---------- filtros de contexto (comunes a ficha, perfil, mapas, comparador e informe) ----------
class Context:
    """Filtros de la ficha: campo, zona del rival, fase de torneo y con quién se compara."""

    def __init__(self,
                 campo: Literal["local", "visitante"] | None = Query(None, description="Solo partidos de local o de visitante (ligas)"),
                 rival: Literal["alta", "media", "baja", "resto"] | None = Query(
                     None, description="Zona del rival: alta (1.º-6.º), media (7.º-14.º), baja (15.º+); en torneos alta = llegó a cuartos, resto"),
                 fase: Literal["grupos", "eliminatorias"] | None = Query(None, description="Fase de torneo"),
                 ref: Literal["grupo", "liga"] = Query("grupo", description="Comparar con su grupo (4 ligas / torneos) o solo con su liga")):
        self.ctx = parse_context(campo, rival, fase)
        self.reference = "league" if ref == "liga" else "group"


# ---------- endpoints ----------
@app.get("/api/meta", tags=["meta"])
def meta():
    d = data()
    return {"leagues": d.leagues, "groups": d.groups, "metrics": d.metrics(), "min_minutes": 900, "min_minutes_tournaments": 270,
            "scope_groups": SCOPE_GROUPS, "templates": {g: [c for c, _ in t] for g, t in TEMPLATES.items()},
            "version": _asset_version()}


@app.get("/api/roles", tags=["jugadores"])
def roles():
    """Los cuatro roles de la pestaña Jugadores (delantero, medio, defensa, portero)."""
    return data().roles()


@app.get("/api/roles/{rol}/destacados", tags=["jugadores"])
def destacados(rol: str, liga: str | None = None, limit: int = Query(12, ge=1, le=50)):
    """Jugadores de un rol ordenados por la media de los percentiles de su radar."""
    return data().featured(rol, liga, limit)


@app.get("/api/jugadores", tags=["jugadores"])
def buscar(q: str = "", liga: str | None = None, rol: str | None = None, limit: int = Query(12, ge=1, le=50)):
    return data().search(q, liga, limit, rol)


@app.get("/api/jugadores/{player_id}", tags=["jugadores"])
def ficha(player_id: int, c: Context = Depends()):
    out = data().player(player_id, c.ctx, c.reference)
    if out is None:
        raise HTTPException(404, f"No hay ningún jugador {player_id} con minutos suficientes (900 en liga, 270 en torneos)")
    return out


@app.get("/api/jugadores/{player_id}/perfil", tags=["jugadores"])
def perfil(player_id: int, c: Context = Depends()):
    """Métricas en contexto según su rol: tarjetas con valor, percentil y media de su posición."""
    out = data().profile(player_id, c.ctx, c.reference)
    if out is None:
        raise HTTPException(404, f"No hay ningún jugador {player_id}")
    return out


@app.get("/api/jugadores/{player_id}/tiros", tags=["jugadores"])
def tiros(player_id: int, c: Context = Depends()):
    return data().player_shots(player_id, c.ctx)


@app.get("/api/jugadores/{player_id}/similares", tags=["jugadores"])
def similares(player_id: int, n: int = Query(8, ge=1, le=30),
               ambito: Literal["same", "other", "all", "league"] = Query(
                   "same", description="same: mismo tipo de muestra (liga/torneo) · other: el otro tipo · all · league: su competición")):
    """Perfiles parecidos de cualquier liga, con el parecido ajustado por la fiabilidad de cada muestra."""
    return data().similar(player_id, n, ambito)


@app.get("/api/jugadores/{player_id}/competiciones", tags=["jugadores"])
def competiciones(player_id: int):
    """Las competiciones en las que aparece el mismo jugador (p. ej. LaLiga 15/16 y Mundial 2022)."""
    return data().other_competitions(player_id)


def _report_response(player_id: int, kind: str, c: Context) -> Response:
    content = data().report(player_id, kind, c.ctx, c.reference)
    if content is None:
        raise HTTPException(404, "Jugador no encontrado")
    name = unicodedata.normalize("NFKD", data()._row(player_id)["player"]).encode("ascii", "ignore").decode()
    slug = "-".join("".join(c if c.isalnum() else " " for c in name.lower()).split())   # cabecera HTTP: solo ASCII
    media = "application/pdf" if kind == "pdf" else "image/png"
    return Response(content, media_type=media,
                    headers={"Content-Disposition": f'attachment; filename="informe-{slug}.{kind}"'})


@app.get("/api/jugadores/{player_id}/informe.pdf", tags=["jugadores"])
def informe_pdf(player_id: int, c: Context = Depends()):
    """Informe de scouting en PDF (2 páginas A4): resumen y detalle según su posición."""
    return _report_response(player_id, "pdf", c)


@app.get("/api/jugadores/{player_id}/informe.png", tags=["jugadores"])
def informe(player_id: int, c: Context = Depends()):
    """Imagen resumen del informe (radar, gráfico de su posición y conclusión), lista para compartir."""
    return _report_response(player_id, "png", c)


@app.get("/api/jugadores/{player_id}/mapa-calor", tags=["jugadores"])
def mapa_calor(player_id: int, tipo: Literal["touches", "defensive"] = "touches", c: Context = Depends()):
    """Densidad de acciones (rejilla de 2 yardas suavizada; ataque hacia la derecha)."""
    if data()._row(player_id) is None:
        raise HTTPException(404, f"No hay ningún jugador {player_id} con minutos suficientes (900 en liga, 270 en torneos)")
    return data().heatmap(player_id, tipo, c.ctx)


@app.get("/api/jugadores/{player_id}/progresivos", tags=["jugadores"])
def progresivos(player_id: int, tipo: Literal["pass", "carry"] = "pass", c: Context = Depends()):
    """Pases o conducciones progresivas con origen y destino."""
    if data()._row(player_id) is None:
        raise HTTPException(404, f"No hay ningún jugador {player_id}")
    return data().progressive_actions(player_id, tipo, c.ctx)


@app.get("/api/comparar", tags=["jugadores"])
def comparar(a: int, b: int, c: Context = Depends()):
    """Compara dos jugadores (de cualquier liga) con las métricas de la posición del primero, en el mismo contexto."""
    out = data().compare(a, b, c.ctx, c.reference)
    if out is None:
        raise HTTPException(404, "Alguno de los dos jugadores no existe o no tiene minutos suficientes")
    return out


@app.get("/api/scouting/plantillas", tags=["scouting"])
def plantillas():
    """Búsquedas típicas (lateral ofensivo, pivote recuperador...) para empezar."""
    return data().scouting_presets()


@app.get("/api/scouting", tags=["scouting"])
def scouting(pos: str = Query("", description="Grupos de posición separados por comas (Laterales,Centrales) o un rol (defensa)"),
             c: list[str] = Query([], description="Criterios métrica:percentil_mínimo, p. ej. crosses_p90:80 (se pueden repetir)"),
             min_minutos: int = Query(0, ge=0, le=4000), liga: str | None = None,
             limit: int = Query(50, ge=1, le=200), ctx: Context = Depends()):
    """Buscador de perfiles: jugadores que cumplen TODOS los criterios a la vez, y los que se quedan cerca."""
    from football_analytics.profiles import ROLES
    from football_analytics.scouting import parse_criteria
    groups = []
    for part in [p.strip() for p in pos.split(",") if p.strip()]:
        groups += ROLES[part]["groups"] if part in ROLES else [part]
    return data().scout(groups, parse_criteria(c), min_minutos, liga, ctx.ctx, ctx.reference, limit)


@app.get("/api/equipos", tags=["equipos"])
def equipos():
    return data().teams_list()


@app.get("/api/clasificacion", tags=["equipos"])
def clasificacion(liga: str):
    """Clasificación real junto a xG, xG en contra y puntos esperados (xPts)."""
    if liga not in data().leagues:
        raise HTTPException(404, f"Liga desconocida: {liga}")
    return data().league_table(liga)


@app.get("/api/equipo", tags=["equipos"])
def equipo(nombre: str, liga: str):
    """Estilo de juego, partidos, plantilla y percentiles frente a la liga."""
    out = data().team(nombre, liga)
    if out is None:
        raise HTTPException(404, f"No encuentro a '{nombre}' en {liga}")
    return out


@app.get("/api/partidos/{match_id}", tags=["partidos"])
def partido(match_id: int):
    """Resultado, xG, probabilidades, tiros y redes de pases de un partido."""
    out = data().match(match_id)
    if out is None:
        raise HTTPException(404, f"No existe el partido {match_id}")
    return out


@app.get("/api/ranking", tags=["ranking"])
def ranking(metrica: str = "goals_p90", liga: str | None = None, grupo: str | None = None,
            limit: int = Query(25, ge=1, le=100)):
    """Mejores jugadores en una métrica (en las de "menos es mejor", los que menos)."""
    keys = {m["key"] for m in data().metrics()}
    if metrica not in keys:
        raise HTTPException(400, f"'metrica' debe ser una de: {', '.join(sorted(keys))}")
    return data().ranking(metrica, liga, grupo, limit)


@app.post("/api/xg", tags=["modelo xG"])
def xg(shot: ShotIn):
    """Probabilidad de gol de un tiro según el modelo propio (XGBoost)."""
    return data().predict_shot(shot.model_dump())


# ---------- web ----------
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _asset_version() -> str:
    """Huella de los archivos de la web: cambia en cuanto se edita cualquiera de ellos."""
    return str(int(max((STATIC / f).stat().st_mtime for f in ("app.js", "styles.css", "index.html"))))


NO_CACHE = {"Cache-Control": "no-cache, must-revalidate"}


@app.get("/", include_in_schema=False)
def index():
    # Se añade ?v=<versión> a CSS y JS para que el navegador nunca mezcle archivos
    # de versiones distintas (la causa de "la web sale vacía tras actualizar").
    v = _asset_version()
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    html = html.replace("/static/styles.css", f"/static/styles.css?v={v}")
    html = html.replace("/static/app.js", f"/static/app.js?v={v}")
    html = html.replace("<head>", f'<head>\n  <meta name="app-version" content="{v}">', 1)
    return HTMLResponse(html, headers=NO_CACHE)
