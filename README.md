# ⚽ Football Analytics — de los datos de eventos a la conclusión

Pipeline de análisis de fútbol en Python que procesa **más de 1.500 partidos** con datos de eventos de StatsBomb (Premier League, LaLiga, Serie A y Ligue 1 15/16) y genera informes de scouting: **radar de percentiles por posición**, **mapa de tiros con xG**, **conclusión automática** y **búsqueda de jugadores similares entre ligas**.

![Informe de ejemplo: Jamie Vardy](docs/img/ejemplo-vardy.png)

## Qué hace

| Módulo | Descripción |
|---|---|
| `data.py` | Descarga StatsBomb Open Data en paralelo, con reintentos y caché opcional |
| `minutes.py` | Reconstruye los minutos jugados (once inicial, cambios y expulsiones) |
| `metrics.py` | 12 métricas por jugador y partido → agregado de temporada y por 90 |
| `percentiles.py` | Percentiles dentro de cada liga y grupo de posición, con mínimo de minutos |
| `similarity.py` | Jugadores similares (similitud del coseno sobre el perfil de percentiles) |
| `insights.py` | Conclusión automática en lenguaje natural |
| `viz/` | Radar de percentiles, mapa de tiros e informe completo (tema oscuro) |

### Métricas

- **Ataque:** goles sin penalti, xG sin penalti, tiros, toques en el área
- **Creación:** pases clave, xA (xG de los tiros que genera el pase), pases progresivos, regates completados
- **Defensa:** presiones, recuperaciones (recuperaciones + intercepciones ganadas), duelos aéreos ganados, bloqueos

> **Pase progresivo:** pase completado que reduce al menos un 25 % la distancia a la portería y termina en el último 60 % del campo (sin contar córners ni saques de banda).

## Instalación

```bash
git clone https://github.com/<tu-usuario>/football-analytics.git
cd football-analytics
python -m venv .venv
# Windows: .venv\Scripts\activate   ·   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

```bash
# 1. Procesar datos (≈2 min para las 4 ligas; guarda Parquet en data/processed/)
python scripts/build_dataset.py --comp all-2015

# 2. Informe de un jugador
python scripts/player_report.py --comp la-liga-2015 --player "Neymar"

# 3. Jugadores similares en todas las ligas procesadas
python scripts/similar_players.py --player "Kanté"
```

Competiciones disponibles: `premier-league-2015`, `la-liga-2015`, `serie-a-2015`, `ligue-1-2015`, `all-2015`, `euro-2024`, `world-cup-2022`, `bundesliga-2023-leverkusen`.

### Ejemplo: jugadores similares a N'Golo Kanté (Leicester 15/16)

| Jugador | Equipo | Liga | Similitud |
|---|---|---|---|
| Jaba Kankava | Stade de Reims | Ligue 1 | 87,3 |
| Idrissa Gueye | Aston Villa | Premier League | 83,2 |
| Asier Illarramendi | Real Sociedad | LaLiga | 82,9 |
| Gabi Fernández | Atlético de Madrid | LaLiga | 82,3 |

## Validación

Los goles sin penalti calculados coinciden con los oficiales de la temporada 15/16: Kane 20, Agüero 20, Vardy 19, Lukaku 17 y Neymar 19.

```bash
pytest -q
```

## Estructura

```
football-analytics/
├── src/football_analytics/   # librería (pipeline, métricas, viz)
├── scripts/                  # CLI: build_dataset, player_report, similar_players
├── tests/                    # tests con eventos sintéticos
├── data/                     # raw/ y processed/ (ignorados en git)
├── reports/                  # informes generados (ignorados en git)
└── docs/img/                 # imágenes del README
```

## Hoja de ruta

- [x] Fase 1: pipeline de eventos, percentiles, radar, mapa de tiros, similares
- [ ] Fase 2: modelo de xG propio con datos 360 (freeze frames) y comparación con StatsBomb
- [ ] Fase 3: API (FastAPI + DuckDB) y web interactiva desplegada
- [ ] Módulos: Leverkusen invicto 23/24, evolución de Messi 2004–2021, rendimiento vs. valor de mercado

## Datos y licencia

Datos de [StatsBomb Open Data](https://github.com/statsbomb/open-data), sujetos a su licencia de uso no comercial. Este proyecto no redistribuye los datos: los descarga al ejecutar el pipeline.
