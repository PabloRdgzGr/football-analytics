# ⚽ Football Analytics — de los datos de eventos a la conclusión

Pipeline de análisis de fútbol en Python que procesa **más de 1.500 partidos** con datos de eventos de StatsBomb (Premier League, LaLiga, Serie A y Ligue 1 15/16) y genera informes de scouting: **radar de percentiles por posición**, **mapa de tiros con xG**, **conclusión automática** y **búsqueda de jugadores similares entre ligas**.

Incluye un **modelo de xG propio** entrenado con 37.488 tiros y la posición de defensores y portero en cada disparo, que **iguala al xG oficial de StatsBomb** en datos de test.

![Web: ficha de jugador](docs/img/web-ficha.png)

## 🚀 La web en 30 segundos

```bash
pip install -r requirements.txt
python run.py          # o F5 en VS Code → "Lanzar la web"
```

Se abre sola en el navegador (`http://127.0.0.1:8000`):

- **Jugadores:** buscador con autocompletado, radar de percentiles interactivo, mapa de tiros (xG propio o de StatsBomb en cada tiro), goles vs. xG acumulados durante la temporada, conclusión automática y jugadores similares de cualquier liga.
- **Ranking:** los mejores por 90 minutos en cualquier métrica, filtrando por liga y posición.
- **Simulador de xG:** colocas un tiro en el campo, ajustas defensores, portero y tipo de asistencia, y el modelo calcula al momento la probabilidad de gol.

La API (FastAPI) tiene documentación interactiva en `http://127.0.0.1:8000/docs`.

![Simulador de xG](docs/img/web-simulador.png)

### Informe estático (PNG)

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
| `xg/` | Modelo de xG propio: variables con freeze frames, entrenamiento, evaluación y gráficos |
| `viz/` | Radar de percentiles, mapa de tiros e informe completo (tema oscuro) |
| `webapp/` | API REST (FastAPI + Pydantic) y web interactiva (HTML/CSS/JS + D3) |

### Métricas

- **Ataque:** goles sin penalti, xG sin penalti, tiros, toques en el área
- **Creación:** pases clave, xA (xG de los tiros que genera el pase), pases progresivos, regates completados
- **Defensa:** presiones, recuperaciones (recuperaciones + intercepciones ganadas), duelos aéreos ganados, bloqueos

> **Pase progresivo:** pase completado que reduce al menos un 25 % la distancia a la portería y termina en el último 60 % del campo (sin contar córners ni saques de banda).

## Modelo de xG propio

El xG (*expected goals*) estima la probabilidad de que un tiro acabe en gol. En lugar de usar solo el valor que da el proveedor, el proyecto entrena su propio modelo.

**Datos:** 37.488 tiros sin penalti de las 4 ligas (9,5 % acaban en gol). El 99 % incluye *freeze frame*: la posición de los jugadores cercanos y del portero en el momento del disparo.

**Variables:**
- **Geometría:** distancia y ángulo con el que se ve la portería entre los postes.
- **Contexto defensivo** (freeze frame): defensores dentro del triángulo balón–postes, defensores a menos de 3 yardas, distancia al defensor más cercano y posición del portero (distancia a portería y al tirador, si está en el cono).
- **Tipo de tiro:** cabezazo, primer toque, mano a mano, portería vacía, tras regate, bajo presión, técnica y tipo de jugada.
- **Asistencia:** pase filtrado, centro, pase atrás (*cutback*), balón parado o sin pase.

**Resultados** (test con el 20 % de los partidos, separados por partido para evitar fugas):

| Modelo | Log loss ↓ | Brier ↓ | ROC AUC ↑ |
|---|---|---|---|
| Base (distancia + ángulo + cabezazo) | 0,268 | 0,076 | 0,781 |
| Regresión logística completa | 0,256 | 0,073 | 0,804 |
| **XGBoost (modelo propio)** | **0,249** | **0,071** | **0,817** |
| xG oficial de StatsBomb (referencia) | 0,250 | 0,071 | 0,818 |

Para comprobar que generaliza, también se entrena con 3 ligas y se evalúa en la cuarta (LaLiga, nunca vista): log loss 0,2555, idéntico al de StatsBomb.

| | |
|---|---|
| ![Mapa de probabilidad de gol](docs/img/xg_mapa.png) | ![Efecto de la defensa](docs/img/xg_efecto_defensa.png) |
| ![Calibración](docs/img/xg_calibracion.png) | ![Importancia de variables](docs/img/xg_importancia.png) |

**Mejores definidores 15/16** (goles sin penalti − xG propio, mínimo 40 tiros; cada tiro lo valora un modelo que no lo vio al entrenar):

| Jugador | Equipo | Tiros | Goles | xG | Diferencia |
|---|---|---|---|---|---|
| Gonzalo Higuaín | Napoli | 179 | 33 | 23,4 | +9,6 |
| Luis Suárez | Barcelona | 134 | 37 | 27,9 | +9,1 |
| Gareth Bale | Real Madrid | 81 | 19 | 10,0 | +9,0 |
| Zlatan Ibrahimović | PSG | 142 | 31 | 22,1 | +8,9 |
| Antoine Griezmann | Atlético de Madrid | 90 | 21 | 13,6 | +7,4 |

```bash
python scripts/train_xg.py   # entrena, evalúa, guarda el modelo en models/ y genera los gráficos
```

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

# 4. Entrenar y evaluar el modelo de xG propio
python scripts/train_xg.py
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
├── scripts/                  # CLI: build_dataset, player_report, similar_players, train_xg
├── models/                   # modelo de xG entrenado (XGBoost)
├── webapp/                   # API (FastAPI) + web (static/: HTML, CSS, JS, D3)
├── run.py                    # lanza la web y abre el navegador
├── tests/                    # tests del pipeline, del modelo y de la API
├── data/                     # raw/ y processed/ (ignorados en git)
├── reports/                  # informes generados (ignorados en git)
└── docs/img/                 # imágenes del README
```

## Hoja de ruta

- [x] Fase 1: pipeline de eventos, percentiles, radar, mapa de tiros, similares
- [x] Fase 2: modelo de xG propio con freeze frames, validado frente al xG de StatsBomb
- [x] Fase 3: API REST (FastAPI) y web interactiva
- [ ] Despliegue público (demo online)
- [ ] Módulos: Leverkusen invicto 23/24, evolución de Messi 2004–2021, rendimiento vs. valor de mercado

## Datos y licencia

Datos de [StatsBomb Open Data](https://github.com/statsbomb/open-data), sujetos a su licencia de uso no comercial. Este proyecto no redistribuye los datos: los descarga al ejecutar el pipeline.
