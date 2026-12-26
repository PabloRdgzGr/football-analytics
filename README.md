# ⚽ Football Analytics — de los datos de eventos a la conclusión

Pipeline de análisis de fútbol en Python que procesa **más de 1.600 partidos** con datos de eventos de StatsBomb (Premier League, LaLiga, Serie A y Ligue 1 15/16, Euro 2024, Mundial 2022 y Copa América 2024) y genera informes de scouting: **radar de percentiles por posición**, **mapa de tiros con xG**, **conclusión automática** y **búsqueda de jugadores similares entre ligas**.

Incluye un **modelo de xG propio** (XGBoost con restricciones monótonas) entrenado con 37.488 tiros y la posición de defensores y portero en cada disparo, que **iguala al xG oficial de StatsBomb** en datos de test.

![Web: ficha de jugador](docs/img/web-ficha.png)

## 🚀 La web en 30 segundos

```bash
pip install -r requirements.txt
python run.py          # o F5 en VS Code → "Lanzar la web"
```

Se abre sola en el navegador (`http://127.0.0.1:8000`):

- **Jugadores:** primero se elige posición (**Delantero, Medio, Defensa o Portero**) y cada una tiene su buscador, sus perfiles más completos y **métricas en contexto** (presiones que recuperan, recuperación tras pérdida, pase bajo presión, duelos, altura defensiva, calidad de remate…); en la ficha, **radar de percentiles adaptado a cada posición**, **mapas de calor** (toques y acciones defensivas) y flechas de pases y conducciones progresivas, mapa de tiros (xG propio o de StatsBomb en cada tiro), goles vs. xG acumulados durante la temporada, conclusión automática y jugadores similares de cualquier liga.
- **Equipos:** clasificación real frente a la **esperada (xPts)**, ficha de cada equipo con su **estilo de juego** (posesión, PPDA, field tilt, verticalidad, altura defensiva), por dónde ataca, evolución del xG partido a partido, partidos y plantilla.
- **Partidos:** marcador con probabilidades de victoria según las ocasiones, **carrera de xG** minuto a minuto, mapa de tiros de los dos equipos, estadísticas comparadas y **redes de pases**.
- **Comparador:** dos jugadores cara a cara, con los radares superpuestos, quién gana cada métrica y un índice de parecido de perfil (por ejemplo, Kanté e Idrissa Gueye salen con un 81 de parecido, y Busquets y Kroos con un 73).
- **Scouting:** buscador de perfiles por condiciones (percentil mínimo en varias métricas a la vez), con plantillas de búsqueda.
- **Ranking:** los mejores por 90 minutos en cualquier métrica, filtrando por liga y posición.
- **Simulador de xG:** colocas un tiro en el campo, ajustas defensores, portero y tipo de asistencia, y el modelo calcula al momento la probabilidad de gol **y explica por qué** (valores SHAP: cuánto suma o resta cada variable respecto al tiro medio).

Desde la ficha de cualquier jugador se puede **descargar su informe de scouting en PDF** (2 páginas A4) o una **imagen resumen** para compartir (ver más abajo). La web está adaptada a **móvil**.

**Competiciones:** Premier League, LaLiga, Serie A y Ligue 1 2015/16 (mínimo 900 minutos), y **Euro 2024, Mundial 2022 y Copa América 2024** (mínimo 270 minutos, tres partidos completos). Un jugador que aparece en varias (Messi en LaLiga 15/16, el Mundial 2022 y la Copa América 2024) tiene una ficha para cada una. Las tandas de penaltis no cuentan como parte del partido.

La API (FastAPI) tiene documentación interactiva en `http://127.0.0.1:8000/docs`.

![Simulador de xG](docs/img/web-simulador.png)

### Comparador

![Comparador: Vardy vs. Suárez](docs/img/web-comparador.png)

### Equipos y partidos

**¿Mereció Leicester ganar la Premier?** Con la calidad de sus ocasiones, sus puntos esperados eran 67,6 (4º), frente a los 81 reales. El mejor equipo por juego fue el Arsenal (76,7 xPts). En LaLiga, Real Madrid y Atlético sumaron 13 y 15 puntos más de lo esperado, y el Atlético de Simeone fue la mejor defensa por xG en contra (0,68 por partido).

| | |
|---|---|
| ![Clasificación real vs. esperada](docs/img/web-clasificacion.png) | ![Ficha de equipo](docs/img/web-equipo.png) |

![Ficha de partido: carrera de xG, tiros, estadísticas y redes de pases](docs/img/web-partido.png)

> **xPts:** cada tiro se trata como un ensayo con probabilidad = su xG. La distribución exacta de goles de cada equipo (Poisson-binomial, por convolución) da la probabilidad de victoria, empate y derrota, y de ahí los puntos esperados. **PPDA:** pases que permite el rival en su salida (su 60 % del campo) por cada acción defensiva propia en esa zona; cuanto más bajo, más presión. **Field tilt:** % de los pases en el último tercio que son del equipo. **Red de pases:** posición media de cada titular y pases completados entre ellos hasta el primer cambio.

### Informe estático (PNG)

![Informe de ejemplo: Jamie Vardy](docs/img/ejemplo-vardy.png)

## Qué hace

| Módulo | Descripción |
|---|---|
| `data.py` | Descarga StatsBomb Open Data en paralelo, con reintentos y caché opcional |
| `minutes.py` | Reconstruye los minutos jugados (once inicial, cambios y expulsiones) |
| `metrics.py` | 28 métricas por jugador y partido, rejillas de mapas de calor y acciones progresivas |
| `percentiles.py` | Plantillas de radar por posición y percentiles por grupo de referencia y posición, con ajuste por fiabilidad (empirical Bayes) y percentil de Hazen |
| `similarity.py` | Jugadores similares (similitud del coseno sobre el perfil de percentiles) |
| `insights.py` | Conclusión automática en lenguaje natural |
| `goalkeepers.py` | xG a puerta (con la colocación del tiro): goles evitados de los porteros y calidad de remate de los tiradores |
| `profiles.py` | Los 4 roles de la pestaña Jugadores y las tarjetas de métricas en contexto de cada uno |
| `teams.py` | Estilo de juego por partido (posesión, PPDA, field tilt…), redes de pases y puntos esperados (xPts) |
| `xg/` | Modelo de xG propio: variables con freeze frames, entrenamiento, evaluación y gráficos |
| `viz/` | Radar de percentiles, mapa de tiros e informe de scouting en PDF y PNG (tema oscuro) |
| `webapp/` | API REST (FastAPI + Pydantic) y web interactiva (HTML/CSS/JS + D3) |

### Un radar para cada posición

A un central no se le mide por sus goles. Cada grupo de posición tiene su propia plantilla de 12 métricas, y los percentiles se calculan solo frente a jugadores de su misma posición (mínimo 900 minutos en liga y 270 en torneos):

| Posición | Métricas |
|---|---|
| **Delanteros, extremos y mediapuntas** | goles y xG sin penalti, tiros, toques en el área · pases clave, xA, pases progresivos, regates · presiones, presión alta, recuperaciones, duelos aéreos |
| **Centrocampistas** | pases clave, xA, regates · % de pase, pases progresivos, pases al último tercio, conducciones progresivas, pérdidas ↓ · entradas, intercepciones, recuperaciones, presiones |
| **Laterales** | centros, pases al área, xA, regates · % de pase, pases progresivos, conducciones progresivas · entradas, intercepciones, presiones, duelos aéreos, veces regateado ↓ |
| **Centrales** | % de pase, pases progresivos, pases largos, conducciones progresivas · duelos aéreos y % ganados, entradas, intercepciones, despejes, bloqueos, recuperaciones, veces regateado ↓ |

| **Porteros** | goles evitados, % de paradas, paradas · salidas a centros, salidas de líbero · % de pase, pases largos, pases progresivos |

↓ = menos es mejor (el percentil se invierte).

**Cómo se calculan los percentiles.** Un percentil "ingenuo" (posición en el ranking / n) le da un 100 al mejor de cada grupo, así que con 42 grupos y 12 métricas salían casi 500 "100", y en un grupo de 14 mediapuntas de la Euro el 100 apenas significaba nada. Ahora se hace en tres pasos:

1. **Grupos de referencia grandes:** las 4 ligas 15/16 se comparan juntas (como el "Big 5" de FBref) y los tres torneos de selecciones entre sí. Un central se mide contra 257 centrales, no contra 62.
2. **Ajuste por fiabilidad (empirical Bayes):** antes de ordenar, cada valor se acerca a la media del grupo en proporción a su ruido: `ajustado = media + w·(valor − media)`, con `w = τ² / (τ² + ruido)`. El ruido sale del tamaño de la muestra (Poisson para recuentos por 90, binomial para porcentajes con sus intentos, ~0,2 por tiro a puerta en goles evitados) y τ², la varianza real entre jugadores, se estima en el propio grupo por el método de momentos. Con 2.500 minutos casi no cambia nada; con 300, un buen partido suelto ya no da un top 1 %. Mbappé (4,1 regates/90 en 654 min en el Mundial) queda por delante de Doku (4,4 en 324 min).
3. **Percentil de Hazen:** `(rango − 0,5) / n`, truncado. El máximo es 99 ("mejor que el 99 %"), nunca 100.

Resultado: los valores ≥99 pasan del 2,7 % al 1,1 % (el 1 % teórico) y no queda ningún 100. Los valores que se muestran son los reales; el ajuste solo se usa para ordenar.

**Ajuste por posesión.** Un defensa del Barça (68 % de posesión) defiende muchos menos minutos que uno de un equipo que no tiene el balón, así que sus entradas o intercepciones "en bruto" le penalizan. Las acciones defensivas de cada partido (entradas, intercepciones, recuperaciones, presiones, despejes y bloqueos) se reescalan como si el rival hubiera tenido el balón el 50 % del tiempo (`× 50 / posesión del rival`, acotado entre 0,6 y 1,6). Con el ajuste, Busquets pasa de 2,15 a 3,21 entradas por 90 (percentil 97), y Kanté, cuyo Leicester apenas tenía el balón, baja de 2,89 a 2,54. En la web van marcadas con *.

### Buscador de perfiles (Scouting)

La pestaña **Scouting** busca jugadores que cumplan **varias condiciones a la vez**, como trabaja un departamento de scouting: *"laterales con percentil ≥80 en centros y ≥70 en duelos en el suelo, con al menos 1.500 minutos"*.

- Cada condición es un **percentil mínimo** frente a su posición, así que vale para cualquier liga. En las métricas donde menos es mejor (pérdidas, veces regateado) el percentil ya está invertido: "≥70" siempre significa "mejor que el 70 %".
- **12 plantillas** para empezar: lateral ofensivo o defensivo, central con salida de balón o dominante, pivote recuperador, medio organizador, box to box, extremo desequilibrante, mediapunta creativo, delantero de área, delantero que presiona y portero líbero. Por ejemplo, *Central con salida de balón* en las 4 ligas devuelve a Mascherano, Thiago Silva, Bonucci y Piqué; *Medio organizador*, a Kroos, De Rossi y Jorginho.
- Respeta el **selector de competición** y los **filtros de contexto**: puedes buscar, por ejemplo, laterales ofensivos solo en sus partidos de visitante.
- Los resultados se ordenan por la media de sus percentiles en las condiciones, con la fiabilidad de cada muestra. Debajo salen los que **se quedan cerca** (fallan una sola condición por 10 puntos o menos).
- Toda la búsqueda queda en el enlace (`#/scouting?pos=Laterales&c=crosses_p90:80&c=ground_duel_pct:70&min=1500`), así que se puede guardar o compartir.

### Filtros por competición y contexto

Dos tipos de filtro, pensados para no estropear lo que ya funciona entre ligas:

- **Competición (arriba a la derecha):** decide qué **listas** se ven: destacados de cada posición, ranking y clasificaciones. Las ligas y los torneos de selecciones nunca se mezclan en una lista (se puede elegir una liga, las 4 juntas, un torneo o los dos juntos). El buscador sigue encontrando a cualquiera, con la competición elegida primero.
- **Contexto (en la ficha y en el comparador):** aísla el rendimiento de un jugador por **campo** (local / visitante), **zona del rival** según la clasificación real (1.º-6.º, 7.º-14.º, 15.º en adelante) y, en torneos, **fase** (grupos / eliminatorias) y rival que llegó a cuartos. Se recalculan los números clave, el radar, las métricas en contexto, el mapa de tiros, los mapas de calor, las flechas y el informe PDF. En el comparador, el mismo filtro se aplica a los dos ("Messi vs. Neymar, solo contra la zona alta").

Para que los filtros no engañen:

- El percentil en un contexto se calcula **frente a otros jugadores en ese mismo contexto** (casi todo el mundo rinde peor fuera de casa), con el mismo ajuste por fiabilidad.
- El mínimo de minutos baja en proporción a la parte de la temporada que entra en el filtro (900 → 450 de visitante), y siempre se ve cuántos minutos y partidos entran.
- Si el grupo de comparación queda por debajo de 20 jugadores, o el jugador no llega al mínimo, se enseñan sus valores pero **no se inventa un percentil**.
- Cada métrica muestra su diferencia con la temporada completa (▲▼).
- "Comparar con: las 4 ligas / su liga" cambia el grupo de referencia de los percentiles.
- Sin filtros, todo da exactamente lo mismo que antes (hay tests que lo comprueban).

**Jugadores similares fiables.** Un perfil de 5 partidos de un Mundial tiene mucho más ruido que uno de 35 de liga, así que por defecto los similares salen del mismo tipo de muestra (liga con liga), con los de selecciones en una pestaña aparte. Para salir hace falta un mínimo de 450 minutos en torneos, y el % de parecido se multiplica por la fiabilidad de la muestra, `m / (m + 300)` relativa a una temporada completa. Cada similar muestra sus minutos y una etiqueta de fiabilidad (alta, media o baja). El comparador deja comparar a cualquiera con cualquiera y avisa cuando las muestras son muy distintas.

### Informe de scouting (PDF)

El botón **Informe PDF** de la ficha genera un informe de **2 páginas en A4 horizontal**, con el mismo formato que usan los departamentos de scouting:

- **Página 1 · Resumen:** cabecera con equipo, competición, posición y minutos; números clave; radar de percentiles; **puntos fuertes y margen de mejora** (sus 3 mejores y 3 peores métricas en contexto, con valor, media de su posición y percentil); una **conclusión** escrita a partir de esos datos; y los **5 jugadores más parecidos** de cualquier liga o torneo.
- **Página 2 · Detalle según su posición:** todas las tarjetas de métricas en contexto y **dos gráficos propios de su rol**: mapa de tiros y goles vs. xG acumulados (delanteros), mapa de calor y pases y conducciones progresivas (medios), acciones defensivas con su altura media y aporte con balón (defensas) y, en porteros, **dónde iban los tiros que recibió** (la portería vista desde el tirador, paradas frente a goles) y desde dónde le tiraron. Al pie: el contexto de su equipo (PPDA, posesión) y la metodología.

El botón **Imagen** descarga un resumen 16:9 (radar, el gráfico principal de su posición, números clave y conclusión) pensado para compartir. Los dos salen de los mismos datos que la web, así que siempre cuentan lo mismo.

### Jugadores por posición: métricas en contexto

La pestaña **Jugadores** empieza eligiendo una posición: **Delantero, Medio, Defensa o Portero**. Cada una tiene su buscador, sus perfiles más completos y una página de jugador con su radar y unas **tarjetas temáticas** que responden a una pregunta concreta. Cada métrica muestra su valor (por 90 y ajustada por posesión en lo defensivo), su percentil frente a su posición, la media del grupo y, en los porcentajes, el detalle (p. ej. 280/327).

| Rol | Tarjetas |
|---|---|
| **Delantero** | Finalización (goles − xG) · Calidad del tiro (xG por tiro, % a puerta, **calidad de remate = xGOT − xG**) · Presencia en el área · Creación y regate · Presión alta |
| **Medio** | Progresión · **Bajo presión** (% de pase con y sin presión, pérdidas en campo propio) · Creación · Sin balón · Presión y tras pérdida |
| **Defensa** | Duelos (aéreos y **en el suelo**) · Lectura del juego · **Recuperación tras pérdida** · Presión (con el **PPDA de su equipo** como contexto) · **Altura defensiva** · Salida de balón (centrales) o Aporte ofensivo (laterales) |
| **Portero** | Paradas (goles evitados) · Salidas · Juego con el pie |

Las métricas nuevas salen de los eventos de StatsBomb:

- **Presiones que recuperan:** su equipo vuelve a tener el balón controlado en los 5 segundos siguientes a la presión (21,6 % de media). Se mira acción a acción, no la "posesión" de StatsBomb, que solo cambia cuando el rival se asienta con el balón y dejaba fuera la mitad de los casos.
- **Recuperación tras pérdida:** entrada, intercepción o recuperación en los 5 segundos después de que su equipo pierda el balón. Kanté sale en el percentil 99.
- **Pase bajo presión:** StatsBomb marca cada acción hecha con un rival encima. Busquets: 85,6 % bajo presión (percentil 96).
- **Duelos defensivos en el suelo:** entradas ganadas / (entradas intentadas + veces regateado).
- **Altura defensiva:** altura media de sus acciones defensivas con balón. Es una métrica de estilo (no es mejor ni peor) y se dibuja sobre un campo junto a la media de su posición.

**Porteros: goles evitados.** Un segundo modelo, de **xG a puerta (xGOT)**, estima la probabilidad de gol de cada tiro que va entre los tres palos, sabiendo además **a qué punto de la portería va** (lado y altura del balón al cruzar la línea): un tiro pegado al palo vale más que uno al centro. Con 12.394 tiros a puerta, el log loss baja a 0,411, frente a 0,472 sin la colocación y 0,606 sin modelo. *Goles evitados = goles que debería haber encajado según ese modelo − goles encajados.* Handanović (+10,4), Keylor Navas (+7,3), Schmeichel (+7,0) y Oblak (+5,0, con un 83 % de paradas) salen entre los mejores de 2015/16. La conclusión automática también cambia: en atacantes habla de definición frente al xG; en defensas y mediocentros, de sus dos puntos fuertes y su margen de mejora.

![Ficha de un central: Virgil van Dijk](docs/img/web-defensa.png)

> **Pase progresivo:** pase completado que reduce al menos un 25 % la distancia a la portería y termina en el último 60 % del campo (sin contar córners ni saques de banda). **Conducción progresiva:** acerca el balón al menos 10 yardas a portería y termina en el último 60 % del campo.
>
> **Mapas de calor:** posición de cada evento en una rejilla de 2 × 2 yardas, suavizada con un filtro gaussiano (`scipy.ndimage.gaussian_filter`, σ = 4 yardas) y dibujada con curvas de nivel (`d3.contours`). Se excluyen los saques de centro, que crearían un falso foco en el círculo central. La vista *Zonas de juego* reparte las acciones en 30 zonas (6 alturas × 5 carriles). Son datos de eventos, no de *tracking*: muestran dónde interviene el jugador, no por dónde corre sin balón.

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
| Regresión logística completa | 0,254 | 0,072 | 0,808 |
| **XGBoost con restricciones monótonas (modelo propio)** | **0,250** | **0,071** | **0,816** |
| xG oficial de StatsBomb (referencia) | 0,250 | 0,071 | 0,818 |

Para comprobar que generaliza, también se entrena con 3 ligas y se evalúa en la cuarta (LaLiga, nunca vista): log loss 0,256, prácticamente igual que el de StatsBomb (0,256).

**La prueba de fuego: otra época y selecciones nacionales.** Entrenado solo con las ligas 2015/16 y evaluado en la **Euro 2024 y el Mundial 2022** (2.734 tiros nunca vistos, 7-8 años después), el modelo propio **supera al xG oficial de StatsBomb**: log loss 0,2463 frente a 0,2468 y ROC AUC 0,806 frente a 0,804.

**Un modelo preciso no basta: tiene que ser lógico.** Al probar el simulador se vio que la primera versión de XGBoost, aunque acertaba igual de bien, a veces *bajaba* el xG al acercarse a portería: los árboles aprenden "escalones" donde hay pocos datos. Se corrigió así:

- **Restricciones monótonas:** más distancia, más defensores en el cono o pegados al tirador, un cabezazo o tirar bajo presión **nunca** suben el xG; más ángulo, un mano a mano o la portería vacía **nunca** lo bajan. Al portero se le deja libre a propósito, porque salir puede achicar o dejarle batido.
- **Variables sin redundancia:** la distancia portero–tirador (casi idéntica a distancia − salida del portero) se sustituye por una señal clara: *portero encima del tirador* (≤ 3 yardas).
- **Un fallo de datos corregido:** cuando el portero no aparece en el *freeze frame* se guardaba como "distancia 0", y el modelo lo confundía con "portero bajo palos" (en esos tiros se marcaba el 34 %). Ahora es una variable propia, *portero no visible*.

**Explicabilidad:** el simulador descompone cada predicción con los **valores SHAP exactos** de XGBoost (`pred_contribs`). Se calculan en log-odds y se pasan a "puntos de xG" sumándolos en orden de importancia sobre la sigmoide, así que las aportaciones suman exactamente el xG final (lo comprueba un test).

El resultado es igual de preciso y además coherente. Los tests lo comprueban: acercarse por el centro nunca empeora el tiro y añadir defensores nunca lo mejora.

| | |
|---|---|
| ![Mapa de probabilidad de gol](docs/img/xg_mapa.png) | ![Efecto de la defensa](docs/img/xg_efecto_defensa.png) |
| ![Calibración](docs/img/xg_calibracion.png) | ![Importancia de variables](docs/img/xg_importancia.png) |

**Mejores definidores 15/16** (goles sin penalti − xG propio, mínimo 40 tiros; cada tiro lo valora un modelo que no lo vio al entrenar):

| Jugador | Equipo | Tiros | Goles | xG | Diferencia |
|---|---|---|---|---|---|
| Gonzalo Higuaín | Napoli | 179 | 33 | 23,3 | +9,7 |
| Zlatan Ibrahimović | Paris Saint-Germain | 142 | 31 | 21,5 | +9,5 |
| Luis Suárez | Barcelona | 134 | 37 | 28,2 | +8,8 |
| Gareth Bale | Real Madrid | 81 | 19 | 10,2 | +8,8 |
| Antoine Griezmann | Atlético Madrid | 90 | 21 | 14,4 | +6,6 |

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
# 1. Procesar datos (las 4 ligas + Euro 2024 + Mundial 2022 + Copa América 2024; guarda Parquet en data/processed/)
python scripts/build_dataset.py --comp all

# 2. Informe de scouting de un jugador (PDF de 2 páginas + imagen resumen en reports/)
python scripts/player_report.py --player "Neymar"
python scripts/player_report.py --player "Messi" --comp "Mundial 2022"

# 3. Jugadores similares en todas las ligas procesadas
python scripts/similar_players.py --player "Kanté"

# 4. Entrenar y evaluar el modelo de xG propio
python scripts/train_xg.py
```

Competiciones disponibles: `premier-league-2015`, `la-liga-2015`, `serie-a-2015`, `ligue-1-2015`, `euro-2024`, `world-cup-2022`, `copa-america-2024`, o los grupos `all-2015` (4 ligas) y `all` (todo). Los eventos descargados se guardan comprimidos en `data/raw/`, así que reprocesar no vuelve a descargar nada.

### Ejemplo: jugadores similares a N'Golo Kanté (Leicester 15/16)

| Jugador | Equipo | Liga | Similitud |
|---|---|---|---|
| Idrissa Gueye | Aston Villa | Premier League | 88,5 |
| Jack Cork | Swansea City | Premier League | 85,0 |
| Younousse Sankharé | Guingamp | Ligue 1 | 80,5 |
| Jean-Daniel Akpa Akpro | Toulouse | Ligue 1 | 80,3 |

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
- [x] Ajuste por posesión de las métricas defensivas y radar de porteros (goles evitados)
- [x] Euro 2024 y Mundial 2022, informe descargable y versión móvil
- [x] Copa América 2024
- [x] Percentiles robustos (grupos grandes, empirical Bayes, Hazen)
- [x] Jugadores por posición con métricas en contexto y xGOT con la colocación del tiro
- [x] Informe de scouting en PDF (2 páginas) e imagen resumen adaptada a cada posición
- [x] Filtros por competición y contexto (local/visitante, zona del rival, fase) y similares ajustados por fiabilidad
- [x] Buscador de perfiles (scouting por condiciones) con plantillas
- [ ] Despliegue público (demo online)
- [ ] Módulos: Leverkusen invicto 23/24, evolución de Messi 2004–2021, rendimiento vs. valor de mercado

## Datos y licencia

Datos de [StatsBomb Open Data](https://github.com/statsbomb/open-data), sujetos a su licencia de uso no comercial. Este proyecto no redistribuye los datos: los descarga al ejecutar el pipeline.

**Por qué estas competiciones y no más temporadas.** StatsBomb Open Data solo publica completas las 4 grandes ligas de la 15/16 (la Bundesliga 15/16 trae solo los partidos del Leverkusen) y algunos torneos de selecciones. El resto de temporadas recogen los partidos de un único equipo (el Barça de Messi, el Arsenal de 2003/04, el PSG, el Leverkusen), y con ellas los percentiles quedarían sesgados hacia los jugadores de ese equipo, así que se dejan fuera. Tampoco se mezclan otros proveedores (Wyscout, Impect), porque definen los eventos de otra forma y las métricas dejarían de ser comparables.
