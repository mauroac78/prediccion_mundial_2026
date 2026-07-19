# Predicción Mundial 2026

Proyecto de predicción de los partidos que faltan del Mundial 2026, con un
modelo elegido **por evaluación** (RPS fuera de muestra), no por afirmación:
Dixon-Coles con decaimiento temporal, comparado contra dos baselines (Poisson
simple sin decaimiento, y Elo/pi-ratings).

## Qué hace

Para cada partido restante calcula:
- Distribución completa de marcador (matriz Poisson bivariante con corrección
  Dixon-Coles).
- 1X2, Over/Under (1.5/2.5/3.5), Ambos Marcan (BTTS).
- Probabilidad de avanzar en rondas eliminatorias (90' + prórroga + penales).

Y para el cuadro completo: un Monte Carlo de 100.000 simulaciones con
probabilidad de cada selección de llegar a cuartos/semis/final y de salir
campeón, y la final más probable.

Además genera un **dashboard HTML** de 4 solapas por selección (General, Goles,
Predicciones, Cuadro).

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Se probó con Python 3.10; el código no usa nada específico de 3.11, así que
corre igual en 3.11/3.12. Ojo: el numpy/pandas del Anaconda del sistema puede
tener incompatibilidad binaria — usar el `.venv` del proyecto.

## Uso

```bash
# Predicción de un partido puntual (formato "Local-Visitante", nombre en
# español o código de 3 letras)
python -m src.predict --match "España-Argentina"

# Monte Carlo del cuadro completo (100.000 simulaciones por default)
python -m src.simulate_bracket

# Solo la evaluación/backtest (RPS del modelo elegido vs los baselines)
python -m src.evaluate

# Dashboard HTML interactivo con todo lo anterior
python -m src.dashboard
```

Todos los comandos corren end-to-end con un solo comando y, si no hay caché
todavía, usan automáticamente `data/manual_matches.csv` como fallback (no
dependen de la red para funcionar).

### Actualizar datos y regenerar todo

El orden recomendado cuando se juegan partidos nuevos (todo Sofascore + el
dashboard):

```bash
python -m src.fetch_xg_sofascore --merge        # marcadores + xG del torneo -> caché de ajuste
python -m src.fetch_goals_sofascore             # detalle de cada gol (autor, asistencia, remate)
python -m src.fetch_match_detail_sofascore      # ronda + tarjetas por jugador de cada partido
python -m src.dashboard                          # regenera outputs/dashboard.html
```

Y editar `data/bracket.yaml` con los resultados nuevos de las rondas de
eliminación (ver sección "El cuadro").

## El modelo, y por qué es "el mejor"

El núcleo es Dixon-Coles (Poisson bivariante) con ataque/defensa por
selección, ventaja de localía y una corrección `rho` para marcadores bajos
(0-0, 1-0, 0-1, 1-1), ajustado por máxima verosimilitud ponderada por
decaimiento temporal (`w_t = exp(-xi * días)`) vía `scipy.optimize.minimize`
(L-BFGS-B). Además lleva **regularización L2 (`lambda_reg`)** sobre los
ratings de ataque/defensa: encoge los valores extremos hacia la media, para que
una selección con pocos partidos fáciles no quede con una defensa
artificialmente perfecta (el sobreajuste que hacía que el modelo le diera a
Inglaterra 0.04% de marcar 3 goles a México — y salió 2-3). `xi`, `rho` y
`lambda_reg` **no se eligen a mano**: `src/evaluate.py` corre una validación
cruzada temporal (walk-forward, ventanas expansivas) sobre una grilla de los
tres y se queda con la combinación que minimiza el RPS fuera de muestra. La
regularización, medida por CV, bajó el RPS del backtest de 0.178 a 0.165 en su
momento; los valores exactos que elige la CV (`xi`, `rho`, `lambda_reg`) y el
RPS resultante cambian a medida que se juegan más partidos — correr
`python -m src.evaluate` para la tabla actualizada.

### Importancia del partido

El Dixon-Coles mide **fuerza** (ataque/defensa) pero no **contexto**: no sabe si
un partido "importa". Un partido por el 3er puesto, o un grupo ya definido, son
intrascendentes → defensas relajadas (muchos más goles) y favoritismo aplanado.
`src/importance.py` + la sección `match_importance` de `config.yaml` agregan, por
nivel de importancia, dos ajustes sobre las tasas de gol: `goal_rate_mult` (sube
el total de goles de ambos) y `favoritism_compress` (acerca λ y μ, aplana el
favoritismo). Se aplica en `predict_match(..., importance=...)` y se deriva solo
de la ronda del `bracket.yaml`.

Son **priors razonados, no ajustados** (hay un solo partido de 3er puesto en la
muestra). Su efecto se mide en `scripts/compare_importance.py`: sobre el 3er
puesto Francia 4-6 Inglaterra baja el RPS 1X2 de 0.392 a 0.356 (-9%) y el
log-loss del marcador exacto de 8.39 a 6.41 (-24%).

### Baselines

Ese modelo se compara contra dos baselines, con la misma metodología de
backtest:

1. **Poisson simple sin decaimiento**: el mismo Dixon-Coles con `xi=0` y
   `rho=0` (equivalente al modelo clásico de Maher 1982).
2. **Elo / pi-ratings**: rating único por selección actualizado partido a
   partido según margen de gol, mapeado a P(1X2) con un logit ordinal ajustado
   por MLE.

`python -m src.evaluate` imprime y exporta (`outputs/backtest_comparison.csv`)
la tabla comparativa de RPS/log-loss; el que gana en RPS 1X2 es el que se usa
en `predict.py` y `simulate_bracket.py`. Elo no modela distribución de
marcador, así que solo entra en la comparación de 1X2, no en la de marcador
exacto.

La fase de eliminación tuvo muchos batacazos (Noruega eliminó a Brasil, el 4-6
del 3er puesto, etc.), lo que empuja el RPS de backtest hacia arriba (~0.21) —
ningún modelo de fuerza pura captura esa varianza. Con la muestra chica los tres
modelos quedan muy cerca y el ganador puede cambiar de corrida a corrida. Es el
resultado honesto de la evaluación, no uno inflado a mano.

## Datos

### Fuente principal de ajuste y caché

`src/fetch_data.py` descarga de FBref vía la librería `soccerdata`, que esquiva
el bloqueo anti-bot usando un Chrome real controlado por Selenium
(`undetected-chromedriver`, descarga un chromedriver la primera vez).
`data/cache/matches.parquet` tiene los partidos reales de las 48 selecciones
(eliminatorias + amistosos + todo el Mundial 2026) — hoy **~206 partidos** de
ajuste. Trae goles reales; se deduplica emparejando ambas filas del mismo
partido por el ID embebido en la URL del reporte.

La primera corrida con `--refresh` abre Chrome y tarda varios minutos (una
página por selección, con rate limiting); las siguientes usan la caché local.
Si la descarga falla se cae automáticamente al **CSV de fallback obligatorio**
`data/manual_matches.csv` (`date, home, away, home_goals, away_goals, home_xg,
away_xg, neutral`, códigos de 3 letras). Proxy/SSL corporativo se configura en
`config.yaml` → `data.request`.

### xG, goles y tarjetas desde Sofascore

**FBref no publica xG ni el detalle por jugador para selecciones** (se verificó
a nivel de tabla y de página cruda). **Sofascore sí**, y es la fuente de todo el
detalle del torneo. `soccerdata` trae un lector de Sofascore que usa
`tls-client` (spoofing de huella TLS) para pasar el Cloudflare de
`api.sofascore.com`. Tres módulos reutilizan esa sesión (torneo del Mundial
2026: id 16, temporada 58210):

- **`src/fetch_xg_sofascore.py`** (`--merge`): marcador + xG de cada partido
  finalizado; con `--merge` lo inyecta en `matches.parquet` (empareja por par de
  equipos con tolerancia de ±2 días por zona horaria). Cubre los ~103 partidos
  del torneo; los amistosos/eliminatorias siguen sin xG y `blend` cae a goles
  ahí. **Medido que ayuda** (`scripts/compare_xg.py`): el blend baja el RPS 1X2
  ~2.4% y el log-loss del marcador exacto ~19% frente a goles solos; por eso el
  default es `signal.mode: blend`.
- **`src/fetch_goals_sofascore.py`** → `data/raw/wc_goals.csv`: un renglón por
  gol con autor, asistencia, coordenada del remate, pie/cabeza, jugada, xG y
  xGOT. Maneja tres detalles no obvios de Sofascore: los penales de la tanda
  vienen dentro del marcador `current` (se restan); el shotmap a veces duplica
  cada gol (id distinto, minuto ±1) y se deduplica; y los goles en contra vienen
  con `isHome` = equipo que se beneficia (no el que la metió), así que cuentan
  para el lado correcto.
- **`src/fetch_match_detail_sofascore.py`** → `wc_match_meta.csv` (fecha,
  equipos, marcador, ronda) y `wc_cards.csv` (tarjetas amarillas/rojas por
  jugador). Reemplaza al viejo scrape de FBref por jugador, que publicaba el
  detalle de las rondas de eliminación con mucho retraso.

La solapa General y la solapa Goles del dashboard se arman **enteras con estas
fuentes de Sofascore**, así que sus números (goles a favor, goleadores,
asistidores, detalle por partido) son consistentes entre sí.

### El cuadro (bracket)

`data/bracket.yaml` tiene el estado real del Mundial 2026 (hoy: todas las
rondas de eliminación jugadas hasta las semis, más el **partido por el 3er
puesto** y la final pendiente). Resultados confirmados vía Sofascore. La
conectividad de las semis (qué cuartos se cruzan) está confirmada, no inferida.
El 3er puesto va en un bloque `third_place` aparte (lo juegan los perdedores de
las semis) para no afectar la simulación Monte Carlo. A medida que se juegan
partidos, editá el archivo: pasá `played: true` y completá
`home_goals`/`away_goals`/`decided_by`/`winner` — `simulate_bracket.py` fija
esos resultados y solo simula lo que falta.

### Bajas y lesiones

`data/injuries.csv`: multiplicadores de ataque/defensa por selección (y
opcionalmente por partido, con el `match_id` de `bracket.yaml`). Vacío por
default. `src/suspensions.py` lo puede poblar automáticamente (abajo).

## Suspensiones por tarjetas (automático)

```bash
python -m src.suspensions            # detecta y sugiere (no escribe nada)
python -m src.suspensions --apply    # además, agrega las sugerencias a data/injuries.csv
python -m src.suspensions --refresh  # ignora la caché de tarjetas y vuelve a scrapear
```

Aplica la regla real de acumulación FIFA 2026: roja directa o 2ª amarilla en
partidos distintos **dentro de la misma ventana** → suspendido el siguiente. Las
ventanas 2026 tienen **doble amnistía** (las amarillas se borran al terminar la
fase de grupos y de nuevo tras cuartos) — acumular grupos+KO juntos, como haría
la intuición, sobre-marca suspensiones. Por diseño **no pisa `injuries.csv`
solo**; hay que correr con `--apply`.

`src/whoscored_client.py` (`fetch_missing_players`) complementa con la lista
oficial de lesionados/suspendidos de WhoScored, que cubre lesiones que las
tarjetas no ven. Nota: `soccerdata.WhoScored` viene roto de fábrica para los
fixtures (envuelve el JSON en HTML y después lo parsea como JSON puro);
`WhoScoredFixed` lo desenvuelve.

## Dashboard interactivo

```bash
python -m src.dashboard
```

Genera `outputs/dashboard.html`, un único archivo autocontenido (datos
embebidos, banderas emoji, sin servidor ni red — funciona con doble clic). Un
selector con **las 48 selecciones** (agrupadas en carrera / eliminadas en KO /
eliminadas en grupos), y para la elegida **cuatro solapas**:

- **General**: bandera y estado; ratings de ataque/defensa del modelo; forma
  reciente (gráfico goles a favor/recibidos + píldoras W/D/L); goleadores del
  Mundial (barras); y **"Partidos del torneo: goles y tarjetas"**: cada partido
  con resultado (W/D/L), ronda, rival, marcador, fecha, goleadores (con la
  cantidad entre paréntesis si metió varios, y los goles en contra como "e/c:
  Fulano") y tarjetas 🟨/🟥 por jugador. Todo desde Sofascore.
- **Goles**: resumen (goles, xG promedio, de cabeza, de penal, % asistidos);
  rankings de **goleadores** y **asistidores**; un **filtro por partido**; y un
  **mapa de remates** sobre media cancha (arco arriba): un punto por gol,
  tamaño = xG, color por tipo (jugada / penal / en contra). Al pasar el mouse
  (o hacer **click para fijar**, atenuando el resto) dibuja **la jugada del
  gol**: dónde estaba el asistidor (punto cian) → vector al goleador → vector al
  arco, y el detalle (autor, asistidor, fecha + minuto, xG/xGOT) en un panel
  lateral. Sofascore no publica velocidad ni fuerza del disparo; se usa **xGOT**
  como proxy de la calidad de la definición.
- **Predicciones**: gráfico "embudo" con la probabilidad de llegar a
  cuartos/semis/final/campeón (Monte Carlo), y la predicción completa del
  próximo partido (1X2, goles esperados, over/under, ambos marcan, marcadores
  más probables, probabilidad de avanzar, y las bajas conocidas).
- **Cuadro**: el árbol de eliminación completo (dieciseisavos → final + 3er
  puesto) estilo FIFA/Flashscore: cada partido en una tarjeta con fecha + ronda,
  bandera y nombre, goles a la derecha (penales entre paréntesis, ej. `1 (4)`),
  ganador en negrita, y conectores negros dibujados con SVG derivados de la
  estructura del cuadro. Responsivo (scroll horizontal en pantallas angostas).
- **Evaluación**: cierre del modelo sobre TODO el torneo (no depende de la
  selección elegida). Evaluación walk-forward (`src/retro_eval.py`): para cada
  partido del Mundial se reajusta el modelo con solo lo anterior y se compara con
  el resultado real. Muestra el RPS medio vs una moneda (1/3-1/3-1/3), la curva
  de calibración (fiabilidad multiclase, SVG), los partidos donde mejor acertó y
  donde más erró, una explicación de por qué ganó España sobre Argentina, y las
  conclusiones finales.

Arriba, los chips del modelo (`xi`, `rho`, "mejor modelo", RPS) tienen tooltips,
y hay un desplegable "¿Qué significan estos números?". **Se "actualiza"
regenerándolo**: cada vez que cambien los datos, volvé a correr los fetchers de
Sofascore y `python -m src.dashboard`.

## config.yaml

Todo lo ajustable vive ahí: `xi_decay`/`rho`/`lambda_reg` (y sus grillas de
tuning), ventana temporal (`lookback_months`), fuente de datos (`data.source`),
peso goles/xG (`signal.mode`, `signal.blend_weight_xg`), factor de importancia
del partido (`match_importance`), parámetros de prórroga/penales, y número de
simulaciones. Los comentarios en el archivo explican cada campo.

## Estructura

```
config.yaml                    # todos los parámetros
data/
  manual_matches.csv            # fallback (demo/sintético)
  bracket.yaml                   # estado del cuadro (+ bloque third_place)
  injuries.csv                    # bajas/suspensiones
  raw/, cache/                     # caché de descargas (wc_goals, wc_cards, wc_match_meta, matches.parquet)
src/
  config.py                        # carga config.yaml
  fetch_data.py                     # descarga FBref + caché + fallback
  features.py                        # señal goles/xG, pesos temporales, localía
  dixon_coles.py                      # núcleo del modelo (MLE con decaimiento + L2)
  importance.py                        # factor de importancia del partido
  baselines.py                          # Poisson simple + Elo/pi-ratings
  knockout.py                            # 90' + prórroga + penales
  evaluate.py                             # RPS, calibración, tuning, backtest
  retro_eval.py                            # evaluación walk-forward de todo el torneo (solapa Evaluación)
  bracket.py                               # parseo de bracket.yaml (+ third_place)
  simulate_bracket.py                       # Monte Carlo (CLI)
  predict.py                                 # predicción puntual (CLI)
  countries.py                                # nombres en español + banderas de los 48
  suspensions.py                               # suspensiones por tarjetas (CLI)
  whoscored_client.py                           # WhoScored: bajas oficiales + fix del lector
  fetch_xg_sofascore.py                          # marcador + xG del Mundial (CLI)
  fetch_goals_sofascore.py                        # detalle de cada gol: autor/asist/remate (CLI)
  fetch_match_detail_sofascore.py                  # ronda + tarjetas por partido (CLI)
  fetch_player_stats.py                             # (heredado) goles/tarjetas por jugador de FBref
  bracket_view.py                                    # estructura del árbol (solapa Cuadro)
  dashboard.py                                        # dashboard HTML de 4 solapas (CLI)
scripts/
  make_demo_dataset.py            # genera el CSV demo de fallback
  compare_xg.py                    # mide goles vs blend por RPS
  compare_importance.py             # mide el factor de importancia (3er puesto)
  regen_predictions.py               # reajusta y exporta predicciones
outputs/                              # CSVs, gráficos y dashboard.html
```

## Limitaciones conocidas

- **xG solo para los partidos del Mundial** (Sofascore); los amistosos y
  eliminatorias del ajuste van sin xG y `blend` cae a goles ahí. FBref no
  publica xG ni detalle por jugador para selecciones.
- Con la muestra chica y los batacazos de la fase de KO, la diferencia de RPS
  entre los tres modelos es chica y puede cambiar de corrida a corrida. Correr
  `python -m src.evaluate` regularmente.
- El factor de importancia del partido usa **priors razonados, no ajustados**
  (hay un solo partido de 3er puesto en la muestra).
- La coordenada del asistidor en la solapa Goles es **una sola posición
  discretizada** de Sofascore (dónde estaba al pasar), no la trayectoria real
  del pase; el vector es una aproximación de la jugada.
- Sofascore no expone velocidad ni fuerza del disparo; se usa xGOT como proxy.
- El "marcador exacto" para Elo no existe (no es un modelo de marcador), por eso
  queda NaN en la tabla comparativa.
- `data/manual_matches.csv` (sintético) solo se usa si falla la descarga real.
```
