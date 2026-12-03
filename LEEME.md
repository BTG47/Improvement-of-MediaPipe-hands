# Hand Manipulation — Proyecto final de Visión Artificial

**Universidad de las Américas Puebla · Otoño 2026 · Entrega del 2 de diciembre de 2026**

**Integrantes:** Bruno Tarango Garay (182639), Luis Rosas (182152) y Ricardo Villalobos (182564).

El sistema recibe un video RGB o una carpeta de imágenes y estima los 21 puntos de una mano, además de los instantes de agarre y suelta de objetos. La propuesta combina MediaPipe Hand Landmarker con umbrales de confianza de 0.3, refinamiento temporal EMA con α = 0.95 y el detector de eventos MotionGrasp calibrado. La inferencia es offline, en CPU y sin acceso a las anotaciones de referencia ni a la profundidad.

**Estado de cierre:** ambos objetivos integrados, 134 pruebas automatizadas aprobadas en el entorno local, calibración y ablaciones realizadas en desarrollo, matrices E0–E3 completadas en validación, test y videos propios. Las comparativas de video fueron generadas por el equipo. Las métricas de este documento corresponden al evaluador local, no al ranking oficial sobre sujetos ocultos.

## 1. Ejecución rápida para evaluación y demo

Desde la raíz del proyecto, con Python 3.11 (entorno probado: 3.11.18):

```bash
conda create -n hand-manipulation python=3.11 -y
conda activate hand-manipulation
python -m pip install -r requirements.txt
python -m pip check
```

Si el entorno ya existe, basta con activarlo. El modelo requerido es `models/hand_landmarker.task`. Si no está incluido, descargarlo una sola vez antes de la demo:

```bash
mkdir -p models
curl -fL https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -o models/hand_landmarker.task
sha256sum models/hand_landmarker.task
```

SHA-256 del modelo de referencia: `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`. Consultar [models/README.md](models/README.md). No es necesario descargar DexYCB para ejecutar la inferencia sobre un video nuevo.

### Comando obligatorio

```bash
python correr.py --entrada videos_propios/buena_luz/video.mp4 --salida results/demo_final
```

Para la demo con un video nuevo, sustituir `--entrada` por su ruta. También se admite una carpeta de imágenes RGB, ordenadas naturalmente; `--fps` permite indicar la frecuencia (30 por defecto):

```bash
python correr.py --entrada /ruta/a/imagenes_rgb --salida results/demo_rgb --fps 30
```

El comando usa `configs/final.yaml` (E3) por defecto. No requiere anotaciones ni configuración de DexYCB. Se recomienda una carpeta de salida nueva, ya que los CSV existentes pueden sobrescribirse.

**Salida:**

- `puntos.csv`: una fila por cuadro, índice desde cero y 21 pares de coordenadas en píxeles, en orden MediaPipe (`cuadro,x0,y0,...,x20,y20`). Los campos de coordenadas quedan vacíos cuando no hay pose.
- `eventos.csv`: columnas `cuadro,evento`, una fila por evento, con etiquetas `agarrar` o `soltar`. No se impone una cantidad fija de eventos.

Para visualizar sin repetir inferencia:

```bash
python visualizar_video.py --entrada videos_propios/buena_luz/video.mp4 --predicciones results/demo_final --salida results/demo_final.mp4
```

Para verificar el código:

```bash
python -m pytest tests/ -q
```

Resultado registrado después de integrar ambos objetivos: `134 passed`.

## 2. Índice de entregables

La consigna (sección 5, página 4) solicita un único ZIP con código, reporte IEEE de 4–6 páginas, tres videos originales con anotaciones y CSV de salida, video lado a lado y presentación. Las rutas siguientes son relativas a la raíz del proyecto.

| Entregable | Ubicación |
|---|---|
| Código y punto de entrada | `correr.py`, `core/`, `data/`, `inference/`, `experiments/`, `tools/` |
| Dependencias e instrucciones | `requirements.txt`, `environment.yml`, `LEEME.md`, `models/README.md` |
| Configuración definitiva | `configs/final.yaml` |
| Reporte técnico IEEE (PDF) | `entrega/Reporte_Final.pdf` — colocar aquí la versión definitiva |
| Presentación | `entrega/Presentacion_Final.pdf` o `entrega/Presentacion_Final.pptx` — colocar aquí la versión definitiva |
| Tres videos crudos | `videos_propios/{buena_luz,poca_luz,movimiento_rapido}/video.mp4` |
| Anotaciones manuales de eventos | `videos_propios/<condición>/eventos_gt.csv` |
| Anotaciones manuales de visibilidad | `videos_propios/<condición>/visibilidad_gt.csv` |
| CSV de salida del sistema final | `results/final_own_01/E3/predictions/own/<condición>/puntos.csv` y `eventos.csv` |
| CSV de referencia MediaPipe | `results/final_own_01/E0/predictions/own/<condición>/` |
| Comparativa buena luz | `results/evidencias/comparacion_buena_luz.mp4` |
| Comparativa poca luz | `results/evidencias/comparacion_poca_luz.mp4` |
| Comparativa movimiento rápido | `results/evidencias/comparacion_movimiento_rapido.mp4` |
| Evidencias de fallas | `results/evidencias/fallas_objetivo2/` |
| Resultados de videos propios | `results/final_own_01/` |
| Resultados DexYCB validación y test | `results/final_val_01/`, `results/final_test_01/` |
| Calibración y ablaciones de MotionGrasp | `results/calibration_motion_final/` |
| Calibración del detector sencillo | `results/calibration_events_01/` |
| Resultados históricos del Objetivo 1 | `results/obj1_*/` |
| Entrega preliminar del Objetivo 2 | `results/objetivo2_entrega_v2/` |

Las rutas de reporte y presentación son destinos de empaquetado propuestos; deben contener los archivos finales del equipo antes de comprimir. Las rutas de los videos comparativos corresponden a los comandos de generación acordados; comprobar que los nombres locales coincidan. `<condición>` se sustituye por `buena_luz`, `poca_luz` o `movimiento_rapido`.

Cada matriz experimental contiene `summary.csv`, archivos `comparison_*.json` y cuatro carpetas E0–E3. Cada ejecución conserva `metrics.json`, `metadata.json`, `config.yaml`, `per_sequence.csv`, `execution.log` y `predictions/`. Los JSON de comparación incluyen el jitter sobre soporte común; no confundirlo con el jitter global de `summary.csv`.

## 3. Método y configuraciones experimentales

| Configuración | Estimación de pose | Detector de eventos | Archivo |
|---|---|---|---|
| E0 | MediaPipe original, confianza 0.5 | Sencillo calibrado | `configs/baseline_calibrated.yaml` |
| E1 | MediaPipe 0.3 + EMA 0.95 | Sencillo calibrado | `configs/experiments/pose_candidate.yaml` |
| E2 | MediaPipe original, confianza 0.5 | MotionGrasp calibrado | `configs/experiments/events_calibrated.yaml` |
| E3 | MediaPipe 0.3 + EMA 0.95 | MotionGrasp calibrado | `configs/final.yaml` |

Se conserva `configs/baseline.yaml` como referencia histórica no calibrada. El detector sencillo local utiliza la apertura pulgar–índice normalizada; no se afirma que sea idéntico al detector oficial descrito en la consigna.

**Objetivo 1:** ajuste de los tres umbrales de MediaPipe (detección, presencia y tracking), seguido de EMA causal con peso 0.95 para la observación actual. El filtro reinicia su memoria ante poses ausentes y no inventa coordenadas. Se exploraron CLAHE, gamma y otros valores de EMA, sin conservarlos en E3.

**Objetivo 2:** MotionGrasp calcula apertura multidedo y velocidad normalizada de la palma, utiliza interpolación interna de huecos cortos, media móvil centrada y una máquina de estados que combina cierre, pausa y movimiento para detectar agarres, y apertura para detectar sueltas. Los parámetros finales incluyen `close_delta=0.05`, `open_delta=0.15`, `move_speed=0.04`, `still_speed=0.03`, `persistence=2`, `max_missing=5`, `smooth_window=3`, `max_gap=3`, `dwell_window=8`, `min_approach=0.0` y `onset_offset=0`. La interpolación interna no altera los CSV de pose. La configuración completa está en `configs/final.yaml`.

## 4. Datos y metodología

DexYCB subject-01: 100 grabaciones físicas, 800 vistas, 58,160 imágenes RGB. Particiones congeladas por grabación (semilla 42): desarrollo 60/480, validación 20/160 y test 20/160 (grabaciones/vistas). La referencia de agarre se deriva del inicio sostenido del desplazamiento del objeto (umbral local 0.003, persistencia 3). DexYCB no evalúa sueltas. Test local corresponde al mismo sujeto y no equivale a las secuencias ocultas de otras personas del ranking oficial.

DR: tasa de cuadros visibles con pose. PCK@10: porcentaje de puntos válidos a ≤10 píxeles, incluyendo ausencias como errores. Jitter: segunda diferencia temporal media en px/cuadro²; menor es mejor, y se compara adicionalmente sobre tripletas comunes. F1 micro: emparejamiento uno a uno por tipo con tolerancia inclusiva de ±5 cuadros. Las anotaciones se usan exclusivamente para evaluación. Los videos propios no tienen referencias espaciales, por lo que no se calcula PCK.

## 5. Resultados finales

### DexYCB — validación (160 vistas, 11,648 cuadros por configuración)

| Métrica | E0 | E1 | E2 | E3 |
|---|---:|---:|---:|---:|
| DR (%) | 85.30 | 88.64 | 85.30 | 88.64 |
| PCK@10 (%) | 56.99 | 57.69 | 56.99 | 57.69 |
| Jitter global | 2.8266 | 2.7589 | 2.8266 | 2.7589 |
| F1 agarres (%) | 19.56 | 19.25 | 66.91 | 67.15 |
| TP / FP / FN | 22 / 43 / 138 | 23 / 56 / 137 | 90 / 19 / 70 | 92 / 22 / 68 |

Jitter común E0→E3: 2.8133→2.6471 (−5.91%). F1: +47.60 puntos porcentuales.

### DexYCB — test (160 vistas, 11,568 cuadros por configuración)

| Métrica | E0 | E1 | E2 | E3 |
|---|---:|---:|---:|---:|
| DR (%) | 87.04 | 88.57 | 87.04 | 88.57 |
| PCK@10 (%) | 57.65 | 57.91 | 57.65 | 57.91 |
| Jitter global | 2.7630 | 2.6539 | 2.7630 | 2.6539 |
| Precisión (%) | 26.15 | 24.66 | 87.61 | 89.38 |
| Recall (%) | 10.63 | 11.25 | 61.88 | 63.13 |
| F1 agarres (%) | 15.11 | 15.45 | 72.53 | 73.99 |
| TP / FP / FN | 17 / 48 / 143 | 18 / 55 / 142 | 99 / 14 / 61 | 101 / 12 / 59 |

**Mejora E3 frente a E0 en test local:** DR +1.53 pp; PCK +0.26 pp; jitter común 2.7515→2.5533 (−7.20%, 187,362 tripletas); F1 +58.88 pp. El error temporal medio de los aciertos pasa de 3.18 a 1.78 cuadros. Se superó la referencia local en las cuatro métricas, sin reajustar parámetros en test. Esto no certifica la calificación oficial.

### Videos propios (1280×720, 30 fps)

| Condición | Cuadros | Duración (s) | DR E0 (%) | DR E3 (%) | Jitter global E0 | Jitter global E3 | F1 E0 (%) | F1 E3 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Buena luz | 1737 | 57.9 | 97.25 | 98.09 | 12.3793 | 11.9328 | 0.00 | 17.02 |
| Poca luz | 1688 | 56.3 | 52.62 | 62.73 | 21.3597 | 21.1595 | 0.00 | 13.64 |
| Movimiento rápido | 961 | 32.0 | 88.89 | 96.12 | 19.9734 | 19.8737 | 0.00 | 12.24 |
| Micro global | 4386 | 146.2 | 78.40 | 84.18 | 16.5111 | 16.5067 | 0.00 | 14.29 |

| Métrica global | E0 | E1 | E2 | E3 |
|---|---:|---:|---:|---:|
| F1 eventos (%) | 0.00 | 2.56 | 15.50 | 14.29 |
| TP / FP / FN | 0 / 11 / 60 | 1 / 17 / 59 | 10 / 59 / 50 | 10 / 70 / 50 |

E3 recupera 243 cuadros visibles adicionales; el jitter común baja de 16.4878 a 15.3797 (−6.72%). La integración mejora F1 de agarres respecto a E2 (20.00%→24.00%), pero reduce el de sueltas (10.17%→3.08%). E2 tiene el mayor F1 global en videos propios. Se conservan todos los eventos anotados: 20 por video (10 agarres y 10 sueltas), frente a los 10 solicitados en la consigna; esta diferencia de protocolo se declara explícitamente.

### Calibración y ablación — DexYCB desarrollo

El detector sencillo pasó de F1 15.99% a 23.21% tras evaluar 42 combinaciones. MotionGrasp se calibró con una rejilla reducida de 36 candidatos sobre las mismas 480 vistas, reutilizando las poses originales. El candidato completo alcanzó F1 59.90% (+36.69 pp respecto al sencillo calibrado).

| Variante MotionGrasp | TP | FP | FN | Precisión (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|---:|---:|
| Completo | 236 | 72 | 244 | 76.62 | 49.17 | 59.90 |
| Sin multidedo | 251 | 70 | 229 | 78.19 | 52.29 | 62.67 |
| Sin movimiento | 75 | 805 | 405 | 8.52 | 15.63 | 11.03 |
| Sin suavizado | 298 | 155 | 182 | 65.78 | 62.08 | 63.88 |
| Sin interpolación | 237 | 71 | 243 | 76.95 | 49.38 | 60.15 |

El análisis de movimiento es la contribución principal (−48.87 pp al retirarlo). El suavizado reduce falsos positivos pero sacrifica recall; el multidedo y la interpolación no mejoran F1 en esta ablación. Se conservó el candidato completo antes de la evaluación integrada. Las ablaciones miden los componentes del detector; su correspondencia con las técnicas del temario se discute en el reporte.

Alternativas del Objetivo 1 en desarrollo (ejecuciones originales del compañero, no matriz integrada):

| Variante | DR (%) | PCK (%) | Jitter global |
|---|---:|---:|---:|
| MediaPipe original | 88.31 | 59.00 | 2.9384 |
| Gamma 1.1 | 88.10 | 58.91 | 2.9207 |
| Gamma 1.2 | 87.91 | 58.82 | 2.9407 |
| EMA 0.6 | 88.31 | 53.29 | 1.7161 |
| EMA 0.9 | 88.31 | 58.78 | 2.5699 |
| Confianza 0.3 + EMA 0.95 | 90.42 | 59.38 | 2.8343 |

CLAHE también se exploró en pruebas limitadas y se descartó. Estas comparaciones son variantes experimentales, no una ablación factorial completa del estimador final. Un suavizado más fuerte no garantiza precisión espacial.

## 6. Reproducción de experimentos y herramientas

Para DexYCB, descargar subject-01 y calibración desde [DexYCB](https://dex-ycb.github.io/), configurar `.env` a partir de `.env.example` (ruta absoluta al directorio que contiene `20200709-subject-01`) y consultar [DATA_SETUP](docs/DATA_SETUP.md). Mantener los manifiestos existentes de `configs/splits/` y preparar la caché local según esa guía. No regenerar particiones ni ajustar parámetros con test.

Ejemplos de reproducción con salidas nuevas (no sobrescribir la evidencia final):

```bash
python -m tools.run_final_matrix --dataset own --output results/repro_own
python -m tools.run_final_matrix --split val --output results/repro_val
python -m tools.run_final_matrix --split test --confirm-test --output results/repro_test
```

La herramienta busca cachés compatibles, verificando su procedencia y entradas; si no son compatibles ejecuta la inferencia correspondiente. No editar metadatos para forzar su reutilización. Las ejecuciones finales conservan la configuración efectiva y registran que había cambios locales sin commit; no se modificaron retrospectivamente sus metadatos.

Para reconstruir la calibración (requiere la caché completa de desarrollo):

```bash
python -m tools.calibrate_motion_events --run results/baseline_dev_01 --grid configs/experiments/grid_motion_grasp_fast.yaml --output results/repro_calibration
```

No es necesario recalibrar ni ejecutar `freeze_final_configs` para la demo: la configuración final ya está fijada.

Para evaluación individual de un video con referencias y predicciones existentes:

```bash
python evaluar.py --entrada videos_propios/buena_luz/video.mp4 --predicciones results/demo_final --referencias videos_propios/buena_luz --salida results/demo_eval
```

`anotar.py` permite crear referencias manuales (`G` agarre, `S` suelta, `V/N` visibilidad, Enter guardar). Es obligatorio anotar la visibilidad desde el cuadro 0 antes de guardar. `evaluar.py` permite `--mode full`, `pose` o `events`. `visualizar_video.py` dibuja predicciones individuales y `visualizar.py` genera comparaciones lado a lado. Ejemplo:

```bash
python visualizar.py --baseline results/final_own_01/E0 --candidate results/final_own_01/E3 --sequence own/buena_luz --output results/repro_comparacion.mp4
```

## 7. Limitaciones y documentación técnica

Las métricas sobre DexYCB son favorables, pero corresponden a un solo sujeto. La disponibilidad de pose mejora a costa de una ligera caída del PCK condicionado. La referencia por desplazamiento puede diferir del contacto físico. La detección de sueltas no fue calibrada en DexYCB y sigue siendo la principal limitación en videos reales. El procesamiento offline de MotionGrasp no constituye una solución de control robótico en tiempo real. No se afirma equivalencia con el evaluador oficial ni cumplimiento automático de toda la rúbrica.

| Tema | Documento |
|---|---|
| Instalación y flujo paso a paso | [Tutorial](docs/TUTORIAL.md), [datos](docs/DATA_SETUP.md) |
| Desarrollo | [Guía de desarrollo](docs/DEVELOPMENT_GUIDE.md) |
| Métodos | [Objetivo 1](docs/OBJECTIVE_1.md), [Objetivo 2](docs/OBJECTIVE_2.md) |
| Experimentos y métricas | [Experimentos](docs/EXPERIMENT_GUIDE.md), [evaluación](docs/EVALUATION_GUIDE.md) |
| Anotación y visualización | [Anotación](docs/ANNOTATION_GUIDE.md) |
| Arquitectura y acuerdos | [Proyecto](PROJECT.md), [contrato](docs/CONTRACT.md), [decisiones](docs/DECISIONS.md) |
| Historial | [Archivo histórico](docs/archive/README.md), [MVP](docs/MVP_RELEASE.md) |

Las guías anteriores pueden conservar estados históricos de desarrollo; para el cierre y los resultados finales prevalecen este LEEME y los archivos de las matrices finales.

## 8. Referencias principales

- [DexYCB: A Benchmark for Capturing Hand Grasping of Objects](https://dex-ycb.github.io/)
- [DexYCB toolkit](https://github.com/NVlabs/dex-ycb-toolkit)
- [MediaPipe Hand Landmarker — Python](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python)
- [Vision-Based Hand Shadowing for Robotic Manipulation via Inverse Kinematics](https://arxiv.org/abs/2603.11383)
- [Robustness Evaluation in Hand Pose Estimation Models using Metamorphic Testing](https://arxiv.org/abs/2303.04566)
