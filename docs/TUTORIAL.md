# Tutorial: del repositorio a mi primer experimento

Quiero que podamos completar este recorrido antes de tocar un algoritmo. Los comandos se ejecutan desde la raíz del repositorio; los nombres de salida son ejemplos y deben ser nuevos en cada ejecución de benchmark. Los pasos que requieren datos se distinguen de los que solo requieren un video.

## 1. Preparar mi equipo

Clono el repositorio compartido o utilizo mi copia actual. Trabajo con Python 3.11 y un solo entorno Conda. Si el equipo ya me compartió `environment.yml`, lo uso para crear el entorno; si ya existe, no lo recreo. Si no está disponible, puedo crear el entorno e instalar el inventario `requirements.txt` que debe acompañar el repositorio:

```bash
conda create -n hand-manipulation python=3.11 pip
conda activate hand-manipulation
python -m pip install -r requirements.txt
python -m pip check
python -m pytest tests/ -q
```

Esperamos 99 pruebas tras incorporar el evaluador individual (no incluyas pruebas omitidas como aprobadas). Revisa las versiones de [preparación de datos](DATA_SETUP.md); si falla una dependencia no actualices todo indiscriminadamente. El entorno y los manifiestos reales se comprueban en el repositorio del equipo antes del tag.

Descargo el modelo una sola vez siguiendo [models/README.md](../models/README.md). Compruebo que su SHA-256 sea `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`. El archivo debe quedar en `models/hand_landmarker.task`. No hace falta GPU ni descargar nada durante la demo.

## 2. Probar mi video sin DexYCB

Puedo colocar un MP4 original en cualquier carpeta local. Para la prueba de inferencia no necesito ground truth ni `.env`.

```bash
python correr.py --entrada "videos_propios/buena_luz/video.mp4" --salida results/mi_video_01 --config configs/baseline_calibrated.yaml
```

También puedo procesar una carpeta exclusivamente RGB:

```bash
python correr.py --entrada "ruta/imagenes_rgb" --salida results/mi_rgb_01 --fps 30 --config configs/baseline_calibrated.yaml
```

`--fps` aplica a carpetas; el video utiliza su FPS leído. Los nombres de imágenes se ordenan naturalmente (2 antes de 10). No uses la carpeta completa de una cámara DexYCB: incluye profundidad PNG y el lector genérico no sabe distinguirla. Usa un video original, no uno comparativo dibujado. El CLI puede reemplazar los dos CSV si reutilizas la salida.

Abro `results/mi_video_01/puntos.csv`: cada cuadro tiene índice desde cero y 42 coordenadas (x/y para 21 puntos) o 42 campos vacíos. `eventos.csv` solo contiene `cuadro,evento` y las transiciones encontradas, no estados continuos. Puede tener solo cabecera. El número de eventos no demuestra calidad. El comando del profesor omite `--config` y usa `configs/final.yaml`; hoy ese archivo aún es provisional.

## 3. Preparar DexYCB para medir

Descargo subject-01 y calibration según [DATA_SETUP](DATA_SETUP.md). Configuro `.env` con la ruta al padre del sujeto (no al sujeto), conservo los tres manifiestos Git y `ground_truth.yaml` calibrado. Después:

```bash
python preparar_datos.py --inspect-only
python preparar_datos.py
```

No vuelvo a congelar splits ni a calibrar el ground truth por mi cuenta. `prepare` genera referencias internas, no predicciones. Si faltan manifiestos, solicito los congelados al equipo. No utilizo las anotaciones como entrada a mis algoritmos.

## 4. Ejecutar una prueba evaluada

```bash
python benchmark.py --config configs/baseline_calibrated.yaml --split dev --limit 1 --output results/E0_smoke_01
```

Procesamos una grabación física completa, con sus ocho cámaras. `metadata.json` debe mostrar `completed`, `partial: true` y ocho IDs. `metrics.json` contiene las métricas, `per_sequence.csv` permite buscar fallos; las predicciones quedan en subdirectorios. Este resultado pequeño sirve para depurar, no para concluir que un método es mejor en toda la población.

## 5. Explorar antes de cambiar

```bash
jupyter lab
```

Selecciono el kernel `hand-manipulation`. Si no aparece: `python -m ipykernel install --user --name hand-manipulation --display-name "Python (hand-manipulation)"`.

| Notebook | Qué cambio en las celdas de configuración | Qué observo |
|---|---|---|
| 01_explore_dexycb | Partición dev, grabación, cámara y cuadro | RGB, máscara y orden anatómico |
| 02_explore_grasp_events | Grabación dev y ventana | Trayectoria, sensibilidad e inicio de movimiento |
| 03_baseline_analysis | Ruta de run y secuencia | Huecos, PCK por punto, errores y grupos |
| 04_experiment_comparison | Rutas E0–E3 disponibles | Diferencias compatibles y soporte común |

Ejecuta las celdas de arriba abajo. Si falta un candidato no inventes resultados. Los notebooks son herramientas de análisis, no la implementación entregable. Conserva el baseline original para 03 y apunta 04 a las ejecuciones calibradas cuando existan.

## 6. Desarrollar mi objetivo

Si trabajo en pose, sigo [Objetivo 1](OBJECTIVE_1.md); si trabajo en eventos, [Objetivo 2](OBJECTIVE_2.md). En ambos casos creo un archivo Python, registro mi clase, creo una copia YAML independiente, pruebo en una grabación, luego en dev completo y selecciono en val. El motor se encarga de guardar resultados; no escribo un evaluador nuevo.

## 7. Visualizar la salida de dos métodos

Para comprobar la herramienta sin tener todavía una mejora:

```bash
python visualizar.py --baseline results/E0_smoke_01 --candidate results/E0_smoke_01 --sequence 20200709-subject-01/20200709_141754/836212060125 --output results/mi_comparacion_01.mp4
```

Si la primera secuencia de tu run no coincide, copia un ID de `metadata.json`. Verás dos paneles sincronizados. La autocomparación solo verifica el visualizador. Cuando tenga un candidato compatible, sustituyo el segundo directorio. No se vuelve a ejecutar MediaPipe.

## 8. Medir un video propio

Coloco los originales según [ANNOTATION_GUIDE](ANNOTATION_GUIDE.md), anoto eventos y visibilidad sin ver predicciones, y después ejecuto:

```bash
python anotar.py --entrada videos_propios/buena_luz/video.mp4
python benchmark.py --config configs/baseline_calibrated.yaml --dataset own --limit 1 --output results/own_smoke_01
```

El `--limit 1` usa buena luz. Para evaluar las tres condiciones retiro el límite y preparo las tres carpetas. No uso `--split` con `own`. No hay PCK sin landmarks reales. Para visualizar `own/buena_luz`, preparo las tres entradas: el visualizador comprueba el conjunto propio completo.

## 9. Si algo falla

| Error/síntoma | Qué reviso |
|---|---|
| FileExistsError en benchmark | Uso otro `--output`; no borro resultados previos |
| DEXYCB_ROOT ausente | `.env`, directorio padre, ruta local |
| Caché de datos incompatible | Configuración y manifests compartidos; preparo de nuevo sin cambiarlos |
| Método no registrado | Import y diccionario correcto en registry.py; nombre YAML exacto |
| Pose fuera de formato | (21,2), float32, finita, índices y píxeles originales |
| Caché de poses incompatible | Mismo estimador/refinador, versiones, RGB, FPS y pesos; no fuerzo reutilización |
| Métrica null | Modo no evaluado o denominador/referencia inexistente; no es cero |
| Avisos EGL/XNNPACK/NORM_RECT | Pueden ser no fatales; compruebo salida y excepciones, no los ignoro si falla la ejecución |
| Cero eventos | Puede ser un fallo de calidad del detector, no de ejecución; reviso trayectoria y GT |

Antes de pedir ayuda, comparto comando, traceback, YAML, commit y metadata. No envío toda la carpeta de DexYCB.

## Flujo individual: evaluar y visualizar un solo video

Cuando quiero probar rápidamente mi método no necesito los tres videos definitivos, DexYCB ni un benchmark. Desde la raíz ejecuto, usando siempre el mismo video original:

```bash
python correr.py --entrada ../PruebaSubirConLaMano.mp4 --config configs/baseline_calibrated.yaml --salida results/cli_original_01
python anotar.py --entrada ../PruebaSubirConLaMano.mp4 --salida results/gt_original_01
python evaluar.py --entrada ../PruebaSubirConLaMano.mp4 --predicciones results/cli_original_01 --referencias results/gt_original_01 --salida results/evaluacion_original_01
python visualizar_video.py --entrada ../PruebaSubirConLaMano.mp4 --predicciones results/cli_original_01 --salida results/prueba_mano.mp4 --indices
```

Anoto sin consultar las predicciones. Marco V/N desde cuadro 0 y en cada transición de visibilidad; el contador debe cubrir todos los cuadros antes de guardar. No necesito diez eventos para una prueba informal. Si Guardar parece no responder, reviso el mensaje inferior y el contador; si estoy en el diálogo de salida, cancelo antes de corregir. El evaluador y el visualizador no ejecutan MediaPipe otra vez. Uso `--mode events` para evaluar solamente eventos o `--mode pose` para evaluar solo poses. El visualizador individual no requiere GT; `visualizar.py` sigue reservado a comparaciones de runs compatibles. Los directorios de evaluación y el MP4 de salida deben ser nuevos. Consulto `event_matches.csv` para localizar TP, FP y FN y revisar el fotograma original sin cambiar las referencias para favorecer el método. Ver [evaluación individual](EVALUATION_GUIDE.md#9-evaluación-individual).
