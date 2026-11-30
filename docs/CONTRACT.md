# Contrato técnico v1.0

Diseño aprobado el 29/11/2026; referencia técnica actualizada al corte funcional. Las interfaces se encuentran implementadas. D01–D96 documentan el diseño; las guías vigentes describen el uso operativo y STATE.md distingue evidencia de pendientes. Las firmas abreviadas omiten detalles internos; el código es autoridad para las firmas exactas.

## 1. Arquitectura y fronteras

```mermaid
flowchart TD
  CLI[correr.py] --> R[Registro y configuración]
  CLI --> S[FrameSource RGB]
  R --> P[InferencePipeline]
  S --> P
  P --> O[SequencePrediction]
  O --> CSV[Exportador oficial]
  B[benchmark.py / ExperimentRunner] --> S
  B --> R
  B --> P
  B --> A[AnnotationSource]
  A --> GT[GroundTruth]
  GT --> E[Evaluator]
  O --> E
  E --> RES[Resultados y agregación]
  RES --> T[Notebooks y visualizador]
```

`core` no importa OpenCV, MediaPipe, data, inference, experiments ni tools. `data` depende de core; `inference` de core; `experiments` coordina data e inference; tools reutiliza módulos existentes. CLI compone componentes. Registry conoce implementaciones concretas; pipeline solo conoce interfaces. Dependencias dirigidas; la frontera de inferencia se mantiene. El evaluador no ejecuta inferencia. Los datos privilegiados (seg, pose_y, pose_m, joint_2d/3d, profundidad, lateralidad real y objeto objetivo) se permiten para investigación/entrenamiento en dev y evaluación autorizada, nunca como entradas de inferencia. No usar otras cámaras para predecir una vista. La frontera es un contrato de uso, no un sandbox de seguridad.

## 2. Tipos públicos (`core/types.py`, `core/enums.py`)

| Tipo | Campos y tipos | Invariantes |
|---|---|---|
| Frame | index:int; timestamp_s:float; image:ndarray | Índice desde 0, timestamp relativo finito no negativo, RGB uint8 H×W×3 original, array de solo lectura; width/height derivados. |
| SequenceInfo | sequence_id:str; fps:float; num_frames:int o None; width:int; height:int | ID único, FPS positivo finito, dimensiones positivas; sin GT, lateralidad ni rutas de anotación. |
| HandPose | frame_index:int; landmarks:ndarray o None; source:PoseSource; handedness:Handedness; confidence:float o None | 21×2 float32 finitos o None; MISSING si y solo si landmarks=None; no recortar coordenadas fuera de imagen; confianza opcional con semántica documentada. |
| Event | frame_index:int; event_type:EventType; confidence:float o None | Transición discreta; índice existente; no forzar alternancia ni número de eventos predichos. |
| SequencePrediction | sequence_id:str; poses:list[HandPose]; events:list[Event] | Exactamente N poses ordenadas 0..N-1 incluso ausentes; eventos conservados, sin GT. |
| FrameAnnotation | frame_index:int; landmarks:ndarray o None; hand_visible:bool o None | Referencia independiente; GT puede tener puntos inválidos individuales. None en visibilidad significa desconocida. |
| GroundTruth | sequence_id:str; frames:list[FrameAnnotation] o None; events:list[Event] o None; evaluated_event_types:frozenset[EventType] | None = referencia no disponible; [] = referencia conocida sin eventos; DexYCB solo GRASP, propios ambos tipos. |

Enumeraciones: PoseSource = MISSING, DETECTED, PREDICTED, INTERPOLATED (valores minúsculos); Handedness = left/right/unknown (predicha, no real); EventType = GRASP='agarrar', RELEASE='soltar'. DETECTED incluye medición visual actual suavizada; PREDICTED recuperación causal sin medición; INTERPOLATED reconstrucción anterior/posterior. Procedencia no garantiza precisión. Confianza de lateralidad de MediaPipe no equivale a precisión de landmarks. Las dataclasses de entrada son frozen; proteger arrays explícitamente, sin modificar arrays compartidos. Copiar cuando una técnica necesite cambiar RGB o poses. GT por punto: interpretar sentinelas y validez independientemente de la visibilidad; decisión exacta de máscara GT pendiente de auditoría.

Orden de landmarks: muñeca 0; pulgar 1–4; índice 5–8; medio 9–12; anular 13–16; meñique 17–20. Verificar correspondencia DexYCB antes de puntuar. Conversión normalizada a píxeles x*W, y*H; invertir recortes, escalas y transformaciones internas antes de entregar la pose. Estado (p.ej. sujetando) persiste; evento solo marca transición. No obligar a los algoritmos a devolver estados.

### Inmutabilidad de imágenes

Frame copia el array a bytes inmutables al construirse. Leer `frame.image` no requiere copia adicional. Para modificar la imagen usar `image = frame.image.copy()`. Esto evita contaminación entre componentes a cambio de una copia inicial por cuadro.

## 3. Interfaces (`core/interfaces.py`)

```python
# Firmas públicas abreviadas.
class FrameSource(ABC):
    def get_info(self) -> SequenceInfo: ...
    def __iter__(self) -> Iterator[Frame]: ...
    def read_frame(self, index: int) -> Frame: ...
    def close(self) -> None: ...

class AnnotationSource(ABC):
    def get_ground_truth(self) -> GroundTruth: ...

class HandPoseEstimator(ABC):
    def reset(self, info: SequenceInfo) -> None: ...
    def estimate(self, frame: Frame) -> HandPose: ...
    def finish(self) -> None: ...
    def close(self) -> None: ...

class PoseRefiner(ABC):
    def refine(self, source: FrameSource,
               poses: Sequence[HandPose]) -> list[HandPose]: ...

class EventDetector(ABC):
    def reset(self, info: SequenceInfo) -> None: ...
    def detect(self, source: FrameSource,
               poses: Sequence[HandPose]) -> list[Event]: ...
    def close(self) -> None: ...

class InferencePipeline:
    def __init__(self, estimator: HandPoseEstimator,
                 event_detector: EventDetector,
                 refiner: PoseRefiner | None = None): ...
    def run(self, source: FrameSource, *, mode="full",
            cached_poses=None, on_initial_poses=None) -> SequencePrediction: ...
    def close(self) -> None: ...

class Evaluator:
    def evaluate(self, prediction: SequencePrediction,
                 ground_truth: GroundTruth, *, mode="full") -> SequenceMetrics: ...
```

Los métodos principales de cada ABC son abstractos; finish/close de estimador y close de detector pueden ser no-op por defecto. Una nueva iteración comienza en 0 y read_frame no modifica una iteración activa. No almacenar todas las imágenes automáticamente. El pipeline obtiene info, reinicia estimador y detector, procesa todos los cuadros en orden, finaliza estimación, refina opcionalmente, valida N poses y luego detecta eventos sobre RGB y poses definitivas. El refinador no debe conservar estado de otra secuencia: recrearlo o reiniciarlo explícitamente. Recursos liberados también si hay error. No corregir eventos duplicados ni omitir cuadros. Modo pose omite eventos; modo events puede usar poses almacenadas; full ejecuta ambos. La implementación comparte lógica de orquestación sin duplicar inferencia. Causal = solo observaciones hasta t; no causal = permite futuro de la misma secuencia offline, se declara. No usar GT futuro ni otras grabaciones.

## 4. Datos reales e índice

Auditoría local aportada por usuario: 100 grabaciones, 8 cámaras cada una, 800 secuencias, 7,270 instantes físicos, 58,160 imágenes RGB y otras tantas de profundidad, 58,160 anotaciones por cuadro más 100 pose.npz, 100 meta.yml. 68–76 cuadros, media 72.7; 50 grabaciones por lateralidad; 20 objetos objetivo con cinco grabaciones cada uno (IDs 1–18, 20,21). Cero inconsistencias de nombres según auditoría, no equivale a decodificación completa.

```text
20200709-subject-01/
  20200709_141754/
    meta.yml
    pose.npz
    836212060125/
      color_000000.jpg
      aligned_depth_to_color_000000.png
      labels_000000.npz
      ...
```

Seriales observados: 836212060125, 839512060362, 840412060917, 841412060263, 932122060857, 932122060861, 932122061900, 932122062010. Recording = acción física, Sequence = una vista. Identificadores compuestos de sujeto/grabación/cámara; manifiestos contienen grabaciones, nunca rutas absolutas. `DEXYCB_ROOT` en .env; convención raíz: directorio padre del sujeto y calibration/; documentar y validar. Índice usa meta.yml: serials, num_frames, ycb_ids, ycb_grasp_ind, mano_sides, extrinsics, mano_calib. No asumir objetos consecutivos ni N constante. target_id = ycb_ids[ycb_grasp_ind]. Lectura RGB abre solo color; anotaciones abren NPZ bajo demanda con allow_pickle=False. Validar metadatos, índices, duplicados, dimensiones, archivos faltantes y errores de decodificación; no sustituir o excluir silenciosamente.

| Archivo/matriz | Shape/tipo observado | Uso |
|---|---|---|
| labels/seg | (480,640) uint8 | ID 255 mano, 0 fondo; visibilidad separada de landmarks |
| labels/joint_2d | (1,21,2) float32 | Eliminar eje de mano; GT PCK; [-1,-1] observado en ausencia |
| labels/joint_3d | (1,21,3) float32 | Investigación opcional |
| labels/pose_m | (1,51) float32 | Investigación opcional |
| labels/pose_y | (Nobj,3,4) float32 | Pose por cámara; investigación/contraste |
| pose.npz/pose_y | (Nframes,Nobj,7) float32 | Trayectoria global para GT |
| pose.npz/pose_m | (Nframes,1,51) float32 | Investigación opcional |

El toolkit local `sequence_loader.py` confirma q=(x,y,z,w) y t=últimos tres componentes. Importante hallazgo adicional: el visor oficial excluye el vector identidad con traslación cero `[0,0,0,1,0,0,0]`; no basta comprobar norma del cuaternión. Verificar semántica de este sentinela y tratarlo como inválido para GT si corresponde. Unidades de traslación y correspondencia temporal exacta por verificar. La superposición del cuadro 36 de 20200709_141754 mostró alineación razonable de máscara y puntos; falta confirmar todos los índices anatómicos.

## 5. Particiones y GT

Dev 60 grabaciones /480 vistas; val 20/160; test 20/160. Cada objeto: 3/1/1. Cada partición balanceada izquierda/derecha 30/30,10/10,10/10. Diez objetos con mayoría izquierda, diez derecha; para cada objeto reservar una grabación de cada lado entre val y test, repartir orientación de val de modo global 10/10; resto dev. Semilla 42, selección reproducible sin resultados de modelos. Forzar en dev 20200709_141754 (RGB, anotaciones y trayectoria explorados); 20200709_150906 también se propone reservar por metadatos revisados, aunque solo metadatos no constituyen por sí solos fuga de resultados. Validar restricciones y congelar manifiestos una vez generados. No regenerar en benchmark. Dev permite entrenamiento y ajuste, val selección, test solo evaluación congelada con --confirm-test; acceso físico no bloqueado. El test local de un sujeto no prueba generalización entre personas.

GT: leer pose.npz una vez por grabación; seleccionar objeto objetivo; validar poses; calcular norma de diferencia de traslación consecutiva. Buscar primera racha de k desplazamientos >= umbral tau, devolver índice inicial, no el de confirmación. No cruzar huecos inválidos. Calibrar tau y k en dev, no en función de predicciones. Desplazamiento acumulado y rotación son diagnósticos; no obligatorios en MVP. Se congeló umbral 0.003 en unidades originales y persistencia 3 tras calibración dev (ver DATA_SETUP); cuadro 36 fue una observación preliminar, no referencia definitiva verificada. Si no hay referencia identificable, registrar indeterminada (no []); informar cantidad, evaluar pose si procede y no puntuar F1 de esa referencia. Un evento físico por grabación, proyectado a las vistas tras verificar sincronización. Guardar grasp_events.csv con sujeto/grabación, cuadro, evento y disponibilidad explícita (formato interno), metadata.json con versión, configuración y huella de entradas. `configs/ground_truth.yaml` separado. Preparación explícita: validar manifiestos, generar caché local; benchmark rechaza caché ausente o incompatible. Auditoría --inspect-only no genera splits/GT.

## 6. Baselines

MediaPipe Hand Landmarker modelo hand_landmarker.task, VIDEO, CPU, una mano, confianza de detección/presencia/tracking 0.5 cada una (valores implementados). Sin gamma, CLAHE, resize externo, suavizado ni recuperación adicional. Convertir a mp.Image, timestamp en ms estrictamente creciente, recrear instancia al reset si no hay reset interno. Convertir coordenadas a píxeles; DETECTED o MISSING. Congelar versión y archivo del modelo (hash). No degradar artificialmente baseline.

Detector local calibrado, no oficial: máquina de estados FREE/HOLDING/UNKNOWN, apertura relativa ||p4-p8||/||p0-p9|| (la versión implementada no incorpora velocidad). Histéresis con umbrales distintos y persistencia; ausencia breve mantiene estado, prolongada pasa a UNKNOWN; no emitir transición por pérdida ni por reinicialización sin evidencia. Evitar división por cero. Umbrales originales cierre 0.35, apertura 0.65, persistencia 3 y ausencia máxima 5; calibrados 0.50, 0.65, 2 y 5. Se mantienen ambos YAML. Limitación: landmarks solos no acreditan proximidad a objeto; no afirmar que reproduce baseline oficial de detención junto al objeto. Algoritmo mejorado libre. No usar número esperado de eventos para reparar resultados.

## 7. Evaluación local

| Métrica | Definición y condiciones |
|---|---|
| DR (%) | 100 TP/(TP+FN) en cuadros con visibilidad real conocida. Pose disponible incluye recuperación; reportar detección visual directa, FP/TN y cobertura de salida por separado. Visibilidad desconocida fuera del denominador. |
| PCK global (%) | 100 puntos válidos con predicción a distancia euclidiana <=10 px / total GT válido. Predicción ausente cuenta como incorrecta; GT inválido excluido. |
| PCK condicionado (%) | Mismo numerador / GT válido en cuadros con pose disponible. Complementario; no sustituye al global. |
| Jitter | Media de norma de p[t+1]-2p[t]+p[t-1] sobre puntos y tripletas consecutivas válidas, px/cuadro². No unir huecos ni asignar cero a ausencias; contar soporte y comparar intersección de soportes de ambos métodos. No interpretar menor jitter sin PCK/DR. |
| Eventos | Por secuencia y tipo evaluable: emparejar uno a uno dentro de ±5 cuadros, maximizar número de pares y luego minimizar suma de error absoluto. TP=pares, FP=predicciones restantes, FN=referencias restantes. Precision=TP/(TP+FP), Recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN). Duplicados penalizados. |

DexYCB evalúa agarre únicamente; preservar sueltas predichas pero excluirlas del F1 allí. Propios evalúan ambos tipos, reportar F1 por tipo y conjunto, DR y jitter; PCK no disponible. Métricas sin denominador = None/null; F1 cero si hay referencias y ninguna acertada. Contadores y sumas permiten micro-average principal, macro por secuencia complementario (excluir indefinidos y contar exclusiones). Desgloses cámara/objeto/grabación. Ocho cámaras correlacionadas; no ocho acciones independientes. Comparar mismos IDs, entradas, GT, versión y parámetros de evaluación. Diferencias porcentuales en pp y relativas; jitter reducción positiva = baseline-candidato; relativo indefinido cuando baseline cero. No inventar ranking oficial. Guardar predicciones crudas para eventual reevaluación.

## 8. Experimentos, resultados y configuración

Registro explícito de constructores por nombre para estimadores, refinadores y detectores. YAML selecciona método y params; rechazar desconocidos o inválidos. `baseline.yaml` histórico y `baseline_calibrated.yaml` de referencia común; `final.yaml` inicialmente puede apuntar al baseline y debe indicar que no es sistema mejorado; actualizar solo tras selección. `seed:42` fijada. No plugins dinámicos ni framework general de búsqueda; el calibrador específico de eventos prueba una rejilla fija.

```bash
python benchmark.py --config configs/baseline_calibrated.yaml --split dev --mode full
python benchmark.py --config configs/experiments/pose.yaml --split dev --mode pose
python benchmark.py --config configs/experiments/events.yaml --split dev --mode events --reuse-poses results/baseline_dev_01
python benchmark.py --config configs/final.yaml --split test --confirm-test
python benchmark.py --config configs/final.yaml --dataset own
```

Argumentos acordados: --config, --dataset, --split, --mode, --limit, --reuse-poses, --output, --confirm-test. Predeterminado dev, full y DexYCB. Pruebas rápidas registrar IDs; --limit cuenta grabaciones completas para DexYCB, no cortar cámaras. Comparaciones parciales solo con igual subconjunto. Resultados: directorio único por run, config.yaml efectivo, metadata.json, metrics.json, per_sequence.csv, execution.log, predictions/<sequence_id>/{puntos.csv,eventos.csv,pose_metadata.csv}. Preservar poses iniciales si se refina para ablaciones. pose_metadata: cuadro,source,handedness,confidence. Metadata: run_id, dataset/split/IDs, condición de entrada, hash manifiesto/config/modelo/GT, versión evaluador, commit+dirty, versiones dependencias, seed, tiempo, status running/completed/failed, errores y conteos. Fallo detiene run; parciales solo depuración. Reutilizar poses solo si se verifica identidad de entrada y configuración de origen, índices, resolución y condiciones; no usar GT como predicciones. No sobreescribir runs.

Ablaciones: YAML con/sin cada técnica, mismo conjunto y configuración restante; incremental adicional, no sustituye ablación. Matriz E0 MP+simple, E1 pose mejorada+simple, E2 MP+eventos mejorados, E3 ambos mejorados. Primero dev/val, congelar antes de test. Robustez fotométrica/desenfoque opcional mediante FrameSource decorador; fuera MVP.

## 9. Herramientas y formato oficial

`preparar_datos.py --inspect-only`: dataset_summary.json, recordings.csv; `preparar_datos.py`: validar índice/splits y preparar GT versionado. `queries.py`: get_samples, get_grasp_events, get_frame_window, get_dataset_summary; acceso dev por defecto. `anotar.py` OpenCV, ventana redimensionable, botones, lista y línea temporal interactivos, H ayuda, +/− tamaño: espacio play/pause, flechas ±1, A/D ±10, G/S eventos, N/V visibilidad, U undo, Enter guardar, Esc salir; abrir/editar/guardar sin predicciones. Validar índices, duplicados y conteo, intervalos inclusivos completos sin solapamiento; avisar cambios sin guardar. CSV eventos_gt `cuadro,evento`; visibilidad_gt `inicio,fin,visible`. Agarre = primer movimiento por agarre efectivo; suelta = deja de sujetar; visible = parte reconocible en imagen. Revisión cruzada sin predicciones. Misma persona/cámara/objetos si viable; 30 FPS, 30–60 s, cinco objetos, no cortes; tres condiciones exigidas.

Notebooks: 01 estructura, RGB/GT/máscara/estadísticas; 02 trayectoria, movimiento/rotación/ventanas de evento; 03 diagnóstico baseline, huecos, error por landmark y desgloses; 04 comparación, ablaciones y soporte común. Reutilizan módulos, no métricas independientes. Visualizador usa predicciones guardadas y mismo RGB/índice, etiqueta procedencia y eventos, GT opcional en análisis. `drawing.py` común. `visualizar.py --baseline results/baseline_dev_01 --candidate results/improved_001 --sequence own/buena_luz --output comparison.mp4` (runs propios compatibles). Rechazar incompatibilidades. No dibujar sobre original compartido.

`correr.py --entrada <video o carpeta> --salida <carpeta>` usa final.yaml por defecto (opción --config para experimentos independientes), sin DexYCB, anotaciones, caché ni GUI. VideoReader conserva orden decodificado y timestamps; ImageReader orden natural y FPS 30 configurable por --fps. Exportación `puntos.csv`: cabecera cuadro,x0,y0,...,x20,y20 (43 columnas reales, sin elipsis), N filas datos; ausencia 42 campos vacíos; coordenadas originales finitas sin recorte. `eventos.csv`: cuadro,evento; preservar duplicados, orden temporal, strings agarrar/soltar. Índice interno 0; base de exportación localizada, provisional 0 hasta confirmación oficial. No columnas extra. Modelos CPU disponibles localmente y ruta portable; no depender de descarga durante demo.


## Estado de las convenciones

Las decisiones empíricas están fijadas para esta versión local, no certificadas por el evaluador oficial. Los manifiestos y el GT están preparados; no regenerarlos para ajustar resultados. Ver [evaluación](EVALUATION_GUIDE.md), [estado](STATE.md) y [cierre](MVP_RELEASE.md). El contrato original se conserva en archive. No se considera demostrado el rendimiento del sistema mejorado.
