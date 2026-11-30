# Objetivo 2 — Cómo mejorar los eventos de agarre y suelta

Si te toca este objetivo, quiero que puedas experimentar sin repetir MediaPipe cada vez. El detector recibe RGB y las poses estimadas de una secuencia completa; tú decides qué señales extraer y cómo inferir transiciones.

## 1. Entender el baseline

El detector `SimpleEventDetector` usa apertura relativa a = distancia(p4,p8) / distancia(p0,p9). P4 es punta del pulgar, p8 punta del índice, p0 muñeca y p9 base del medio. El denominador normaliza aproximadamente el tamaño de mano; si es casi cero, la observación se trata como ausente. Si a <= cierre propone HOLDING; si a >= apertura propone FREE; entre ambos no hay nueva evidencia de transición. Confirma después de k cuadros consecutivos, fecha el primer cuadro de esa racha, inicializa UNKNOWN sin emitir eventos y vuelve a UNKNOWN cuando supera max_missing. Perder la mano no significa soltar.

El baseline original (0.35, 0.65, k=3, max_missing=5) produjo F1 0.159864 en dev. Probamos 42 combinaciones sobre las mismas poses y seleccionamos (0.50, 0.65, k=2, max_missing=5) con F1 0.232092. Conservamos ambas configuraciones. Este detector no ve contacto real con objetos, tiene bajo recall y no es el baseline oficial. La calibración DexYCB solo evalúa agarres, no sueltas.

## 2. Ideas de investigación

Podemos usar distancias entre dedos, ángulos articulares, velocidad de muñeca, cambios de apertura, persistencia temporal, clasificadores kNN/SVM o análisis RGB de proximidad a objetos. No tenemos obligación de entrenar un modelo. Si usamos aprendizaje supervisado, generamos etiquetas y características de entrenamiento en dev, elegimos en val y congelamos antes de test. Los parámetros no se adaptan al ID del objeto o a la lateralidad GT. No usamos la trayectoria real del objeto para producir eventos.

## 3. Ejemplo de extensión: apertura de dos dedos

Ejemplo didáctico, no mejora validada. Queremos comparar una señal adicional (distancia pulgar–medio) con la señal original. Para no alterar el baseline creamos `inference/events/two_finger_detector.py`:

```python
"""Ejemplo de detector geométrico con apertura de dos dedos."""
import numpy as np
from core import EventDetector, Event, EventType

class TwoFingerDetector(EventDetector):
    """Detecta cambios persistentes de estado, sin acceder a GT."""
    def __init__(self, close_threshold=0.5, open_threshold=0.65,
                 persistence=2, max_missing=5):
        if not 0 < close_threshold < open_threshold:
            raise ValueError('Umbrales inválidos')
        if type(persistence) is not int or persistence < 1 or type(max_missing) is not int or max_missing < 0:
            raise ValueError('Persistencia o ausencia inválida')
        self.close_threshold = close_threshold
        self.open_threshold = open_threshold
        self.persistence = persistence
        self.max_missing = max_missing
        self.info = None

    def reset(self, info):
        self.info = info

    def detect(self, source, poses):
        if self.info != source.get_info():
            raise ValueError('Falta reset de secuencia')
        state, pending, count, missing = 'unknown', None, 0, 0
        events = []
        for i, pose in enumerate(poses):
            if pose.frame_index != i:
                raise ValueError('Índice incorrecto')
            p = pose.landmarks
            scale = np.linalg.norm(p[0]-p[9]) if p is not None else 0
            if scale <= 1e-6:
                missing += 1
                pending, count = None, 0
                if missing > self.max_missing:
                    state = 'unknown'
                continue
            missing = 0
            # Cambio experimental: media de dos aperturas.
            a = (np.linalg.norm(p[4]-p[8]) + np.linalg.norm(p[4]-p[12])) / (2*scale)
            candidate = ('holding' if a <= self.close_threshold else
                         'free' if a >= self.open_threshold else None)
            if candidate is None or candidate == state:
                pending, count = None, 0
                continue
            if pending != candidate:
                pending, count = candidate, 0
            count += 1
            if count >= self.persistence:
                if state != 'unknown':
                    kind = EventType.GRASP if candidate == 'holding' else EventType.RELEASE
                    events.append(Event(i-self.persistence+1, kind))
                state, pending, count = candidate, None, 0
        return events
```

Agrega el import y registro después de definir EVENT_DETECTORS:

```python
from .events.two_finger_detector import TwoFingerDetector
EVENT_DETECTORS['two_finger'] = TwoFingerDetector
```

Copia `configs/baseline_calibrated.yaml` a `configs/experiments/events_two_finger.yaml`; cambia `name` a `events_two_finger` y sustituye exclusivamente:

```yaml
event_detector:
  method: two_finger
  params:
    close_threshold: 0.5
    open_threshold: 0.65
    persistence: 2
    max_missing: 5
```

Los números iniciales son ejemplos, no parámetros optimizados para la nueva característica. Ajusta únicamente en dev. Para una técnica que necesita RGB, `source` es reiterable; puedes recorrerlo o llamar a `read_frame(i)` sin alterar otra iteración. No tienes acceso a GroundTruth en detect. Si el detector mantiene estado o un clasificador, reinícialo/cárgalo en reset y libera recursos en close; declara las dependencias y hashes de pesos adicionales.

## 4. Pruebo sin repetir la pose

```bash
python benchmark.py --config configs/baseline_calibrated.yaml --split dev --mode events --limit 1 --reuse-poses results/baseline_dev_01 --output results/events_base_smoke
python benchmark.py --config configs/experiments/events_two_finger.yaml --split dev --mode events --limit 1 --reuse-poses results/baseline_dev_01 --output results/events_two_finger_smoke
```

Si no tengo la caché original completa, la genero según [EXPERIMENT_GUIDE](EXPERIMENT_GUIDE.md) o utilizo una compatible compartida. El runner comprueba la firma de pose: no cambio estimator, refiner, seed, modelo ni versiones para reutilizar. Puedo cambiar detector. La caché puede contener más IDs que mi subconjunto; no puede faltar ninguno solicitado. Comparo dos runs events, no uno events con full. DR/PCK/jitter serán null por diseño. Para evaluar dev completo quito `--limit`. Para val genero primero una caché val independiente. No reutilizo dev para val.

## 5. Evalúo agarre y suelta

DexYCB tiene una referencia de agarre por vista; no evalúa sueltas. Examino precision, recall, F1 por tipo evaluado y error temporal de aciertos. Los eventos de suelta sí se guardan pero no se puntúan allí. En propios necesitamos ambos eventos y revisión manual independiente. Si usamos propios para ajuste, dejamos de presentarlos como prueba independiente. No fuerzo alternancia ni cantidad de eventos, ni convierto ausencia de mano en suelta.

## 6. Entrega e integración

Comparto código, configuración, pruebas de estados/huecos/umbrales, F1 y ablaciones, ejemplos de falsos positivos y omisiones. Para E2 ejecutamos MP original + detector mejorado; E3 usa exactamente el mismo detector con la pose del compañero. Si cambia la pose, la distribución de las características puede cambiar. No reajustamos sobre test. Las cuatro ejecuciones finales de la matriz deben ser full y compatibles. No afirmamos haber mejorado la suelta hasta medirla en propios.
