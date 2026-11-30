# Objetivo 1 — Cómo mejorar la pose de la mano

Si te toca este objetivo, quiero que te concentres en tres preguntas: ¿cómo detectamos más cuadros visibles?, ¿cómo colocamos mejor los 21 puntos?, ¿cómo reducimos el temblor sin perder precisión? La infraestructura ya mide estas propiedades. No tienes que implementar MediaPipe desde cero.

## 1. Diagnóstico y referencia

Nuestro MediaPipe original usa Tasks VIDEO, CPU, una mano y tres confianzas 0.5. Sobre dev alcanzó DR 88.31%, PCK@10 global 59.00% y jitter 2.940 px/cuadro². Revisa notebook 03 para cámaras difíciles, falsos negativos, PCK por landmark y secuencias con huecos. El punto 9 merece comprobar la correspondencia anatómica antes de atribuir todo el error al modelo. No ajustes contra test ni a partir de una sola cámara.

## 2. Elijo dónde intervenir

| Problema | Punto de extensión | Ideas para investigar (no implementadas) |
|---|---|---|
| Iluminación/contraste | Estimador | Gamma, CLAHE, ecualización |
| Mano pequeña o difícil | Estimador | ROI, escalado, fallback RGB |
| Ruido temporal | Refinador | EMA, Kalman, filtro de trayectoria |
| Huecos breves | Refinador/estimador | Predicción causal o interpolación offline |

Elige técnicas justificadas por errores observados y por el curso. En conjunto debemos medir al menos tres técnicas del curso de forma individual. Cambiar un umbral por sí solo no demuestra una técnica adicional. Una ROI debe obtenerse solo de RGB o poses estimadas.

## 3. Ejemplo práctico A: introducir CLAHE antes de MediaPipe

Ejemplo didáctico de integración, no mejora demostrada. Crea `inference/estimators/clahe_estimator.py`:

```python
"""Ejemplo de preprocesamiento de luminancia para el estimador."""
import cv2
from core import Frame
from .mediapipe_estimator import MediaPipeEstimator

class ClaheEstimator(MediaPipeEstimator):
    """Conserva el ciclo de MediaPipe y modifica solo la luminancia RGB."""
    def __init__(self, clip_limit=2.0, **kwargs):
        super().__init__(**kwargs)
        self.clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))

    def estimate(self, frame):
        lab = cv2.cvtColor(frame.image, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        # No cambia resolución, índice ni timestamp.
        return super().estimate(Frame(frame.index, frame.timestamp_s, rgb))
```

Agrega en `inference/registry.py` (después de definir ESTIMATORS):

```python
from .estimators.clahe_estimator import ClaheEstimator
ESTIMATORS['clahe'] = ClaheEstimator
```

Copia el baseline calibrado:

```bash
cp configs/baseline_calibrated.yaml configs/experiments/pose_clahe.yaml
```

En la copia sustituye `name` por `pose_clahe` y el bloque `estimator` por:

```yaml
estimator:
  method: clahe
  params:
    model_path: models/hand_landmarker.task
    min_hand_detection_confidence: 0.5
    min_hand_presence_confidence: 0.5
    min_tracking_confidence: 0.5
    clip_limit: 2.0
```

Conserva `seed`, `refiner: null` y el detector sencillo calibrado. El código opera en RGB original sin cambiar la geometría. Si cambias tamaño o recortas, debes convertir las coordenadas devueltas al sistema original; no basta con entregar puntos del recorte.

## 4. Ejemplo práctico B: refinamiento temporal causal

Crea `inference/refiners/ema.py` para experimentar con suavizado de poses detectadas. Este ejemplo no recupera huecos, y reinicia la memoria al encontrar ausencia. No promete aumentar DR.

```python
"""Ejemplo de suavizado temporal causal, sin referencias reales."""
import numpy as np
from core import HandPose, PoseRefiner

class EMARefiner(PoseRefiner):
    """Suaviza mediciones consecutivas y conserva su procedencia."""
    def __init__(self, alpha=0.6):
        if not 0 < alpha <= 1:
            raise ValueError('alpha debe pertenecer a (0,1]')
        self.alpha = float(alpha)

    def refine(self, source, poses):
        previous = None
        output = []
        for pose in poses:
            if pose.landmarks is None:
                previous = None
                output.append(pose)
                continue
            points = pose.landmarks.copy()
            if previous is not None:
                points = (self.alpha * points + (1-self.alpha) * previous).astype(np.float32)
            output.append(HandPose(pose.frame_index, points, pose.source,
                                   pose.handedness, pose.confidence))
            previous = points
        return output
```

En registry agrega `from .refiners.ema import EMARefiner` y `REFINERS['ema'] = EMARefiner` después de definir REFINERS. En una nueva copia YAML del baseline o de CLAHE, sustituye `refiner: null` por:

```yaml
refiner:
  method: ema
  params:
    alpha: 0.6
```

Si recuperas huecos, etiqueta PREDICTED o INTERPOLATED según las observaciones usadas. No recuperes indiscriminadamente la mano cuando salió del encuadre. Comprueba FP y errores de trayectoria. Una interpolación que usa el cuadro siguiente es no causal, permitida offline si la declaras.

## 5. Evalúo mi hipótesis

```bash
python benchmark.py --config configs/baseline_calibrated.yaml --mode pose --split dev --limit 1 --output results/pose_base_smoke
python benchmark.py --config configs/experiments/pose_clahe.yaml --mode pose --split dev --limit 1 --output results/pose_clahe_smoke
```

Compara con `compare_runs` según la guía experimental. Para ejecutar en un video independiente:

```bash
python correr.py --entrada videos_propios/buena_luz/video.mp4 --salida results/clahe_video --config configs/experiments/pose_clahe.yaml
```

Para visualizar los runs pose, usa `visualizar.py` con los dos directorios y un ID compartido. Quita `--limit` cuando el smoke funcione. Prueba cada técnica por separado y también la propuesta completa frente a la misma propuesta sin cada técnica. Selecciona en val sin explorar test. Reporta DR directo/recuperado, FP, PCK global/condicionado, jitter y jitter común con soporte. El suavizado puede disminuir jitter y empeorar PCK o retrasar eventos; necesitamos medir ambas cosas.

## 6. Entrega de mi parte

Comparto métodos, configs, tests, tabla de ablación, casos visuales y limitaciones. Para E1 la pose seleccionada se combina con el detector sencillo calibrado; E3 usa el detector del compañero. El nombre final y parámetros se acuerdan al integrar. No modifico baseline ni el evaluador.
