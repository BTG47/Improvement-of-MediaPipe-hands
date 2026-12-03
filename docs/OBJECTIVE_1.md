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


## 6. Estado experimental local

Se reprodujo el baseline E0 completo en dev: DR 88.3138616%, PCK@10 global 59.0032085% y jitter 2.9383502.

| Variante | DR | PCK@10 | Jitter | Resultado |
|---|---:|---:|---:|---|
| E0 MediaPipe | 88.3139% | 59.0032% | 2.938350 | Referencia |
| CLAHE 2.0, mosaico 8×8 | 82.0% (una grabación) | 49.9622% (una grabación) | 3.142543 (una grabación) | Ninguna mejoría |
| EMA alpha 0.6 | 88.3139% | 53.2862% | 1.716111 | Mejora de jitter; pérdida espacial |
| EMA alpha 0.9 | 88.3139% | 58.7793% | 2.569937 | Mejora parcial; PCK ligeramente inferior |

La primera configuración candidata fue EMA causal de una sola pasada con `alpha: 0.9`. No recupera huecos ni usa GT. Su resultado fue parcial, por lo que se continuó la búsqueda.

### Selección en val

Sobre las 20 grabaciones de `val`, EMA 0.9 quedó sin cambios en DR respecto al baseline (88.3138616% frente a 88.3138616%) y con PCK@10 global 56.7288159% frente a 56.9917880%. El jitter global pasó de 2.8141147 a 2.4690856 y el jitter sobre el soporte común pasó de 2.8141147 a 2.4690856, una mejora favorable de 12.2606612%.

La variación de PCK fue una reducción de 0.2629721 puntos porcentuales. Por tanto, EMA 0.9 no superó simultáneamente las tres métricas y no se seleccionó como candidato definitivo. CLAHE y EMA 0.6 permanecen documentados como ablaciones negativas o parciales.

### Candidata seleccionada: confianza reducida y EMA

La búsqueda añadió corrección gamma y variaciones de confianza de MediaPipe. Gamma 1.1 mejoró la grabación de smoke, pero no superó el dev completo. Reducir las tres confianzas a 0.3 mejoró cobertura y PCK en smoke, mientras EMA causal con `alpha: 0.95` corrigió parte del jitter.

La combinación configurada como `pose_candidate_conf03_ema095` alcanzó:

| Split | Métrica | E0 | Candidato | Diferencia |
|---|---|---:|---:|---:|
| dev | DR | 88.3139% | 90.4180% | +2.1042 pp |
| dev | PCK@10 | 59.0032% | 59.3788% | +0.3756 pp |
| dev | Jitter soporte común | 2.917416 | 2.716722 | -0.200694 |
| val | DR | 85.3110% | 88.6722% | +3.3612 pp |
| val | PCK@10 | 56.9918% | 57.6710% | +0.6792 pp |
| val | Jitter soporte común | 2.799123 | 2.631403 | -0.167720 |

Esta es la primera variante que supera las tres métricas en dev y val. Se congela antes de test. Sus parámetros son: detección/presencia/tracking 0.3 y EMA alpha 0.95. El detector sencillo permanece sin cambios.

### Evaluación test congelada

| Métrica | E0 test | Candidato test | Diferencia |
|---|---:|---:|---:|
| DR | 87.0530% | 88.5883% | +1.5353 pp |
| PCK@10 | 57.6511% | 57.9095% | +0.2584 pp |
| Jitter soporte común | 2.746732 | 2.562740 | -0.183991 |

El candidato conserva la mejora en las tres métricas sobre test. No se modificaron parámetros después de val.
