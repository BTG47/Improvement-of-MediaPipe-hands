# Cómo desarrollar dentro de nuestra infraestructura

Mi intención es que cada uno pueda trabajar en su objetivo sin romper el trabajo del otro. No necesitamos escribir un nuevo proyecto ni modificar la evaluación. La arquitectura es modular precisamente para evitar ese problema.

## Mapa mental

```mermaid
flowchart LR
    RGB[Video o imágenes RGB] --> FS[FrameSource]
    FS --> EST[Estimador]
    EST --> REF[Refinador opcional]
    REF --> EV[Detector de eventos]
    EV --> P[SequencePrediction]
    P --> CSV[CSV de entrega]
    P --> E[Evaluator]
    GT[Referencias independientes] --> E
    E --> R[Resultados]
    R --> N[Notebooks y visualizador]
```

El estimador procesa cuadros; el refinador puede usar la trayectoria completa; el detector ve RGB y poses definitivas. Las anotaciones solo entran a investigación/entrenamiento autorizado y evaluación. `benchmark.py` y `correr.py` comparten el pipeline, pero únicamente benchmark consulta referencias. El [contrato](CONTRACT.md) define invariantes y firmas.

| Módulo | Para qué lo uso | ¿Lo modifico? |
|---|---|---|
| `core/` | Frame, HandPose, Event, interfaces | Solo por acuerdo |
| `data/` | Lectores, splits, GT | Solo por acuerdo |
| `inference/estimators/` | Detección por cuadro | Objetivo 1 |
| `inference/refiners/` | Suavizado/recuperación | Objetivo 1 |
| `inference/events/` | Agarre/suelta | Objetivo 2 |
| `inference/registry.py` | Conectar nuevas clases | Ambos, coordinar conflictos |
| `experiments/` | Evaluación, runner y resultados | No para mejorar puntuaciones |
| `configs/experiments/` | Parámetros de cada prueba | Ambos, nombres distintos |
| `tools/`, `notebooks/` | Diagnóstico y evidencia | Extender sin duplicar métricas |
| `configs/final.yaml` | Método que ejecutará el profesor | Integración conjunta |

## Patrón de extensión

1. Creo una clase en el directorio adecuado e implemento su interfaz de `core`.
2. Registro la clase explícitamente en `inference/registry.py` (`ESTIMATORS`, `REFINERS` o `EVENT_DETECTORS`). La clave es el nombre YAML y los `params` se pasan como argumentos al constructor.
3. Copio `configs/baseline_calibrated.yaml` a un nuevo YAML en `configs/experiments/`; cambio únicamente mi método y parámetros, dejo los otros iguales.
4. Escribo tests pequeños para mi lógica y ejecuto `python -m pytest tests/ -q`. Hago smoke en dev, después dev completo y val según la guía experimental.
5. Guardo resultados y explico qué técnica probé, por qué, cuándo falla y cuánto aporta. No prometo una mejora que aún no medí.

Los ejemplos concretos de las dos guías son puntos de partida didácticos, no métodos mejorados ya presentes en el repositorio. No son resultados del equipo. Tenemos libertad de sustituirlos por otras técnicas.

## Contratos imprescindibles

- `Frame.image`: RGB uint8 H×W×3 inmutable. Uso `.copy()` si modifico píxeles. `Frame.index` desde cero; `timestamp_s` relativo. No obtengo anotaciones a partir del ID.
- `HandPose`: 21×2 float32 finitos en píxeles originales, o `None` con `PoseSource.MISSING`. Si recorto/reescalo, invierto la transformación. No recorto por defecto los puntos fuera de imagen. Las coordenadas y la lateralidad son predichas.
- `PoseSource.DETECTED`: medición RGB actual incluso si se suaviza. `PREDICTED`: recuperación sin observación actual usando pasado. `INTERPOLATED`: reconstrucción con observaciones posteriores. La fuente no garantiza calidad. `confidence` opcional no es la confianza de lateralidad.
- `Event`: índice real y `EventType.GRASP`/`RELEASE`. No repito la etiqueta durante todo el agarre. No fuerzo diez eventos ni corrijo predicciones manualmente.
- `reset(info)` por secuencia y cámara, no acumulo estado entre acciones. `finish()`/`close()` liberan recursos según el algoritmo. En refinadores, inicializo todo estado dentro de `refine`.
- Mantengo una pose por cada cuadro, incluso ausente. Declaro si uso futuro de la misma secuencia (offline); no uso otras cámaras, GT, profundidad ni información real del objeto o lateralidad durante inferencia.

## Cómo trabajamos en Git

Cuando se autorice el tag, partimos del mismo `master` y usamos `feature/hand-pose` y `feature/grasp-release`. Cada uno hace commits pequeños y conserva configuraciones y tests. No hacemos una rama por parámetro. Compartimos los cambios a registry antes de integrar y reservamos final.yaml para la selección conjunta. No subimos videos, modelos, datos originales, .env ni resultados masivos. Acordamos cómo distribuir anotaciones y cachés compatibles por separado. Revisamos `git status` antes de un benchmark de evidencia y guardamos commit, YAML y resultados.

## Qué entrego a la integración

Mi rama debe incluir código, tests, YAML completo, una explicación de técnicas (incluida causalidad), runs de dev/val y ablaciones con/sin cada etapa, resultados por grupos relevantes, fallos observados y ejemplos visuales. No necesito cambiar el informe completo por mi cuenta: comparto material verificable para el reporte IEEE y exposición. Para test congelamos métodos primero. Ver [EXPERIMENT_GUIDE](EXPERIMENT_GUIDE.md) y [PROJECT](../PROJECT.md).
