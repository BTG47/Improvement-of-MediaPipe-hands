# Hand Manipulation — especificación del proyecto

**Estado:** infraestructura implementada, 95 pruebas locales superadas, baseline de eventos calibrado en dev; candidata a liberación. Equipo de tres integrantes. Entrega y demostración: 2 de diciembre de 2026. Ver [cierre del MVP](docs/MVP_RELEASE.md) para evidencias, calibración y validaciones locales pendientes. Los métodos mejorados aún no están integrados.

## Objetivo y alcance

Sistema monocular RGB offline que mejora MediaPipe Hands y reconoce transiciones de agarre y suelta. Infraestructura modular para experimentar, anotar y evaluar con DexYCB subject-01 y videos de celular. No incluye control de robots, reconstrucción 3D como salida, servidor, base de datos ni entrenamiento obligatorio de un modelo. El MVP de infraestructura incluye todas las herramientas acordadas, no los algoritmos de mejora que corresponden a los compañeros. Robustez sintética es complementaria y queda fuera de la entrega mínima.

## Requerimientos y trazabilidad

Fuente primaria: `Proyecto final.pdf`, secciones 2–6, según la matriz de requisitos conservada del diseño. La siguiente matriz distingue requisitos del enunciado de elecciones locales.

| ID | Requisito del PDF | Implementación / decisión |
|---|---|---|
| R01 | Encontrar mano en más cuadros que MediaPipe original | HandPoseEstimator, DR, D28/D49 |
| R02 | Mejorar ubicación de 21 puntos | PCK@10 px, D26/D29/D51 |
| R03 | Reducir temblor | Jitter px/cuadro², D37/D52 |
| R04 | Marcar cuadros de agarre y suelta | EventDetector y F1 ±5; D30/D38/D53 |
| R05 | `python correr.py --entrada <video o carpeta de imágenes> --salida <carpeta>` | D40/D87/D93; CSV exactos |
| R06 | DexYCB subject-01 y calibration.tar.gz; evaluación oculta con otras personas | Índice y particiones locales D17; no equivalen a test oculto |
| R07 | Tres videos 30–60 s, 30 FPS, cinco objetos caja a caja; buena luz normal, poca luz, rápido; diez eventos manuales por video | D50/D59–D61 |
| R08 | Agarres DexYCB derivados del inicio de movimiento pose_y; sueltas solo en propios | D65–D72 |
| R09 | Al menos tres técnicas del curso, aporte con/sin cada etapa | D76; responsabilidad experimental conjunta |
| R10 | No entrenar en test, no corregir salidas manualmente, CPU | D16/D35/D80/D91 |
| R11 | Videos propios: DR, jitter y F1 | D49–D54; PCK no disponible sin GT |
| R12 | ZIP con código, requirements.txt, LEEME.md, informe IEEE PDF 4–6 páginas, tres videos/anotaciones/CSV, video comparativo y presentación | D85/D87/D96 |
| R13 | Exposición 10 minutos y demo con video nuevo | D87 y pruebas E2E |

Rúbrica: desempeño 30, técnicas/ablación 25, videos 15, reporte 20, código/demo 10. Nivel excelente de desempeño: superar MediaPipe en las tres métricas y superar F1 del detector sencillo por al menos 15 puntos porcentuales. Ranking: 50% mejora objetivo 1 y 50% F1 objetivo 2; fórmula de agregación no especificada. No se implementará una puntuación oficial inventada. Copiar código de otro equipo o corregir predicciones manualmente anula el proyecto. El PDF anuncia evaluador oficial, pero no se dispone de él; el detector geométrico y evaluador locales no son equivalentes verificados.

## Responsabilidades

| Integrante | Trabajo |
|---|---|
| Infraestructura (coordinación y asistencia IA para código) | Contratos, datos, GT, baselines, evaluación, benchmark, herramientas, documentación, pruebas y coordinación de integración. Validación local sobre datos reales por el responsable de infraestructura. |
| Objetivo 1 | Estimador/refinador mejorado, experimentos de cobertura/precisión/estabilidad, ablaciones, configuración, análisis de fallas y contribución al informe. |
| Objetivo 2 | Detector de agarre/suelta, experimentos con predicciones baseline y mejoradas, ablaciones, configuración, análisis de fallas y contribución al informe. |

Los tres coordinan grabaciones, anotaciones, revisión cruzada, informe y demo. No asignamos nombres ni fechas individuales no acordadas. Ambos investigadores pueden crear módulos auxiliares; los cambios del contrato se consensúan. La infraestructura se entrega completa y verificada, no por entregas parciales al equipo.

## Referencias de diseño

- `Proyecto final.pdf` (consigna original, fuente normativa).
- DexYCB: A Benchmark for Capturing Hand Grasping of Objects y suplemento (CVPR 2021); protocolo multivista y formato de datos.
- Toolkit oficial, https://github.com/NVlabs/dex-ycb-toolkit ; ZIP local inspeccionado para `sequence_loader.py`.
- https://dex-ycb.github.io/ ; https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python
- Robustness Evaluation in Hand Pose Estimation Models using Metamorphic Testing (arXiv:2303.04566) y Vision-Based Hand Shadowing for Robotic Manipulation via Inverse Kinematics (arXiv:2603.11383), motivación discutida previamente; no se importan sus métricas como si fueran las del proyecto.

Ver [contrato](docs/CONTRACT.md), [decisiones](docs/DECISIONS.md), [estado](docs/STATE.md) y [plan histórico](docs/archive/2026-11-29/IMPLEMENTATION_PLAN.md). Para trabajar desde cero, [tutorial](docs/TUTORIAL.md).
