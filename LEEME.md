# Hand Manipulation — empecemos a trabajar

**Estado al 29 de noviembre de 2026:** terminamos la implementación de la infraestructura y validamos 95 pruebas en el entorno local. Aún no hemos integrado las mejoras de los dos objetivos ni creado el tag de liberación. Entrega académica: 2 de diciembre.

Construí esta infraestructura para que podamos investigar sin que cada integrante tenga que escribir su propio lector, evaluador o exportador. Si quieres mejorar un algoritmo, céntrate en tu módulo: el resto del sistema se encarga de ejecutar, medir y guardar resultados. No necesitas leer todo el código antes de empezar.

## Ruta de lectura

| Si quiero… | Leo… |
|---|---|
| Instalar, probar un video y hacer mi primer experimento | [Tutorial paso a paso](docs/TUTORIAL.md) |
| Entender qué archivos y clases debo tocar | [Guía de desarrollo](docs/DEVELOPMENT_GUIDE.md) |
| Mejorar MediaPipe | [Objetivo 1](docs/OBJECTIVE_1.md) |
| Detectar agarres y sueltas | [Objetivo 2](docs/OBJECTIVE_2.md) |
| Medir y comparar mis cambios | [Experimentos](docs/EXPERIMENT_GUIDE.md) |
| Entender y defender las métricas | [Evaluación y metodología](docs/EVALUATION_GUIDE.md) |
| Grabar, anotar y visualizar | [Anotación](docs/ANNOTATION_GUIDE.md) |
| Saber qué falta para entregar | [Estado](docs/STATE.md) y [cierre](docs/MVP_RELEASE.md) |
| Consultar requisitos, arquitectura y acuerdos | [Proyecto](PROJECT.md), [contrato](docs/CONTRACT.md), [decisiones](docs/DECISIONS.md) |

## Prueba rápida (con entorno y modelo preparados)

```bash
conda activate hand-manipulation
python -m pytest tests/ -q
python correr.py --entrada "ruta/a/video_original.mp4" --salida results/demo_01 --config configs/baseline_calibrated.yaml
```

Sustituye la ruta por tu video. `correr.py` produce dos CSV, no un video dibujado ni métricas. Si quieres medir rendimiento necesitas referencias y `benchmark.py`. Para ver las predicciones de dos experimentos usa `visualizar.py`.

## Referencia común

Conservamos `baseline.yaml` como referencia histórica. Usaremos `baseline_calibrated.yaml` (MediaPipe original + detector sencillo calibrado en dev) para E0/E1. `final.yaml` sigue siendo provisional hasta integrar nuestros métodos. No cambiemos el baseline para mejorar artificialmente una comparación. Las métricas locales no son una certificación del evaluador oficial.

**Reglas comunes:** no usar GT durante inferencia, no ajustar con test, no corregir CSV predichos a mano, no subir datos/modelos/cachés pesadas a Git. Todos los resultados deben poder rastrearse a una configuración, entrada y versión del código.

Los documentos de diseño y las versiones anteriores se conservan en [archivo histórico](docs/archive/README.md). Para trabajar, utilicemos las guías vigentes de arriba.

## Pruebas rápidas sobre un video

Además del benchmark completo tenemos un flujo individual: `correr.py` predice, `anotar.py` genera referencias, `evaluar.py` calcula métricas sobre los CSV y `visualizar_video.py` dibuja las predicciones sin volver a ejecutar el modelo. Podemos evaluar solo pose o solo eventos. Consulta el [tutorial](docs/TUTORIAL.md#flujo-individual-evaluar-y-visualizar-un-solo-video) y la [guía de evaluación](docs/EVALUATION_GUIDE.md#9-evaluación-individual). El visualizador comparativo `visualizar.py` conserva su responsabilidad original.
