# Mapa del repositorio vigente

Árbol contrastado con los patches de infraestructura. Los archivos de entorno, manifiestos y configuración calibrada son parte del repositorio local y deben comprobarse antes del tag. Los métodos mejorados se crearán en las ramas del equipo; no existen aún en estos patches.

```text
hand-manipulation/
  LEEME.md / PROJECT.md
  core/              # enums.py, types.py, interfaces.py
  data/              # índice, lectores, annotations, grasp_ground_truth,
                     # splits, validation, queries
  inference/
    pipeline.py / registry.py / exporter.py
    estimators/mediapipe_estimator.py
    refiners/         # punto de extensión
    events/simple_detector.py
  experiments/       # runner, results, evaluator, metrics,
                     # event_matching, aggregation
  tools/             # dataset_inspector, calibrate_grasp, calibrate_events,
                     # smoke_inference, smoke_evaluation, drawing, research
  notebooks/         # 01–04
  configs/
    baseline.yaml / baseline_calibrated.yaml / final.yaml / ground_truth.yaml
    splits/           # dev.json, val.json, test.json
    experiments/      # YAML nuevos del equipo
  models/README.md
  tests/              # tests por bloque
  docs/               # guías vigentes y archive/
  preparar_datos.py / correr.py / benchmark.py / anotar.py / visualizar.py
  evaluar.py / visualizar_video.py
  environment.yml / requirements.txt / .env.example / .gitignore
  datasets/derived/   # caché local
  videos_propios/    # originales y referencias locales
  results/           # ejecuciones y evidencia local
```

`core` no importa modelos ni lectores. Las interfaces se describen en [CONTRACT](CONTRACT.md); los ejemplos de extensión en [DEVELOPMENT_GUIDE](DEVELOPMENT_GUIDE.md). No agregamos dependencias o código de otros objetivos sin coordinación. Conservamos comentarios profesionales en español, docstrings de interfaces/clases y comentarios internos para lógica no obvia.

Git: rama estable (`main` en el último estado local comunicado; comprobar antes del tag), `feature/hand-pose` y `feature/grasp-release` desde el futuro tag `v0.1.0-mvp`. `v1.0.0` corresponderá a la entrega integrada. Código/config/manifiestos/pruebas/docs en Git; datos originales, pesos, .env, videos y resultados pesados por separado. No asumir que una carpeta vacía se conserva al clonar. El ZIP académico sí incluye videos, anotaciones, predicciones, comparación, informe y slides; no incluye DexYCB, entornos ni temporales. Ver requisitos en [PROJECT](../PROJECT.md).
