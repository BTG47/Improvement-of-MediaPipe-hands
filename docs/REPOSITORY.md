# Organización del repositorio (prevista)

```text
hand-manipulation/
├── PROJECT.md
├── core/{__init__,enums,types,interfaces}.py
├── data/{__init__,dexycb_index,dexycb_reader,video_reader,image_reader,annotations,grasp_ground_truth,splits,validation,queries}.py
├── inference/
│   ├── {__init__,pipeline,registry,exporter}.py
│   ├── estimators/{__init__,mediapipe_estimator,improved_estimator}.py
│   ├── refiners/__init__.py
│   └── events/{__init__,simple_detector,improved_detector}.py
├── experiments/{__init__,runner,evaluator,metrics,event_matching,aggregation,results}.py
├── tools/{__init__,dataset_inspector,event_annotator,drawing,comparison}.py
├── notebooks/
│   ├── 01_explore_dexycb.ipynb
│   ├── 02_explore_grasp_events.ipynb
│   ├── 03_baseline_analysis.ipynb
│   └── 04_experiment_comparison.ipynb
├── configs/
│   ├── baseline.yaml
│   ├── final.yaml
│   ├── ground_truth.yaml
│   ├── experiments/
│   └── splits/{dev,val,test}.json
├── datasets/derived/
├── videos_propios/{buena_luz,poca_luz,movimiento_rapido}/
├── models/README.md
├── results/
├── tests/
├── docs/
├── correr.py
├── benchmark.py
├── preparar_datos.py
├── anotar.py
├── visualizar.py
├── environment.yml
├── requirements.txt
├── .env.example
├── .gitignore
└── LEEME.md
```

Llaves indican varios archivos/directorios, no nombres literales. improved_estimator/improved_detector son puntos de extensión, no mejoras ya hechas. Todos los paquetes incluyen __init__.py. robustez.py opcional, no en MVP. Comentarios profesionales en español, encabezado breve por archivo, docstrings en interfaces/clases/funciones relevantes y comentarios internos solo para lógica no evidente.

Git: main estable, feature/hand-pose y feature/grasp-release; feature/infrastructure opcional. Tag v0.1.0-mvp después de verificar; v1.0.0 al integrar entrega. No una rama por experimento. Contrato común consensuado antes de cambios. Compartir código, configuraciones, manifests, pruebas, docs, anotaciones manuales y resúmenes seleccionados; excluir dataset original, cachés, modelos pesados, videos, resultados masivos y .env personal. ZIP Blackboard distinto: sí incluye videos, CSV, evidencias, informe y slides; no DexYCB, entornos ni temporales. Asegurar modelos disponibles conforme a licencia e instrucciones para demo sin red.
