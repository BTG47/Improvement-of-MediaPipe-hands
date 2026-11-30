# Inferencia: referencia implementada

El pipeline recibe exclusivamente FrameSource y poses estimadas. No consulta GroundTruth. El llamador cierra la fuente; el pipeline reinicia y cierra los algoritmos por secuencia. Los refinadores deben aislar su estado dentro de refine. La imagen es inmutable: usar frame.image.copy() si se modifica en sitio.

MediaPipe VIDEO, CPU, una mano, umbrales 0.5; sin preprocesamiento adicional. Coordenadas x*ancho, y*alto. Timestamps redondeados a ms y estrictamente crecientes. La confianza de lateralidad no representa confianza espacial. Ver models/README.md para descargar el modelo y registrar su hash.

Detector local original: apertura ||p4-p8||/||p0-p9||, umbral cierre 0.35, apertura 0.65, persistencia 3, pérdida máxima 5 cuadros. La calibración de dev seleccionó cierre 0.50, apertura 0.65, persistencia 2 y max_missing 5 en baseline_calibrated.yaml; baseline.yaml conserva los valores originales. No se incorpora velocidad en esta primera versión: la apertura es la única señal. El estado inicial es UNKNOWN; inicializar no produce eventos. Una pérdida prolongada vuelve a UNKNOWN; no se emite suelta por pérdida. Confirmar una transición fecha su inicio, no la confirmación. No equivale al detector oficial ni acredita contacto con objetos.

## Extensión

Implementar HandPoseEstimator o EventDetector en el directorio correspondiente y añadir una entrada explícita al diccionario de registry.py. Cada constructor acepta sus parámetros YAML. Los refinadores implementan PoseRefiner. No se crean implementaciones mejoradas ficticias. final.yaml sigue siendo provisional del baseline original según el último patch; aún no representa una mejora.

## Comprobación

```bash
python -m pytest tests/ -v
python -m tools.smoke_inference
```

El smoke test usa una vista dev ya explorada; el directorio debe ser nuevo. Genera CSV oficiales y metadatos de poses. No mide DR, PCK ni F1. Los parámetros del detector fueron calibrados sobre dev; E0 full calibrado aún por materializar. El modo events permite recibir poses finales previamente calculadas; el motor experimental valida identidad, procedencia y configuración antes de invocarlo. El callback on_initial_poses permite guardar poses previas al refinamiento.

```bash
python correr.py --entrada video.mp4 --salida results/demo
python correr.py --entrada carpeta_imagenes --salida results/demo_images --fps 30
```

El CLI usa final.yaml por defecto y admite --config, no carga DexYCB ni anotaciones. Los CSV tienen base cero provisional; no incluyen metadatos adicionales. Reutilizar un directorio en correr.py reemplaza sus dos CSV oficiales; usar carpetas distintas para experimentos.

Para integrar un nuevo algoritmo sin editar el baseline, consulta [Objetivo 1](OBJECTIVE_1.md) y [Objetivo 2](OBJECTIVE_2.md).
