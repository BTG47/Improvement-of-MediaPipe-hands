# Plan incremental y criterios de aceptación

No ejecutar implementación antes de revisar el contrato. Cada bloque se valida antes de pasar al siguiente; no entregar al equipo hasta cumplir la Definition of Done del MVP. Robustez sintética queda fuera.

| Bloque | Archivos | Criterio de salida |
|---|---|---|
| 1 Entorno/núcleo | environment.yml, requirements.txt, core/{enums,types,interfaces}.py, tests | Instalar entorno único; pruebas tipos e invariantes. |
| 2 Datos | data/{dexycb_index,dexycb_reader,video_reader,image_reader,annotations,splits,validation,queries,grasp_ground_truth}.py, preparar_datos.py | Lectura RGB repetible, auditoría reproduce conteos, splits disjuntos congelados, GT calibrado/versionado. |
| 3 Inferencia | inference/{pipeline,registry,exporter}.py, estimators/mediapipe_estimator.py, events/simple_detector.py, refiners/ | Baselines, reset independiente, contratos completos, exportación exacta. |
| 4 Evaluación | experiments/{metrics,event_matching,evaluator,aggregation,results}.py | Casos matemáticos conocidos, contadores y disponibilidad correcta. |
| 5 Experimentos | experiments/runner.py, benchmark.py, configs/ | Pose/events/full; reutilización segura, fallos explícitos, metadata y comparación compatible. |
| 6 Herramientas | tools/{dataset_inspector,event_annotator,drawing,comparison}.py, anotar.py, visualizar.py, cuatro notebooks | Interacción manual probada, gráficos sobre resultados reales, video sincronizado. |
| 7 Integración MVP | correr.py, LEEME.md, guías, tests E2E | Entrada desconocida video/carpeta sin GT; CPU; baseline dev completo; documentación coherente. |
| 8 Liberación | main, tag v0.1.0-mvp | Equipo instala y extiende sin dependencias esenciales pendientes. |
| 9 Investigación de equipo | ramas por objetivo, configs/experiments | Técnicas, ablaciones, comparaciones y análisis de fallas. |
| 10 Entrega final | final.yaml, E0–E3, ZIP | Configuración congelada, evidencias, reporte IEEE y demo. |

## Plan de pruebas

Pytest: test_types, test_readers, test_dexycb_index, test_splits, test_annotations, test_grasp_ground_truth, test_mediapipe_estimator, test_simple_detector, test_pipeline, test_metrics, test_event_matching, test_aggregation, test_evaluator, test_results, test_exporter, test_tools, test_end_to_end. conftest y fixtures pequeños. Marcadores real_data/model; un solo entorno.

- Tipos: RGB uint8 original, arrays solo lectura, fps válido, pose 21×2 finita o ausente con fuente coherente, evento índice válido, N filas. Rechazar NaN; no recortar predicciones fuera de imagen.
- Lectores: colores conocidos RGB/BGR, reiteración desde 0, acceso aleatorio exacto independiente, errores explícitos, recursos cerrados.
- Splits: 60/20/20, sin intersección, unión completa, 3/1/1 por objeto, balance lateral, cámaras juntas, explorados en dev, rutas portables, reproducibilidad. No regeneración en benchmark.
- GT: trayectoria inmóvil indeterminada, racha sostenida detecta inicio y no confirmación, pico aislado rechazado, huecos, cuaterniones nulos/sentinelas, secuencias cortas, fin sin persistencia. Validación real dev.
- Leakage: pipeline RGB sin anotaciones; cambiar GT no cambia predicciones deterministas pero sí métricas; B sola vs A/reset/B equivalentes; reset también por cámara y refinador.
- Métricas: DR 2/3 con 1 FP y 1 TN; PCK distancias 0,5,10,11 da 75%; ausencias penalizadas global, GT inválido excluido; jitter [0,10,20]=0, [0,20,5]=35, hueco no evaluable; eventos GT42 con 37/47 TP,48 FP+FN, tipo incorrecto FP+FN si ambos evaluables, predicciones 41 y43 dan 1 TP+1 FP. Probar casos donde greedy pierde pares, vacíos, micro/macro y soporte común.
- Resultados: rechazar caché incompatible, registrar config efectiva y fallos, preservar predicciones, no mezclar particiones y condiciones.
- Exportación: nombres exactos, 43/2 columnas, N filas, 42 vacías si ausente, eventos exactos y duplicados preservados, índices válidos.
- GUI: lógica de anotación probada automáticamente; interacción teclado/ventana manual; guardado/recarga, intervalos y errores. Video comparativo sincronizado desde predicciones, no inferencia nueva.
- E2E01 video desconocido sin DexYCB; E2E02 carpeta imágenes; E2E03 baseline dev con GT; E2E04 propios con anotaciones y comparación. Inicialmente fixtures para E2E04, luego videos reales. Registrar pruebas omitidas y motivo; no contarlas como aprobadas.

## Definition of Done de infraestructura

- [ ] Entorno Conda reproducible verificado.
- [ ] Contratos y lectores implementados y probados.
- [ ] DexYCB preparado con manifiestos congelados y referencias válidas/versionadas.
- [ ] Baselines funcionales CPU y diferenciados del oficial.
- [ ] Evaluador matemáticamente verificado.
- [ ] Benchmark pose/events/full y reutilización funcionales.
- [ ] Inspector, anotador, cuatro notebooks y visualizador completos.
- [ ] correr.py funciona con ambas entradas sin datos privilegiados.
- [ ] Pruebas unitarias, integración y E2E aplicables aprobadas; validación manual registrada.
- [ ] Documentación de instalación, contratos, decisiones y ejemplos de extensión verificada.
- [ ] Baseline dev real completo con predicciones reutilizables.
- [ ] Equipo puede trabajar autónomamente; tag MVP solo después de validación.

La mejora de métricas respecto a baseline corresponde al equipo investigador, no es criterio de aceptación de la infraestructura sola.
