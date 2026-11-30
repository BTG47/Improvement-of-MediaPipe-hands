# Guía de desarrollo del equipo

## Preparación

Activar `hand-manipulation`, verificar `python -m pytest tests/ -q`, preparar datos con `python preparar_datos.py` si falta la caché, conservar el modelo versionado y su hash. Abrir notebooks desde la raíz con `jupyter lab`. Seleccionar kernel del entorno. No guardar salidas pesadas en Git. Los notebooks no ajustan automáticamente algoritmos ni modifican el dataset.

## Objetivo 1: pose

Trabajar en `inference/estimators/` o `inference/refiners/`, implementar `HandPoseEstimator` o `PoseRefiner` del núcleo. Registrar constructor explícitamente en `inference/registry.py`. `reset(info)` reinicia estado por secuencia; `estimate(frame)` recibe RGB inmutable, `finish()` y `close()` completan ciclo. Revisar firmas concretas en `core/interfaces.py`. Salida de 21 puntos float32 en píxeles originales o ausencia completa. Etiquetar DETECTED, PREDICTED o INTERPOLATED según procedencia, no según calidad. No usar GT, profundidad ni metadatos privilegiados. Declarar causalidad de cada técnica. Usar copias YAML de baseline y variar una técnica por ablación. Medir DR, PCK, jitter sobre soporte común y falsos positivos.

## Objetivo 2: eventos

Implementar `EventDetector` en `inference/events/`, registrar constructor en `EVENT_DETECTORS`. `detect(source,poses)` usa RGB y poses predichas, no anotaciones. Reiniciar estado por secuencia. Emitir eventos base cero; no forzar conteo ni convertir pérdidas en sueltas. DexYCB evalúa agarres; videos propios ambos tipos. Calibrar en dev y seleccionar en val. Reutilizar poses mediante `--mode events --reuse-poses results/baseline_dev_01`. El baseline geométrico todavía es provisional; documentar calibración antes de congelar E0 definitivo.

## Experimentos

E0: MP+simple; E1: pose mejorada+simple; E2: MP+eventos mejorados; E3: ambos mejorados. Para comparación conjunta ejecutar los cuatro en modo full, mismos IDs y referencias. Ablaciones individuales con/sin cada técnica; al menos tres técnicas de curso medidas por separado según consigna. No usar test para selección. Reportar métricas micro y macro, soporte, versión local, diferencias y limitaciones. Mantener modelos y datos fuera de Git; conservar resultados y configuraciones.

## Notebooks

01 RGB, máscara, referencias y auditoría; 02 sensibilidad y ventanas temporales; 03 diagnóstico del baseline y landmarks; 04 comparaciones mediante `compare_runs`. Editar IDs y rutas en las celdas señaladas. No asumir equivalencia de evaluador local con oficial. La visibilidad por máscara y la validez geométrica son distintas; verificar visualmente la topología, sincronización y casos ambiguos. Las ocho cámaras no son acciones independientes.

## Integración

Cada compañero trabaja en su rama; cambios a contratos compartidos requieren acuerdo. No modificar baseline para facilitar la comparación. Al integrar, ejecutar pruebas, comprobar `correr.py` con video e imágenes RGB independientes y generar comparación visual. La selección definitiva de `final.yaml` se realiza tras validar propuestas, no antes.
