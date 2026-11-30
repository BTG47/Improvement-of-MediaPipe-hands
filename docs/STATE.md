# Estado vigente — 29/11/2026

**Corte funcional de infraestructura, previo a tag.** No es el estado del proyecto académico completo. La implementación se terminó y el usuario reporta 95 pruebas aprobadas. Los dos métodos mejorados aún corresponden al equipo investigador.

| Bloque | Evidencia | Estado |
|---|---|---|
| Entorno/core | Conda Python 3.11.18, tipos y lectores probados | Validado localmente |
| Datos | Auditoría estructural, splits 60/20/20, GT 0.003/3 | Preparado; auditoría semántica pendiente |
| Inferencia | MediaPipe CPU real; smoke 72 cuadros, 60 poses | Validado |
| Evaluación | local-v1, casos matemáticos y benchmark real | Validado local, no oficial |
| Motor | 8 vistas y 480 vistas completas, reutilización 2.85 s con contadores idénticos | Validado |
| Herramientas | 4 notebooks, anotador UI v2, visualizador; usuario confirmó funcionamiento base y visualizador | Implementado; ejecución completa notebooks/UI v2 no confirmada explícitamente |
| Calibración | 42 configuraciones, 480 vistas dev; candidato 15, F1 0.232092 | Selección validada; E0 full pendiente |
| CLI | 72 cuadros MP4 comparativo, sin excepción; tests sintéticos video/carpeta | Video original ejecutado; carpeta RGB real pendiente |
| Documentación | Reorganización actual | Revisar antes de tag |

## Evidencia numérica

`baseline_dev_01`: 34,944 cuadros, DR 88.3077%, PCK 59.0035%, jitter 2.939842, F1 original 0.159864. Git dirty durante ese run. `calibration_events_01`: 81 TP,137 FP,399 FN, F1 0.232092, calibrado solo dev. No se han ejecutado resultados de val/test en la evidencia compartida. Ver [EVALUATION_GUIDE](EVALUATION_GUIDE.md).

## Pendientes actuales

- Confirmar `configs/baseline_calibrated.yaml` en Git, manifiestos, archivos de entorno y modelo exacto.
- Materializar E0 events y E0 full, conservar original; revisar notebook 04 con rutas correctas.
- Ejecutar los cuatro notebooks, verificar UI v2 y guardado/recarga; auditar GT, visibilidad y correspondencia anatómica. No cambiar referencias por conveniencia.
- Validar CSV del video original ejecutado y probar CLI real sobre carpeta RGB. Preparar y evaluar los tres videos propios con anotaciones independientes.
- Revisar documentación contra repositorio local, pytest, árbol limpio, commit y tag MVP. Después liberar ramas.
- Implementar propuestas, calibrar dev, seleccionar val, medir ablaciones, matriz E0–E3 y congelar final.yaml; evaluar test sin ajustes. Preparar reporte, slides, ZIP y demo.
- Evaluador oficial y base de índices oficial siguen sin confirmar. Si llega, revisar compatibilidad y reevaluar predicciones sin editarlas.

## Ampliación de herramientas individuales

El usuario confirmó 95 pruebas locales tras recuperar los archivos del MVP. Posteriormente ejecutó `correr.py` sobre `PruebaSubirConLaMano.mp4` (262 cuadros, 7 eventos predichos; no implica aciertos). También confirmó el guardado manual al completar visibilidad inicial. Añadimos `evaluar.py` y conservamos `visualizar_video.py`; 99 pruebas aprobadas en la reconstrucción de patches, pendientes de repetir en el repositorio local. La evaluación individual real aún está pendiente. La rama visible en el último log es `main`; verificar antes de liberar. Continúan pendientes E0 full, CLI real RGB, auditorías y videos definitivos mientras no haya nueva evidencia.

El plan de implementación original y las decisiones se conservan como historial, no como checklist vigente. Ver [cierre](MVP_RELEASE.md).
