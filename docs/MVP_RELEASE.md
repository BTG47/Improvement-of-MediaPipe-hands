# Cierre y liberación del MVP

Este es el checklist vigente que seguiremos antes de entregar la infraestructura al equipo. Ya cerramos el desarrollo funcional; no confundamos un MVP de infraestructura con una solución final de los dos objetivos.

## Evidencia confirmada por el usuario

- 95 pruebas superadas en el entorno local. Benchmark original dev completo (480 vistas, 34,944 cuadros); reutilización real de ocho vistas con métricas idénticas. Visualizador funciona. Anotador base funciona; UI v2 aún requiere confirmación explícita de toda la interacción.
- Calibración de 42 configuraciones completada en 2m20s aproximadamente: candidato 15, TP 81 FP 137 FN 399, error_sum 216, F1 0.2320916905. Original TP47 FP61 FN433 error_sum115. Hashes y contexto compatibles según calibrador ejecutado. Selección maximiza F1 micro, luego precision, menor error y orden. No mide generalización ni sueltas.
- CLI real sobre `comparison_smoke_01.mp4`: 72 cuadros, cero eventos, sin excepción. Es un video compuesto con marcas, válido como smoke técnico, no como prueba independiente de calidad. Test sintético de carpeta y MP4 aprobado; faltan pruebas reales originales.

## Pasos antes del tag

1. Confirmo configuración seleccionada en `configs/baseline_calibrated.yaml` (cierre 0.50, apertura 0.65, persistencia 2, ausencia 5, MP original), preservo `baseline.yaml` y `final.yaml` provisional. Si falta, copio `results/calibration_events_01/selected.yaml` sin sobrescribir otro archivo sin revisar. Conservo calibration.json, candidates.csv y selected.yaml junto a evidencia original, no dentro de resultados manipulados.
2. Materializo E0 events y full con los comandos de [EXPERIMENT_GUIDE](EXPERIMENT_GUIDE.md). Comparo contadores y predicciones compatibles. No uso `--reuse-poses` en full.
3. Ejecuto los notebooks 01–04, reviso landmark 9, la vista 20200709_142553/932122060857 y casos temporales 20200709_150144, 20200709_151724 y 20200709_152930. Compruebo sincronización; documento ambigüedades. Si hay error sistemático, versiono GT/evaluador y repito comparaciones. Verifico anotador UI v2, guardado y recarga sin mirar predicciones.
4. Pruebo `correr.py` con video original y carpeta RGB exclusiva, con configuración calibrada explícita. Verifico 43/2 columnas, N filas de pose, índices base 0, ausencias completas, puntos finitos, eventos válidos. No exijo diez predicciones. Para prueba propia completa sigo la guía de anotación.
5. Confirmo entorno, manifiestos, `.env` ignorado, modelo local y su hash. Revisamos data leakage: inferencia solo RGB/poses, reset, sin GT; tests de aislamiento no son prueba exhaustiva de métodos futuros. Reviso cambios de documentación y ejecuto pytest.
6. Commit de documentación, árbol limpio y liberación acordada. No etiqueto si falta una comprobación crítica; cualquier excepción debe registrarse explícitamente y acordarse con el equipo.

## Git cuando se autorice el cierre

```bash
git status --short
python -m pytest tests/ -q
git tag -a v0.1.0-mvp -m "Validated research infrastructure MVP"
git branch feature/hand-pose v0.1.0-mvp
git branch feature/grasp-release v0.1.0-mvp
```

Solo ejecutar si estamos en master, commit correcto, tag/ramas inexistentes y árbol limpio. No sobrescribir ramas. Compartir tag y ramas por el remoto acordado. No crear v1.0.0 hasta entrega académica integrada.

## Después del MVP

Cada compañero sigue su guía, trabaja con E0 calibrado, desarrolla en dev y selecciona en val, documenta técnica y ablación. Integramos E0–E3 full compatibles, comprobamos jitter común y F1 por tipo, congelamos final.yaml antes de test. Completamos los tres videos, informe IEEE 4–6 páginas, presentación 10 minutos, video comparativo y ZIP con CSV y código. Ver [PROJECT](../PROJECT.md). La fórmula de ranking oficial y la equivalencia del evaluador siguen sin confirmarse.
