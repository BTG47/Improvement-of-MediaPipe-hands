# Cierre del MVP de infraestructura

Estado: candidato a liberación, no entrega académica final. Los algoritmos mejorados de pose y eventos todavía corresponden a los dos investigadores. No crear el tag hasta completar las comprobaciones locales.

## Evidencia previa

- Baseline provisional `baseline_dev_01`: 60 grabaciones, 480 vistas, 34,944 cuadros; DR 88.3077%, PCK@10 59.0035%, jitter 2.939842 px/cuadro²; F1 agarres 0.159864 (TP 47, FP 61, FN 433, error absoluto acumulado 115 cuadros). Evaluador local-v1, no oficial. Git dirty durante aquella ejecución.
- Reutilización real de ocho vistas: TP 1, FP 1, FN 7, F1 0.2, error acumulado 2. Se registraron tiempos aproximados de 42.12 s para full y 2.85 s para events con caché.
- SHA-256 del modelo MediaPipe: `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.
- Referencia temporal local: umbral 0.003, persistencia 3, base de índices cero. No equivale a una anotación física exacta de contacto.
- 95 pruebas en la reconstrucción de patches, incluidas pruebas sintéticas del CLI video/carpeta. Ejecutarlas también localmente; el test nuevo usa un estimador controlado, no pesos reales.

## 1. Calibración de eventos

```bash
python -m pytest tests/ -q
python -m tools.calibrate_events --run results/baseline_dev_01 --output results/calibration_events_01
```

Se prueban 42 configuraciones de apertura relativa: cierre {0.35,0.5,0.65,0.8}, apertura {0.5,0.65,0.8,1,1.2}, cierre < apertura, persistencia {2,3,4}, max_missing=5. Incluye el original. Maximiza F1 micro de agarres en dev; desempata por precisión, menor error temporal y orden fijo (original primero). Esta elección no prueba generalización. No se evalúan sueltas en DexYCB. No se ajusta la referencia temporal ni se modifica el algoritmo. La caché se valida con las huellas de imágenes, referencias, configuración, modelo, entorno y predicciones; se comprueba el conjunto dev congelado. Se conservan poses y anotaciones en memoria durante el barrido; no se conservan RGB. Se exige reproducir contadores del baseline original. No se cambia ningún YAML del repositorio automáticamente.

Enviar `calibration.json`, `candidates.csv` y `selected.yaml` para revisar antes de congelar. Después de aprobación, copiar `selected.yaml` a `configs/baseline_calibrated.yaml` sin sobrescribir `baseline.yaml`. Confirmar mediante benchmark events sobre dev completo, reutilizando `baseline_dev_01`. Para E0 full comparable con E1–E3, ejecutar la configuración calibrada en modo full con directorio nuevo. No comparar runs full con events. Conservar resultados originales. No consultar test para ajustar ni presentar dev como rendimiento final.

## 2. Auditoría visual

Ejecutar notebooks 01–04 en el entorno acordado. Revisar RGB/máscara/GT de `20200709_142553/932122060857` (DR indefinido, PCK 0), y superposición del landmark 9 en varias cámaras y objetos. En notebook 02 revisar `20200709_150144`, `20200709_151724`, `20200709_152930` alrededor de la referencia; registrar si el desplazamiento representa agarre, ajuste o ambigüedad. No modificar GT para favorecer resultados. Si se descubre un error sistemático, versionar la referencia/evaluador y repetir comparaciones. Confirmar las tres condiciones de los videos propios y anotar diez transiciones y visibilidad completa por video.

## 3. Prueba real del CLI de entrega

Con un video propio y una carpeta que contenga exclusivamente imágenes RGB ordenables (sin profundidad ni NPZ):

```bash
python correr.py --entrada videos_propios/buena_luz/video.mp4 --salida results/cli_video_01
python correr.py --entrada /ruta/a/carpeta_rgb --salida results/cli_rgb_01
```

Comprobar que cada salida nueva solo contenga puntos.csv y eventos.csv, una fila por cuadro (43 columnas), índices consecutivos desde cero, ausencia como 42 campos vacíos, eventos dentro del rango y etiquetas agarrar/soltar. No exigir que el baseline detecte exactamente diez eventos: eso es una propiedad de GT, no de predicciones. Verificar que el modelo corre sin acceso a referencias. La convención de índices del evaluador oficial sigue pendiente.

```bash
python benchmark.py --config configs/baseline.yaml --dataset own --mode full --output results/own_smoke_01
```

Usar la configuración calibrada una vez aprobada. El comando requiere las tres carpetas completas según ANNOTATION_GUIDE. No hay PCK en videos propios sin landmarks anotados. No utilizar estos resultados como test independiente si se ajustan parámetros a partir de ellos.

## 4. Auditoría y congelamiento

- Particiones por grabación física; todos sus ángulos permanecen juntos. No explorar test para ajuste. El generador de datos inspecciona estructura de todos los registros, pero los ajustes usan dev.
- Inferencia: `Frame` RGB/`SequenceInfo`; evaluador lee referencias aparte. El test del CLI bloquea explícitamente las llamadas a ambos lectores de anotaciones. No es una demostración exhaustiva de ausencia de fuga en futuros métodos.
- Confirmar notebooks, anotador y visualizador localmente. Confirmar modelo y manifests versionados, dependencias, `.env` fuera de Git, y no añadir datos/pesos/resultados pesados.
- Actualizar PROJECT.md, STATE.md y LEEME.md para reflejar la calibración real y los resultados de pruebas. No declarar MVP completo si faltan pruebas.
- Revisar `git diff`, ejecutar pytest, commit, verificar árbol limpio, crear tag `v0.1.0-mvp` y ramas `feature/hand-pose` y `feature/grasp-release` desde el mismo commit de master. No usar `git reset --hard` ni sobrescribir ramas existentes. No es el tag final v1.0.0.

## 5. Entrega al equipo

Objetivo 1: estimador/refinador; DR, PCK, jitter en soporte común, FP y ablaciones. Objetivo 2: detector RGB+poses, calibración dev y selección val, F1 ±5, reutilización de poses, sin forzar eventos. Ambos crean YAML independientes en configs/experiments, registran sus métodos explícitamente, documentan técnicas y conservan los resultados. Coordinar cambios en registry.py y final.yaml durante integración. La referencia calibrada se mantiene común en E0/E1, el detector mejorado común en E2/E3; ejecutar matriz completa sobre IDs idénticos. Test solo una vez congelada la selección. Ver DEVELOPMENT_GUIDE y CONTRACT. No distribuir resultados pesados mediante Git; compartir caché compatible por separado.
