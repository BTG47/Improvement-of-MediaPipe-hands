# Guía de experimentación (MVP)

## Inicio rápido

Activar `hand-manipulation`, descargar el modelo indicado en `models/README.md`, configurar `.env` y ejecutar `python preparar_datos.py` con los manifiestos compartidos y los parámetros de GT calibrados. No regenerar los manifiestos. Los resultados son locales, no equivalentes garantizados al evaluador oficial.

```bash
python benchmark.py --config configs/baseline.yaml --split dev --limit 1 --output results/baseline_smoke_01
python benchmark.py --config configs/baseline.yaml --split dev --output results/baseline_dev_01
python benchmark.py --config configs/baseline.yaml --split dev --mode events --reuse-poses results/baseline_dev_01 --output results/events_dev_01
```

`--limit` cuenta grabaciones completas (todas sus cámaras) en DexYCB, en orden lexicográfico de identificador; en videos propios cuenta videos. No es un muestreo aleatorio. Las ejecuciones parciales registran `partial: true`. El modo predeterminado es `full`, dataset `dexycb`, split `dev`. `pose` omite eventos; `events` ejecuta el estimador si no hay caché y omite las métricas de pose. `--reuse-poses` solo se admite en `events`. No comparar directamente modos distintos.

## Desarrollo y ablaciones

Copiar `configs/baseline.yaml` a `configs/experiments/<nombre>.yaml`, registrar el método en `inference/registry.py`, ajustar exclusivamente en dev y elegir sobre val. No alterar el baseline para simular mejoras. Cada técnica debe poder activarse/desactivarse mediante configuraciones separadas. Comparar el sistema completo contra una variante sin cada técnica; las pruebas incrementales son complementarias. E0: pose baseline/eventos baseline; E1: pose mejorada/eventos baseline; E2: pose baseline/eventos mejorados; E3: ambos mejorados. Evaluar las cuatro combinaciones sobre el mismo conjunto y condiciones.

Para test, congelar configuración, código y pesos previamente. El comando `python benchmark.py --config configs/final.yaml --split test --confirm-test` exige confirmación y conjunto completo. La confirmación es una barrera contra accidentes, no un mecanismo de aislamiento de archivos ni una certificación de que los parámetros están congelados. No explorar o ajustar a partir de test.

## Videos propios

`python benchmark.py --config configs/final.yaml --dataset own --output results/own_final_01` requiere `videos_propios/{buena_luz,poca_luz,movimiento_rapido}/video.mp4`, `eventos_gt.csv` y `visibilidad_gt.csv`. IDs: `own/buena_luz`, etc. No usar `--split` para estos videos. Si se usan para ajustar, declarar la pérdida de independencia. PCK no disponible; F1 de ambos eventos, DR y jitter según referencias.

## Resultados y trazabilidad

Cada directorio es nuevo (nombre automático con timestamp y UUID corto si no se especifica). No sobrescribir ni reanudar automáticamente. `metadata.json` registra estado running/completed/failed, IDs, parámetros de evaluación, configuración, semilla, versiones principales, Git commit/dirty, huellas SHA-256 de RGB, referencias y CSV, configuración de pose y modelos con `model_path`. El código fija semilla Python/NumPy por secuencia; no garantiza determinismo de bibliotecas externas. Guardar commits limpios para reproducibilidad. Los archivos de entrada deben permanecer inmutables durante un run.

`config.yaml` es la configuración entregada al registro; parámetros omitidos usan los defaults del constructor, por lo que conviene declarar todos los parámetros. `metrics.json` contiene micro, macro y desgloses por cámara, objeto, grabación y lateralidad (o condición para videos propios). `per_sequence.csv` es un resumen. `predictions/<sequence_id>/` guarda los CSV oficiales desde cero, metadatos de pose y métricas individuales; si hay refinador, `initial/` guarda poses previas al refinamiento. Una secuencia DexYCB incluye sujeto/grabación/cámara como subdirectorios. `execution.log` guarda avance y errores; un fallo detiene el run y conserva lo escrito. No utilizar runs failed/running como evidencia final.

La reutilización exige estado completed, misma partición/dataset, identidad de entrada, longitud, resolución, FPS, hash RGB, hash de CSV y firma de configuración de pose (incluidos módulos directos de estimador/refinador, semilla, versiones principales y hash de model_path). El detector de eventos puede cambiar. Se reutilizan poses finales, sin volver a refinarlas. La verificación no cubre automáticamente módulos auxiliares transitivos, archivos de pesos configurados con otros nombres ni cambios concurrentes durante la ejecución: declarar y congelar estos elementos. Los CSV no constituyen evidencia criptográfica de autoría; no introducir GT en ellos.

## Comparaciones

```python
from experiments.results import compare_runs
result = compare_runs('results/baseline_dev_01', 'results/candidate_dev_01')
print(result)
```

Rechaza ejecuciones incompletas, IDs distintos, entradas o referencias distintas y versiones/parámetros de evaluación incompatibles. Devuelve diferencias absolutas/relativas y jitter sobre el soporte común agregado. No mide significancia estadística; las ocho cámaras de una grabación están correlacionadas. No interpretar jitter aislado del DR y PCK. No confundir estabilidad del GT con precisión del detector. Las pruebas sintéticas de robustez siguen fuera del MVP.

## Verificación

`python -m pytest tests/ -v`. Las pruebas sintéticas no sustituyen el smoke test real de una grabación completa ni el benchmark de dev. El detector geométrico sigue sin calibración definitiva. El código no usa datos de GT para producir poses o eventos dentro del pipeline; las referencias se cargan para evaluación. Los hashes de referencias de DexYCB incluyen el CSV global preparado, lo que es una comprobación conservadora de compatibilidad.
