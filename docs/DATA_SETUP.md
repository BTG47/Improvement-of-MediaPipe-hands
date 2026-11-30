# Preparación de DexYCB y entorno

## Instalación y rutas

Seguimos un único entorno Python 3.11. La ejecución local reportó Python 3.11.18, NumPy 1.26.4, SciPy 1.15.2, opencv-contrib-python 4.11.0.86, MediaPipe 0.10.21, PyYAML 6.0.2. Conservamos el inventario de dependencias del repositorio; no actualizamos bibliotecas sin probar compatibilidad. Los otros archivos de entorno no estaban en los patches de referencia usados para auditar esta documentación, así que verificamos su presencia y versiones en el repositorio real.

Descargamos subject-01 y calibration.tar.gz desde https://dex-ycb.github.io/ y extraemos según el formato del dataset. No movemos imágenes ni renombramos archivos. Ejemplo portable:

```text
/datos/dexycb/
  calibration/
  20200709-subject-01/
    20200709_141754/
      meta.yml
      pose.npz
      836212060125/
        color_000000.jpg
        aligned_depth_to_color_000000.png
        labels_000000.npz
```

En `.env` (fuera de Git):

```dotenv
DEXYCB_ROOT=/datos/dexycb
DEXYCB_SUBJECT=20200709-subject-01
```

La raíz es el padre del sujeto. El modelo se prepara con [models/README.md](../models/README.md). No necesitamos el dataset para ejecutar `correr.py` sobre un video independiente.

## Preparación y acceso


Activamos `conda activate hand-manipulation`. En `.env` indicar `DEXYCB_ROOT` como padre del directorio `20200709-subject-01` y `DEXYCB_SUBJECT=20200709-subject-01`. No mover ni modificar el dataset.

Desde la raíz, para preparar una copia nueva con los manifiestos ya compartidos:

```bash
python preparar_datos.py --inspect-only
python preparar_datos.py
```

La primera orden valida nombres e índices y genera estadísticas y CSV en `datasets/derived/dexycb`. No verifica la decodificación completa. Los manifiestos ya se generaron una vez con `--freeze-splits`; la segunda orden usa los manifiestos congelados y prepara el GT. No regenerarlos. Semilla 42; las dos grabaciones previamente identificadas se reservan para dev. Versionar `configs/splits/*.json`.

La calibración solo consulta dev. El umbral 0.003 está expresado en unidades originales de traslación por cuadro; no afirmar que son metros hasta confirmar. Revisar candidatos y sincronización con imágenes y confirmar unidades antes de fijar configuración. El archivo `configs/ground_truth.yaml` debe conservar `threshold: 0.003`, `persistence: 3`, `calibrated: true`. Ejecutamos `python preparar_datos.py` para generar índice y referencias. El benchmark llama a `validate_prepared` para rechazar caché incompatible. La huella actual incluye meta.yml y pose.npz, no todos los RGB ni etiquetas.

La visibilidad local provisional se obtiene con `seg==255`; los puntos no finitos o pares [-1,-1] se representan como NaN por punto (None si todos son inválidos). No se recortan puntos fuera de imagen. Esta semántica debe contrastarse en dev. No confundir referencia indeterminada con ausencia de eventos. El generador ignora el sentinela identidad con traslación cero; su semántica sigue siendo una convención local.

Los lectores RGB no consultan etiquetas. `VideoReader` usa timestamps nominales índice/FPS (no PTS reales de videos VFR) y acceso aleatorio mediante decodificación desde el inicio para asegurar correspondencia de cuadros. Esta decisión favorece corrección sobre velocidad. FPS de imágenes y DexYCB: 30 por defecto.

## Ejemplo de acceso

```python
from data import DexYCBIndex, DexYCBReader, DexYCBAnnotations
from data.splits import load_splits
from data.queries import get_samples

index = DexYCBIndex('/ruta/al/padre/del/sujeto')
splits = load_splits(index, 'configs/splits')
sequence = get_samples(index, splits, split='dev')[0]
reader = DexYCBReader(sequence)
frame = reader.read_frame(0)
image = frame.image.copy()  # Solo si se necesita modificar RGB.
reader.close()
gt = DexYCBAnnotations(sequence).get_ground_truth()
```

El Frame protege sus arrays con bytes inmutables; la copia inicial tiene coste de memoria y tiempo. Leer no requiere otra copia. Nunca entregar `sequence`, `gt` ni el índice al estimador; únicamente `Frame` y `SequenceInfo`.

## Calibración del generador de referencias de agarre

La calibración se realizó exclusivamente sobre las
60 grabaciones de la partición dev de DexYCB subject-01.

Se compararon tres umbrales de desplazamiento:
0.002, 0.003 y 0.004, manteniendo una persistencia
de tres fotogramas consecutivos.

Las tres configuraciones generaron candidatos en
el 100% de las grabaciones analizadas.

Al utilizar 0.003 como referencia, los umbrales
vecinos produjeron diferencias inferiores o iguales
a cinco fotogramas en 58 de las 60 grabaciones.

Se seleccionó y congeló 0.003 como compromiso local
entre sensibilidad al movimiento y retraso temporal.

Se identificaron seis grabaciones con diferencias
superiores a cinco fotogramas entre los umbrales
extremos.

Esta calibración mide estabilidad paramétrica,
no precisión respecto a etiquetas independientes.

Las referencias generadas constituyen una
aproximación local al inicio del movimiento del
objeto, y no necesariamente coinciden con el
evaluador oficial.


### Limitaciones del generador de referencias

El inicio del movimiento sostenido de un objeto constituye
una aproximación temporal al evento de agarre.

En algunas grabaciones se observaron movimientos iniciales,
pausas y desplazamientos posteriores de mayor magnitud.

El generador identifica el primer movimiento que satisface
el umbral y la persistencia establecidos, sin distinguir
semánticamente entre ajustes preliminares y levantamientos.

Las referencias se generan mediante un procedimiento
uniforme, sin correcciones manuales por grabación.

Por tanto, las métricas obtenidas mediante estas referencias
deben interpretarse como resultados de una evaluación local,
cuya equivalencia con el evaluador oficial no está garantizada.


## Evidencia congelada y auditoría

La auditoría estructural local reportó 100 grabaciones, 800 vistas, 58,160 RGB, 7,270 instantes físicos, 20 objetos y balance 50/50 de mano. El benchmark dev procesó 34,944 imágenes. Preparación reportó versión 1, base 0, cero indeterminadas, fingerprint `847cf6e9579bffb1136ce0832303bd460bf24195b92f2c92c7d8f28d26b6666d`, splits hash `374af345c847e3da9f6b417574d64dcfe615fdefcbe186baf649e0bf8be2f97a`. El fingerprint preparado no es un hash completo de RGB: el runner registra esos hashes y referencias por secuencia.

Los comandos de calibración de GT son históricos/diagnóstico, no onboarding obligatorio:

```bash
python -m tools.calibrate_grasp --threshold 0.003 --persistence 3
python -m tools.calibrate_grasp --recording 20200709_141754
```

Revisamos dev sin alterar GT: grabaciones 150144, 151724 y 152930 (prefijo 20200709_), sincronización entre cámaras, caso 142553/932122060857, landmark 9. No seleccionamos nuevas referencias en función de las predicciones. Si hay error sistemático, acordamos nueva versión y reevaluamos todos los métodos.
