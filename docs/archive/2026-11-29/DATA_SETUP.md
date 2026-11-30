# Preparación de DexYCB

Activar `conda activate hand-manipulation`. En `.env` indicar `DEXYCB_ROOT` como padre del directorio `20200709-subject-01` y `DEXYCB_SUBJECT=20200709-subject-01`. No mover ni modificar el dataset.

Desde la raíz del repositorio:

```bash
python preparar_datos.py --inspect-only
python preparar_datos.py --freeze-splits
python -m tools.calibrate_grasp --threshold 0.003 --persistence 3
python -m tools.calibrate_grasp --recording 20200709_141754
```

La primera orden valida nombres e índices y genera estadísticas y CSV en `datasets/derived/dexycb`. No verifica la decodificación completa. La segunda crea los manifiestos una sola vez (si ya existen los valida; si están incompletos falla). Semilla 42; las dos grabaciones previamente identificadas se reservan para dev. Versionar `configs/splits/*.json`.

La calibración solo consulta dev. El umbral 0.003 está expresado en unidades originales de traslación por cuadro; no afirmar que son metros hasta confirmar. Revisar candidatos y sincronización con imágenes y confirmar unidades antes de fijar configuración. El archivo `configs/ground_truth.yaml` comienza con `calibrated: false`. Solo después de calibrar, actualizar threshold/persistence y poner `calibrated: true`, documentando evidencia. Ejecutar `python preparar_datos.py` para generar índice y referencias. El futuro benchmark deberá llamar a `validate_prepared` para rechazar caché incompatible. La huella actual incluye meta.yml y pose.npz, no todos los RGB ni etiquetas.

La visibilidad local provisional se obtiene con `seg==255`; los puntos no finitos o pares [-1,-1] se representan como NaN por punto (None si todos son inválidos). No se recortan puntos fuera de imagen. Esta semántica debe contrastarse en dev. No confundir referencia indeterminada con ausencia de eventos. El generador ignora el sentinela identidad con traslación cero, provisional hasta verificación.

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

Se seleccionó 0.003 como compromiso preliminar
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
