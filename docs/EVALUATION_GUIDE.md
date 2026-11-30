# Evaluación local: qué medimos, cómo y por qué

Quiero que esta guía nos sirva también para redactar el informe IEEE y defender el proyecto en la exposición. No basta con mostrar una cifra: necesitamos explicar qué representa, qué datos la sustentan, qué penaliza y qué no puede demostrar. Nuestro evaluador `local-v1` implementa las decisiones D49–D56. La consigna anuncia un evaluador oficial del cual no disponemos; no afirmamos equivalencia ni inventamos una puntuación oficial.

## 1. Datos y referencia (GT)

DexYCB subject-01 contiene 100 acciones físicas con 8 vistas cada una, 58,160 imágenes RGB y 7,270 instantes físicos. Separamos por grabación, no por cámara: dev 60/480, val 20/160 y test 20/160. Cada objeto contribuye 3/1/1 grabaciones y cada partición queda balanceada por lateralidad. Ajustamos en dev, seleccionamos en val y congelamos antes de test. El test local del mismo sujeto no es la evaluación oculta con otras personas.

Para pose usamos `joint_2d` en píxeles originales, con exclusión de pares [-1,-1] y puntos no finitos; no recortamos puntos fuera de imagen. Para visibilidad usamos presencia de ID 255 en `seg`. Son referencias diferentes: una mano puede tener coordenadas reconstruidas aunque no esté visible. Hay 33,304 cuadros con referencias espaciales válidas y 32,269 visibles en el baseline dev; debemos verificar discrepancias y correspondencia anatómica, especialmente landmark 9, antes de atribuir errores al algoritmo. No elegimos la definición que nos da la mejor puntuación.

Para eventos DexYCB leemos `pose.npz` y seleccionamos el objeto objetivo por `ycb_grasp_ind`. Con traslaciones t, calculamos d[i]=||t[i]-t[i-1]||; invalidamos sentinelas y poses inválidas, sin cruzar huecos. La primera racha de 3 diferencias consecutivas >=0.003 en unidades originales se fecha en su primer índice, no en el de confirmación. La unidad física exacta queda pendiente de comprobación. No es una medición de contacto. Probamos 0.002/0.003/0.004 en dev; los tres generaron candidatos en 60/60 acciones, los vecinos difirieron <=5 cuadros de 0.003 en 58/60 cada uno. Eso mide estabilidad, no precisión. El GT está congelado (`calibrated: true`), sin correcciones manuales por caso. Indeterminada es referencia no disponible, no ausencia de agarre. El mismo evento físico se asigna a las ocho vistas sincronizadas; la verificación visual de sincronización y casos ambiguos sigue pendiente.

En propios anotamos manualmente agarres y sueltas y visibilidad completa, sin mirar las predicciones; no tenemos PCK porque no anotamos 21 puntos por cuadro. Revisamos anotaciones entre compañeros. Ver [anotación](ANNOTATION_GUIDE.md).

## 2. Detection Rate (DR): ¿entregamos pose cuando hay mano?

Para cada cuadro con visibilidad conocida:

| GT / predicción | Pose disponible | Pose ausente |
|---|---|---|
| Visible | TP | FN |
| No visible | FP | TN |

$$DR=100\,\frac{TP}{TP+FN}$$

Incluye recuperación temporal válida. Reportamos aparte DR directo (solo poses DETECTED en cuadros visibles), FP, TN, FN, cobertura global y desconocidos. La cobertura es `100 * available / frames`, no DR. Si hay 60 cuadros visibles de 100 y detectamos 54 de ellos sin FP, DR=90%, cobertura=54%. Si no hay cuadros visibles, DR=null. Las poses en cuadros de visibilidad desconocida no entran a TP/FP/FN/TN, pero sí a cobertura si existen.

**Motivo:** queremos detectar más manos, no penalizar ausencia real ni premiar inventar manos. Un TP solo significa pose disponible en cuadro visible, no precisión anatómica. Por eso se complementa con PCK y FP.

## 3. PCK@10: ¿dónde están los 21 puntos?

Sea g[t,j] la referencia válida, p[t,j] la predicción, j=0..20. Un punto es correcto si existe pose y la distancia euclidiana en píxeles originales es <=10 (inclusivo).

$$PCK_{global}=100\,\frac{\#\text{puntos correctos}}{\#\text{puntos GT válidos}}$$

$$PCK_{cond}=100\,\frac{\#\text{puntos correctos}}{\#\text{puntos GT válidos con pose disponible}}$$

Por ejemplo, en 5 referencias válidas, errores de 0,5,10,11 px y una ausencia: 3/5=60% global y 3/4=75% condicionado. GT inválido queda fuera de ambos denominadores; ausencia predicha cuenta incorrecta en global. No filtramos PCK por visibilidad. Reportamos PCK por landmark con su soporte. Orden esperado: muñeca 0; pulgar 1–4; índice 5–8; medio 9–12; anular 13–16; meñique 17–20.

**Motivo:** PCK global penaliza omisiones, condicionado aísla calidad cuando el método sí entrega pose. El umbral absoluto no es invariante a escala/resolución; no compares resoluciones distintas sin protocolo común. PCK no mide profundidad ni error 3D. Si falta GT espacial, devuelve null.

## 4. Jitter: ¿qué tan bruscos son los cambios temporales?

Para cada punto y tripleta de cuadros consecutivos con pose disponible, calculamos:

$$a_{t,j}=\|p_{t+1,j}-2p_{t,j}+p_{t-1,j}\|_2$$

$$J=\frac{\sum a_{t,j}}{N_{tripletas,puntos}}$$

Unidad: px/cuadro², no px/s². Ejemplo en una dimensión: [0,10,20] produce 0; [0,20,5] produce 35. No saltamos huecos, ni imputamos cero a ausencias. El soporte cuenta tripletas por punto, no solamente por cuadro (una tripleta de pose completa aporta 21). Si no existe soporte, null.

**Motivo:** la segunda diferencia captura aceleración y cambios bruscos. También mide movimientos reales, no exclusivamente ruido. Una pose constante incorrecta puede dar jitter cero. Una técnica que elimina cuadros difíciles puede mejorar artificialmente su jitter propio. Por ello `compare_runs` calcula jitter sobre las mismas tripletas disponibles en ambos métodos; reportamos ambos valores, soporte común, DR y PCK. No confundimos suavidad con precisión; una técnica puede introducir retraso de eventos. Comparamos a igual FPS/entrada.

## 5. Eventos: ¿reconocemos el momento de transición?

Por secuencia y tipo evaluable, emparejamos referencias y predicciones uno a uno dentro de ±5 cuadros, inclusive (aprox. 167 ms a 30 FPS). La programación dinámica maximiza primero cantidad de pares y, entre soluciones con igual cantidad, minimiza error absoluto temporal total. No usamos un greedy que pueda perder un emparejamiento válido. TP=pares; FP=predicciones sobrantes; FN=referencias sobrantes.

$$Precision=\frac{TP}{TP+FP},\quad Recall=\frac{TP}{TP+FN}$$

$$F1=\frac{2TP}{2TP+FP+FN}$$

Ejemplo: una referencia de agarre en cuadro 42 y predicciones 41 y 43. Solo una puede ser TP, la otra FP, FN=0, precision=.5, recall=1, F1=2/3. Una predicción 47 sería TP (límite), 48 sería FP y dejaría un FN. Este 42 es ejemplo hipotético, no una referencia real de DexYCB. Tipos distintos no se emparejan. Una suelta predicha se conserva pero no se puntúa en DexYCB; en propios sí. Duplicados se conservan y penalizan. Error temporal medio = suma de |índice predicho−índice GT| en pares / TP; no mide errores de eventos omitidos. Cuando TP=0, el error medio es null.

**Motivo:** precision castiga alarmas incorrectas; recall castiga omisiones; F1 equilibra ambas. Usar solo accuracy por cuadro sería engañoso por la abundancia de cuadros sin transición. No imponemos un número de eventos predichos. DexYCB permite afirmar rendimiento de agarres, no de sueltas. Si GT es desconocido, no puntúa; si GT conocido vacío y hay predicciones evaluables, son FP. Si no hay TP/FP/FN, F1=null, no 1. Si hay FP o FN y TP=0, F1=0. Una referencia válida sin predicciones tiene recall=0 y precision=null.

## 6. Agregación: micro, macro y soporte

Micro suma contadores/sumas antes de dividir; es la medida principal. Macro promedia los valores definidos de las secuencias, indicando incluidas y excluidas. Ejemplo DR: una vista 9/10 y otra 1/2; micro=10/12=83.33%, macro=(90+50)/2=70%. No promediamos precision y recall para reconstruir macro F1: se promedia F1 por secuencia. Desgloses por cámara, objeto, grabación, lateralidad y condición ayudan al diagnóstico. Las ocho cámaras comparten acción física, por lo que 480 vistas no son 480 acciones independientes; no inferimos significancia estadística de esos conteos.

DR/PCK se almacenan como porcentajes 0–100; precision/recall/F1 como proporciones 0–1. `null` no se sustituye por cero; un modo puede omitir una métrica entera. Delta absoluto favorable de DR/PCK/F1 en puntos porcentuales (candidato−baseline), jitter en px/cuadro² (baseline−candidato); delta relativo respecto al baseline, indefinido si es cero. Informamos también valores originales. No sumar unidades distintas para crear un ranking no especificado por el profesor.

## 7. Referencia experimental disponible al cierre del código

| Métrica micro dev | Original | Calibrado |
|---|---:|---:|
| DR | 88.3077% | misma pose, 88.3077% esperado |
| PCK@10 global | 59.0035% | misma pose, 59.0035% esperado |
| Jitter | 2.939842 | misma pose, 2.939842 esperado |
| TP de agarres | 47 | 81 |
| FP de agarres | 61 | 137 |
| FN de agarres | 433 | 399 |
| Precision | 0.435185 | 0.371560 |
| Recall | 0.097917 | 0.168750 |
| F1 | 0.159864 | 0.232092 |
| Error medio | 2.446809 | 2.666667 |

Original: `baseline_dev_01`, 34,944 cuadros, 28,496 TP de pose, 3,773 FN, 702 FP, 1,973 TN; jitter soporte 583,191. El candidato 15 de 42 maximiza F1 y reproduce la pose almacenada; +7.22 pp de F1, más recall pero menor precision. El candidato 16 obtuvo 0.232061, casi empate; no cambiamos el criterio a posteriori. Los valores de pose de E0 calibrado se heredan conceptualmente del original, no son un nuevo benchmark full ya ejecutado. Materializar y verificar E0 full es pendiente de liberación. Dev fue utilizado para calibrar, no mide generalización.

## 8. Uso del evaluador y evidencia

```python
from experiments import Evaluator, aggregate_metrics
result = Evaluator(pck_threshold=10.0, event_tolerance=5).evaluate(prediction, ground_truth, mode='full')
print(result.to_dict())
summary = aggregate_metrics([result])
```

`prediction` y `ground_truth` son objetos del contrato, no rutas CSV. Para la mayoría del trabajo usa benchmark y `compare_runs` (valida identidades, referencias, modos y parámetros). Consulta `metrics.json`, `per_sequence.csv`, metadata y predicciones. `python -m tools.smoke_evaluation` es una comprobación histórica específica de la vista 20200709_141754/836212060125; no autentica procedencia de sus CSV, no sustituye benchmark.

Para reporte y exposición: explica hipótesis, técnica, conjunto, configuración, métrica y motivo, soporte, valores original/candidato, diferencia, ablación, caso visual y limitaciones. Separa dev/val/test y propios; no compares conjuntos distintos. Conserva predicciones sin correcciones para reevaluar si obtenemos el evaluador oficial. No confundas calibración del GT con calibración del detector.

## 9. Evaluación individual

Usamos `evaluar.py` para contrastar las predicciones de un video original con anotaciones independientes, sin inferencia ni DexYCB. No reemplaza el benchmark de los tres videos oficiales ni crea un run compatible con `compare_runs`.

```bash
python evaluar.py --entrada ../PruebaSubirConLaMano.mp4 --predicciones results/cli_original_01 --referencias results/gt_original_01 --mode full --salida results/evaluacion_original_01
```

| Modo | CSV de predicción | CSV de referencia | Métricas |
|---|---|---|---|
| full (por defecto) | puntos.csv, eventos.csv | visibilidad_gt.csv, eventos_gt.csv | DR, cobertura, jitter, eventos |
| pose | puntos.csv | visibilidad_gt.csv | DR, cobertura, jitter |
| events | eventos.csv | eventos_gt.csv | Precision, recall, F1, error temporal |

El archivo de eventos puede tener solo cabecera si no existen eventos. Los modos selectivos no leen los CSV del objetivo omitido. El video se decodifica para comprobar su longitud real; no se recalculan poses. PCK no está disponible porque no anotamos landmarks espaciales en estos videos. Si existe `pose_metadata.csv` válido se calcula detección directa; sin ese archivo `direct_rate` y `direct_tp` son null, no asumimos que una pose recuperada fue detectada. No usar estos JSON como entradas a la agregación del benchmark.

Se guardan `metrics.json` (evaluador local-v1, PCK@10 y tolerancia ±5 cuadros), `metadata.json` (rutas, hashes, dimensiones, FPS, modo y disponibilidad de procedencia) y, en modos con eventos, `event_matches.csv`. Este último conserva todos los TP, FP y FN, incluso predicciones duplicadas; reutiliza el emparejador óptimo del evaluador. El desfase firmado es cuadro predicho menos cuadro GT: positivo indica retraso. FP no tiene cuadro GT; FN no tiene cuadro predicho. Los hashes identifican archivos evaluados, pero no demuestran que las predicciones y referencias se produjeron sobre el mismo video: debemos garantizar esa correspondencia y mantener archivos inmutables durante la evaluación. Los directorios de salida son nuevos; no se sobrescriben. Si falla una escritura, no utilizar esa salida parcial.

Una prueba individual utilizada para ajustar parámetros es evidencia de desarrollo, no evaluación independiente. No sustituimos los resultados de DexYCB ni los tres videos de entrega por esta prueba.
