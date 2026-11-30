# Evaluación local v1

Implementa D49–D56 y los criterios matemáticos de la sesión 10. No equivale al evaluador oficial desconocido. No hay inferencia ni acceso a GT desde los algoritmos de pose o eventos.

## Métricas

- Detection Rate: TP / cuadros visibles, en porcentaje. Se incluyen poses recuperadas; la tasa directa cuenta únicamente DETECTED. Se conservan FP, FN, TN y visibilidad desconocida; cobertura = poses disponibles / cuadros totales.
- PCK global: puntos GT finitos y no sentinela (-1,-1) a distancia <=10 px, dividido por todos los puntos GT válidos. Ausencia predicha penalizada. PCK condicionado divide por puntos GT válidos con pose disponible. No se filtra PCK por máscara de visibilidad: la validez geométrica se conserva independiente. Ambos en porcentaje, con conteos por landmark.
- Jitter: norma de la segunda diferencia en tripletas consecutivas de poses disponibles, px/cuadro². Se cuentan las tripletas por landmark. No se rellenan huecos. `common_jitter` restringe a soporte compartido entre dos predicciones de la misma secuencia; verificar identidad real de entrada antes de usarlo.
- Eventos: programación dinámica por tipo, orden temporal, máxima cardinalidad y mínimo error absoluto, tolerancia inclusiva de cinco cuadros. El orden preservado no pierde una solución óptima para distancia absoluta en una dimensión. Duplicados conservados. Precision, recall y F1 en proporciones [0,1]. DexYCB solo evalúa agarrar; videos propios ambos tipos. Referencias indeterminadas no son negativos.
- Denominador nulo: None, serializable como null. F1 es cero si hay FN o FP sin TP. PCK de videos sin referencias espaciales es null.

## Uso

```python
from experiments import Evaluator, aggregate_metrics, compare_metrics
result = Evaluator().evaluate(prediction, ground_truth, mode='full')
print(result.to_dict())
summary = aggregate_metrics([result])
```

Micro suma contadores antes de dividir. Macro promedia valores definidos por secuencia, informando incluidas/excluidas. La función `compare_metrics` revisa IDs, versión, modo y parámetros; el futuro runner deberá verificar también huellas de entradas y referencias antes de comparar. Delta absoluto de DR/PCK/F1 en puntos porcentuales, jitter en px/cuadro²; signo favorable positivo. Delta relativo indefinido si baseline cero. Comparar jitter también sobre soporte común.

## Smoke test real

Desde la raíz, con el entorno activado y datos preparados:

```bash
python -m tools.smoke_evaluation
```

Lee los tres CSV de `results/smoke_inference` correspondientes exclusivamente a la vista 20200709_141754/836212060125. No vuelve a ejecutar MediaPipe. Esa carpeta no tiene manifiesto de procedencia: el usuario debe garantizar que corresponde a esa vista y configuración. El script verifica cabeceras, filas, tipos, identidad declarada, longitud y caché preparada, pero no puede autenticar el origen de los CSV. Guarda `results/smoke_evaluation.json` sin sobreescribir. Para repetir use `--output results/smoke_evaluation_002.json`. No usar esta herramienta para test ni para comparar otras vistas.

## Limitaciones

La visibilidad por máscara y las referencias temporales locales son convenciones provisionales frente al evaluador oficial. Los ocho puntos de vista de una grabación no son acciones independientes. La agregación por cámara/objeto y el control de huellas entre ejecuciones se integrarán en el runner. No se calcula un ranking oficial. La prueba real requiere los datos locales del equipo.
