# Anotación y visualización

Grabar los tres videos originales, 30 FPS, 30–60 segundos, cinco objetos trasladados entre dos cajas. Usar las carpetas `videos_propios/buena_luz`, `poca_luz`, `movimiento_rapido`, cada una con `video.mp4`. Evitar cortes y mantener mano y cajas visibles. Anotar sin consultar predicciones. Agarre: inicio del movimiento por agarre efectivo; suelta: deja de sujetar; visible: parte reconocible de la mano. Una segunda persona revisa la referencia sin ver predicciones.

```bash
python anotar.py --entrada videos_propios/buena_luz/video.mp4
```

| Tecla | Operación |
|---|---|
| Espacio | Reproducir/pausar |
| Flechas izquierda/derecha | ±1 cuadro |
| A/D | ±10 cuadros |
| G/S | Agarrar/soltar en cuadro actual |
| V/N | Visible/no visible desde cuadro actual hasta siguiente cambio existente |
| U | Deshacer última edición |
| Enter | Guardar |
| H | Abrir/cerrar ayuda integrada (pausa la reproduccion) |
| + / - | Ampliar/reducir la ventana |
| Esc | Salir; si hay cambios, confirmar con otro Esc, guardar y salir con Enter o cancelar con C |

La ventana es redimensionable; también se puede iniciar con `--width 1280 --height 850`. Los controles, la lista de eventos y la línea temporal admiten clics. Las marcas verdes indican agarre y las naranjas suelta; el cursor blanco indica el cuadro actual. La banda inferior muestra visibilidad (verde), no visible (gris) o pendiente (marrón). El estado sin evento indica ausencia de una marca en ese cuadro, no ausencia de agarre físico. Usar Esc para cerrar con confirmación; el cierre mediante la X del sistema puede descartar cambios no guardados según el backend de OpenCV.

Marcar visibilidad primero en cuadro 0 y recorrer en orden temporal. Revisar transiciones existentes antes de editarlas. Los cuadros son base cero. Se exige visibilidad completa; se advierte si no hay diez eventos alternados o si comparten cuadro. El guardado reemplaza las anotaciones existentes (guardar copia antes de editar si se necesita historial). La aplicación nunca altera el video. La navegación hacia atrás vuelve a decodificar desde el inicio; la reproducción es nominal, no garantiza tiempo real. El video debe tener FPS constante y conteo válido. Los CSV se escriben individualmente mediante reemplazo atómico, no como transacción conjunta.

## Comparación visual

```bash
python visualizar.py --baseline results/baseline_dev_01 --candidate results/E3_dev --sequence 20200709-subject-01/20200709_141754/836212060125 --output results/comparison.mp4
```

Usar ejecuciones completadas del mismo modo, mismos IDs, partición y referencias. Se verifica identidad RGB, huellas de predicciones y referencia actual de la vista. No se ejecutan modelos. Se genera MP4 sin audio con los dos paneles y eventos del cuadro. Para probar sin candidato, usar el baseline en ambos argumentos; esto solo verifica el mecanismo, no demuestra mejoras. Para videos propios usar `--sequence own/buena_luz` y resultados de `--dataset own`. La herramienta usa el conjunto de entradas propio definido en benchmark (los tres videos deben existir). No sobrescribe salidas. Exploración DexYCB limitada a dev/val.
