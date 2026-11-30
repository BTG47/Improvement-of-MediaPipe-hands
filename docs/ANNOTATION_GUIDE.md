# Anotación y visualización

Grabemos los tres videos originales, 30 FPS, 30–60 segundos, cinco objetos trasladados entre dos cajas. Usaremos las carpetas `videos_propios/buena_luz`, `poca_luz`, `movimiento_rapido`, cada una con `video.mp4`. Evitar cortes y mantener mano y cajas visibles. Anotamos sin consultar predicciones. Agarre: inicio del movimiento por agarre efectivo; suelta: deja de sujetar; visible: parte reconocible de la mano. Pidamos a otro integrante revisar las referencias sin ver predicciones.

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

Marquemos visibilidad primero en cuadro 0 y recorrer en orden temporal. Revisar transiciones existentes antes de editarlas. Los cuadros son base cero. Se exige visibilidad completa; se advierte si no hay diez eventos alternados o si comparten cuadro. El guardado reemplaza las anotaciones existentes (guardar copia antes de editar si se necesita historial). La aplicación nunca altera el video. La navegación hacia atrás vuelve a decodificar desde el inicio; la reproducción es nominal, no garantiza tiempo real. El video debe tener FPS constante y conteo válido. Los CSV se escriben individualmente mediante reemplazo atómico, no como transacción conjunta.

## Comparación visual

```bash
python visualizar.py --baseline results/E0_dev --candidate results/E3_dev --sequence 20200709-subject-01/20200709_141754/836212060125 --output results/comparison.mp4
```

Usar ejecuciones completadas del mismo modo, mismos IDs, partición y referencias. Se verifica identidad RGB, huellas de predicciones y referencia actual de la vista. No se ejecutan modelos. Se genera MP4 sin audio con los dos paneles y eventos del cuadro. Para probar sin candidato, usar el baseline en ambos argumentos; esto solo verifica el mecanismo, no demuestra mejoras. Para videos propios usar `--sequence own/buena_luz` y resultados de `--dataset own`. La herramienta usa el conjunto de entradas propio definido en benchmark (los tres videos deben existir). No sobrescribe salidas. Exploración DexYCB limitada a dev/val.


## Ejemplo completo: mi video de buena luz

1. Grabo un video original constante de 30 FPS, 30–60 s, cinco objetos de caja a caja. Lo guardo en `videos_propios/buena_luz/video.mp4` (sin marcas ni recortes temporales).
2. Ejecuto `python anotar.py --entrada videos_propios/buena_luz/video.mp4 --width 1280 --height 850`. H muestra los controles. Pauso en el cuadro 0 y marco V si la mano aparece o N si no. Solo marco cambios de estado; la marca se extiende hasta el siguiente cambio existente.
3. Recorro cuadro a cuadro alrededor de cada transición. G en el primer movimiento por agarre efectivo, S cuando deja de sujetar. No etiqueto todos los cuadros de un objeto sostenido. Compruebo 5 G y 5 S alternados y sin cuadro repetido. Si no los tengo, reviso el video; no invento transiciones.
4. Si la mano sale o queda totalmente oculta, N; cuando reaparece, V. Una mano parcialmente visible y reconocible cuenta como visible. Si siempre aparece, basta V desde cero. La visibilidad se usa para DR, no para decidir si está sujetando.
5. Guardo con Enter. Reabro y reviso la línea temporal, luego pido revisión cruzada. Uso Esc para cerrar.

Ejemplo hipotético de intervalos para 100 cuadros: N en 0, V en 20, N en 80; archivos:

```csv
inicio,fin,visible
0,19,0
20,79,1
80,99,0
```

```csv
cuadro,evento
42,agarrar
72,soltar
```

El segundo CSV ilustra solo dos transiciones, no un video definitivo de cinco objetos. Ambos archivos GT quedan al lado de video.mp4 salvo que se use `--salida`. Conservamos los originales y una copia de GT si hacemos revisiones. No confundimos `eventos_gt.csv` con `eventos.csv` (predicción). Después ejecutamos benchmark own según el tutorial. E0/E3 deben existir para la comparación real; mientras tanto se puede usar el mismo run dos veces.

## Pruebas individuales y guardado

Si Guardar no responde, compruebo primero el contador de visibilidad: todos los cuadros deben estar anotados, incluyendo los iniciales. Marco V/N según corresponda desde cuadro cero; no significa que toda la mano deba estar visible. Si el diálogo de salida oculta el mensaje de error, cancelo y corrijo los intervalos. El guardado incompleto está prohibido deliberadamente. Para evaluar un solo video uso [evaluación individual](EVALUATION_GUIDE.md#9-evaluación-individual). Para dibujar sus predicciones sin GT:

```bash
python visualizar_video.py --entrada ../PruebaSubirConLaMano.mp4 --predicciones results/cli_original_01 --salida results/prueba_mano.mp4 --indices
```

El MP4 no incluye audio y conserva el orden de cuadros. El último evento mostrado es historial, no un estado físico confirmado. Uso el mismo video original que procesé; los CSV oficiales no autentican su origen.
