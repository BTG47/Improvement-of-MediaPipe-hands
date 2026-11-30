# Estado y pendientes

**Actualización:** la infraestructura ya está implementada; el estado vigente y las comprobaciones de liberación se registran en [MVP_RELEASE.md](MVP_RELEASE.md). El resto de este documento conserva la fotografía histórica del diseño inicial.

Fecha: 29/11/2026. Diseño D01–D96 aprobado. No se ha implementado ni ejecutado el sistema definitivo. La inspección manual del usuario constituye evidencia de estructura, no una prueba de la infraestructura.

## Evidencia disponible

- Auditoría de subject-01: 100 grabaciones, 800 vistas, 58,160 RGB, 7,270 instantes físicos, 20 objetos × 5 grabaciones, lateralidad 50/50, cero inconsistencias de nombres. 100 pose.npz auxiliares.
- NPZ muestreados: cuadro 0 con joint_2d=-1 y sin máscara de mano; cuadros 36 y 71 con 21 puntos y máscara ID255. Superposición visual razonable en cuadro 36, una cámara.
- pose.npz de primera grabación: pose_y (72,4,7) y pose_m (72,1,51). Toolkit confirma orden de cuaterniones xyzw y traslación final. El visor descarta pose identidad con traslación cero; incorporar comprobación de sentinela.
- Gráfica de primera grabación: reposo aproximado 0–29, movimiento inicial 30–35, sostenido desde 36; evento 36 es candidato, no GT definitivo. Traslaciones graficadas suponiendo metros.

## Pendientes de resolución durante implementación

| Pendiente | Criterio para cerrar |
|---|---|
| Entorno | Probar Python y versiones de MediaPipe, NumPy, OpenCV, PyYAML, pytest, Jupyter, pandas, matplotlib y demás dependencias necesarias; fijar versiones compatibles en un solo entorno Conda. |
| Datos físicos | Confirmar ubicación de calibration.tar.gz extraído; decodificar imágenes/anotaciones y verificar integridad; no declarar dataset íntegro solo por nombres. |
| Manifiestos | Crear y congelar dev/val/test reproducibles con restricciones D17/D72. |
| Landmarks | Validar orden anatómico y casos parciales/fuera de imagen; definir máscara de validez GT. |
| Visibilidad | Contabilizar discrepancias seg==255 vs joint_2d válido, verificar semántica y fijar definición local. |
| GT temporal | Verificar unidades, sentinelas, frame alignment y calibrar tau/k solo dev. Documentar casos indeterminados. |
| Baseline eventos | Definir umbrales de apertura/velocidad, persistencia, ausencia e inicialización en dev. No confundir con baseline oficial. |
| Evaluador oficial | No disponible; base de índices y detalles de métricas aún desconocidos. Si llega, revisar interfaz y reevaluar sin alterar predicciones. |
| Videos propios | Grabar/anotar/revisar los tres videos; no usar test propio para ajustar sin declarar. |
| Pruebas reales | Ejecutar modelo CPU y baseline dev completo, anotador y visualizador en entorno local; no hay resultados de rendimiento aún. |
| Integración | Compañeros desarrollan métodos, ablan técnicas, comparan E0–E3, congelan final.yaml y completan entrega. |

## Precisiones nuevas del documento (no decisiones adicionales aprobadas)

Se proponen por coherencia operativa: semilla 42; reservar también 20200709_150906 en dev de forma conservadora; raíz DEXYCB_ROOT padre del sujeto; --limit cuenta grabaciones; defaults CLI dev/full/dexycb; FPS 30 para carpetas, --fps opcional; final.yaml provisional puede seleccionar baseline; hashes y campos auxiliares de resultados; recrear refinador si conserva estado; validar sentinela identidad de pose.npz. Revisar estas convenciones al implementar. El usuario aprobó la estrategia general, no necesariamente cada detalle de API. No se fijaron umbrales ni versiones numéricas sin evidencia.

## Cambios prevalentes

D64/B: un entorno, no requirements-dev. D77: robustez complementaria. D81/B y D88/B: entregar MVP completo, no liberar por etapas; implementación interna sigue siendo incremental D95. D82: rama de infraestructura opcional. D17: estrategia confirmada, manifiestos aún no creados. D20/C: preparación explícita con caché versionada.
