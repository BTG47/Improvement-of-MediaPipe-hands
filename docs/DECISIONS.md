# Registro de decisiones D01–D96

Fecha de cierre: 29 de noviembre de 2026. Estado: registro histórico de decisiones aprobadas; infraestructura implementada y en cierre documental. Las formulaciones condensan los acuerdos de las diez sesiones. Las convenciones empíricas pendientes se registran en STATE.md. Las decisiones posteriores prevalecen sobre propuestas anteriores incompatibles.

| ID | Decisión acordada | Motivación y alternativa descartada |
|---|---|---|
| D01 | Cuatro subsistemas modulares: datos, inferencia, experimentación y herramientas. | Separar responsabilidades; no scripts aislados ni framework de plugins. |
| D02 | Lector DexYCB ligero basado en formato oficial. | Evitar dependencias antiguas del toolkit completo y conversiones masivas. |
| D03 | Archivos locales CSV, JSON, YAML y formatos originales. | Suficiente sin base de datos ni formatos propietarios. |
| D04 | Procesamiento offline secuencial. | Procesar cada cuadro sin requisito de tiempo real. |
| D05 | Libertad de algoritmos con contratos y evaluación comunes. | Facilitar investigación independiente, no imponer técnicas. |
| D06 | Núcleo `core/` independiente. | Evitar dependencias de modelos y lectores en los contratos. |
| D07 | Dataset original de solo lectura y acceso bajo demanda. | No duplicar 13 GiB ni modificar referencias. |
| D08 | Directorio independiente por ejecución. | Evitar sobrescrituras y preservar trazabilidad. |
| D09 | Causal por defecto; no causal opcional declarado. | Permitir aprovechar video completo sin confundirlo con tiempo real. |
| D10 | Detector recibe RGB y pose predicha. | Permitir geometría y análisis de objetos sin GT. |
| D11 | Refinamiento opcional de secuencia. | Soportar interpolación y suavizado offline. |
| D12 | Generador automático de GT separado de inferencia. | Referencias independientes derivadas del movimiento. |
| D13 | Notebooks reutilizan módulos Python. | Explorar y visualizar sin duplicar lógica. |
| D14 | Interfaz FrameSource y lectores especializados. | Unificar entradas sin imponer almacenamiento. |
| D15 | RGB uint8 a resolución original. | Comparación geométrica y fotométrica consistente. |
| D16 | FrameSource y AnnotationSource independientes. | Evitar acceso accidental a referencias durante inferencia. |
| D17 | Dev/val/test 60/20/20 por grabación física; balance por objeto y lateralidad. | Evitar mezcla de vistas de la misma acción. Distribución respaldada por auditoría; manifiestos congelados posteriormente. |
| D18 | Índice ligero independiente del lector. | Descubrir metadatos sin cargar imágenes. |
| D19 | Consultas genéricas sobre particiones autorizadas. | Facilitar investigación, sin API ni exportador YOLO especializado. |
| D20 | Preparación explícita y caché versionada (C). | Generar referencias reproducibles una vez; rechazar datos obsoletos. |
| D21 | Ruta local mediante .env. | Portabilidad entre equipos. |
| D22 | Manifiestos con identificadores independientes de rutas. | Compartir particiones en Git. |
| D23 | Detener evaluación ante inconsistencias. | No excluir datos silenciosamente. |
| D24 | Consultas mínimas, extender solo por necesidad. | Evitar sobreingeniería. |
| D25 | Frame de solo lectura; copia al modificar. | Evitar contaminación entre componentes. |
| D26 | Pose NumPy (21,2) float32 en píxeles originales. | Cumplir formato y facilitar PCK. |
| D27 | Pose ausente representada por None. | No introducir coordenadas ficticias. |
| D28 | Registrar PoseSource. | Diferenciar recuperación temporal y observación visual. |
| D29 | Predicción pública completa o ausente. | Compatible con 21 puntos exigidos; máscaras internas libres. |
| D30 | Evento con índice, tipo y confianza opcional. | Diferenciar transición discreta de estado persistente. |
| D31 | GroundTruth independiente con disponibilidad explícita. | No confundir ausencia de referencia con ausencia del evento. |
| D32 | Poses en memoria, imágenes bajo demanda. | Reducir uso de RAM. |
| D33 | Interfaces mediante ABC. | Contratos explícitos verificables. |
| D34 | FrameSource reiterable y acceso aleatorio independiente. | Permitir varias pasadas offline. |
| D35 | Reset obligatorio por secuencia y cámara. | Evitar contaminación temporal. |
| D36 | Implementación interna libre del estimador. | Contrato mínimo, sin cadena obligatoria de filtros. |
| D37 | PoseRefiner independiente y opcional. | Habilitar métodos no causales y ablación. |
| D38 | EventDetector recibe fuente y trayectoria completa. | Permitir algoritmos causales y ventanas futuras. |
| D39 | Registro explícito y YAML. | Configurar sin plugins dinámicos. |
| D40 | InferencePipeline común para correr.py y benchmark.py. | Evaluar el mismo sistema que se entrega. |
| D41 | MediaPipe VIDEO con tracking interno. | Referencia justa sin descartar funcionalidad original. |
| D42 | Parámetros estándar registrados, sin mejoras externas. | Baseline congelado; no debilitarlo artificialmente. |
| D43 | Reiniciar o recrear instancia MediaPipe por secuencia. | Aislar estado y timestamps. |
| D44 | Detector geométrico provisional, comparar con oficial si llega. | No bloquear investigación; no afirmar equivalencia. |
| D45 | Ausencia breve conserva estado; después desconocido. | Pérdida de mano no significa soltar. |
| D46 | Modos pose, events y full. | Independencia de ambos objetivos. |
| D47 | Reutilizar predicciones compatibles con metadatos. | Reducir cómputo y controlar entradas. |
| D48 | baseline.yaml y final.yaml independientes. | Preservar referencia congelada. |
| D49 | Poses disponibles en cuadros visibles cuentan en DR local; procedencia separada. | Medir cobertura sin confundirla con detección directa. |
| D50 | Anotar intervalos de no visibilidad en videos propios. | Denominador de detección verificable. |
| D51 | PCK global principal y condicionado complementario. | Penalizar ausencia sin ocultar calidad de cuadros detectados. |
| D52 | Jitter de tripletas consecutivas, soporte común y cobertura. | Evitar sesgo por pérdidas y comparar estabilidad. |
| D53 | Emparejamiento óptimo uno a uno por tipo y ±5 cuadros. | No duplicar TP; maximizar pares y minimizar error. |
| D54 | Micro principal, macro complementario y desglose. | Interpretar resultados globales y por secuencia. |
| D55 | Valores originales y diferencias absolutas y relativas. | Distinguir puntos porcentuales de porcentajes relativos. |
| D56 | Evaluador local independiente y predicciones reutilizables. | Prepararse para evaluador externo desconocido. |
| D57 | Auditoría --inspect-only con JSON y CSV. | Inspeccionar antes de generar referencias. |
| D58 | Exploración mediante notebooks y módulos compartidos. | Evitar aplicación gráfica adicional. |
| D59 | Anotador OpenCV con teclado. | Navegación precisa de cuadros. |
| D60 | Visibilidad en CSV de intervalos inclusivos separado. | Anotar eficientemente sin repetir filas. |
| D61 | Misma persona, objetos y perspectiva cuando viable. | Controlar variables de luz y movimiento. |
| D62 | Visualizar predicciones almacenadas. | Evidencia corresponde a métricas. |
| D63 | Notebooks de resultados con validación de compatibilidad. | No recalcular métricas de forma divergente. |
| D64 | Un único requirements.txt y entorno (B). | No mantener dos entornos. |
| D65 | pose.npz como fuente de GT de agarre. | Una trayectoria por grabación en lugar de miles de NPZ. |
| D66 | Un evento físico compartido entre vistas sincronizadas. | Evitar duplicación de referencias y discrepancias entre cámaras. |
| D67 | joint_2d directo previa comprobación anatómica. | Evaluar en píxeles sin reproyección. |
| D68 | Validez de landmarks y visibilidad por máscara separadas. | Una mano anotada puede estar ocluida. |
| D69 | Inicio por umbral de desplazamiento y persistencia. | Evitar ruido aislado; parámetros fijados posteriormente en 0.003 y persistencia 3. |
| D70 | Calibrar GT exclusivamente en dev. | No adaptar referencia a test ni a predicciones. |
| D71 | Referencia indeterminada explícita. | No inventar eventos ni tratarlos como negativos. |
| D72 | Grabaciones exploradas detalladamente en dev. | Evitar contaminación del test. |
| D73 | Conda con environment.yml que referencia requirements.txt. | Un solo inventario de dependencias Python. |
| D74 | ExperimentRunner y benchmark.py comunes. | Evitar ciclos de evaluación duplicados. |
| D75 | Subconjuntos rápidos con IDs registrados. | Depurar sin ejecutar todo el dataset. |
| D76 | Ablaciones mediante YAML independientes. | Medir aporte de cada técnica sin framework de búsqueda. |
| D77 | Robustez sintética opcional, fuera del MVP. | Priorizar entregables obligatorios. |
| D78 | Directorio por ejecución con config, resultados y metadatos. | Reproducibilidad y auditoría. |
| D79 | Detener experimento fallido; conservar parciales. | No reportar evaluaciones incompletas como completas. |
| D80 | Confirmación explícita de test y configuración congelada. | Prevenir uso accidental del conjunto final. |
| D81 | Completar todo el MVP antes de liberar (B). | Disponibilidad futura limitada; autonomía del equipo. No obliga robustez opcional. |
| D82 | rama estable (master en el repositorio actual) y ramas por objetivo; infraestructura opcional. | Git sencillo, sin GitFlow. |
| D83 | Propiedad de módulos y cambios consensuados. | Evitar conflictos de contrato. |
| D84 | Documentar decisiones, razones, alternativas y requerimientos. | Defender metodología e ingeniería. |
| D85 | Código y metadatos en Git, pesados externos. | Evitar repositorio de 13 GiB. |
| D86 | Matriz E0–E3 de integración. | No asumir que mejorar pose mejora eventos. |
| D87 | correr.py con configuración final e independiente de evaluación. | Demo sobre entrada desconocida. |
| D88 | Liberar infraestructura completa y verificada (B). | Equipo autónomo desde la entrega. |
| D89 | Pytest unitario, integración y E2E. | Verificar comportamiento en múltiples niveles. |
| D90 | Fixtures sintéticos y pruebas reales adicionales. | Pruebas rápidas sin depender de descarga. |
| D91 | Pruebas de splits, aislamiento GT y reset. | Reducir leakage accidental. |
| D92 | Pruebas matemáticas con resultados conocidos. | Detectar errores de evaluación. |
| D93 | Pruebas exactas de CSV. | Cumplir interfaz oficial. |
| D94 | Pruebas automáticas de lógica y manuales de GUI. | Evitar automatización gráfica innecesaria. |
| D95 | Implementación incremental por dependencias. | Detectar fallos temprano. |
| D96 | Definition of Done completa antes de liberar. | Código existente no equivale a infraestructura operativa. |


## Resoluciones posteriores al diseño (no nuevas decisiones numeradas)

- Entorno único Python 3.11.18; versiones registradas en DATA_SETUP. Modelo real CPU probado, hash fijado.
- Manifiestos 60/20/20 congelados, seed 42; caché preparada con 0.003/3 y sin referencias indeterminadas en la ejecución reportada. Mantener la distinción entre validez y visibilidad, y la auditoría anatómica pendiente.
- Baseline simple implementado solo con apertura relativa; se calibró en dev con 42 configuraciones; candidato 15 seleccionado por F1, precision, error y orden. Preservamos original y calibrado.
- Runner implementado con modos, hashes, no sobrescritura, test completo confirmado y reutilización solo en events. No afirmar aislamiento criptográfico total ni determinismo absoluto.
- Anotador evolucionó a ventana redimensionable, ayuda, botones, línea temporal y feedback; se mantiene CSV y OpenCV. Visualizador verificado localmente según el usuario.
- Se reportan 95 tests locales aprobados. Se distingue CLI sobre MP4 comparativo de prueba sobre video original. Pendientes, evidencias y tag en STATE/MVP_RELEASE.
- Los documentos originales permanecen byte por byte en archive; estas resoluciones registran la implementación observada, no sustituyen acuerdos del equipo.
