# Hand Manipulation — paquete de diseño

Esta versión contiene únicamente especificaciones aprobadas; los comandos descritos en los documentos son objetivos de implementación, no ejecutables incluidos. Comenzar por PROJECT.md y docs/CONTRACT.md. DECISIONS.md conserva D01–D96, STATE.md distingue hallazgos y pendientes, IMPLEMENTATION_PLAN.md organiza el trabajo y REPOSITORY.md define la estructura prevista.

## Flujo previsto para el equipo (una vez implementado)

1. Clonar la versión MVP verificada.
2. Crear un solo entorno: `conda env create -f environment.yml` y `conda activate hand-manipulation`.
3. Descargar subject-01 y calibration.tar.gz por separado; configurar .env desde .env.example. Obtener modelo según models/README.md.
4. Ejecutar obligatoriamente `python preparar_datos.py` antes de benchmark. No generar splits nuevos por cuenta propia.
5. Ejecutar `python benchmark.py --config configs/baseline.yaml --split dev --mode full` o reutilizar baseline compatible.
6. Crear rama por objetivo y configuraciones independientes, seguir contrato y pruebas. No consultar test para ajustar.
7. Ejecutar `python correr.py --entrada video.mp4 --salida resultados/` para comprobar interfaz de entrega.

Las guías definitivas DATA_SETUP.md, DEVELOPMENT_GUIDE.md, EXPERIMENT_GUIDE.md y ANNOTATION_GUIDE.md se completarán con comandos verificados durante implementación. No se han creado archivos de dependencias vacíos ni modelos simulados que puedan confundirse con una solución funcional.
