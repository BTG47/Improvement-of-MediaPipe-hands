# Hand Manipulation — infraestructura de investigación

Candidato a MVP, no sistema mejorado final. Consultar [cierre del MVP](docs/MVP_RELEASE.md) para evidencias y comprobaciones pendientes; [contrato](docs/CONTRACT.md) para interfaces y [guía de desarrollo](docs/DEVELOPMENT_GUIDE.md) para contribuciones.

## Inicio

1. Activar el entorno `hand-manipulation` (Python 3.11) según los archivos de dependencias del repositorio.
2. Descargar subject-01 y calibración, configurar `.env` y obtener el modelo según `models/README.md`. Ver `docs/DATA_SETUP.md`.
3. Conservar los manifests congelados y ejecutar `python preparar_datos.py` para preparar referencias. No regenerar splits para seleccionar resultados.
4. Ejecutar `python -m pytest tests/ -q`.
5. Ejecutar `python benchmark.py --config configs/baseline.yaml --split dev --mode full` o reutilizar una caché compatible. Baseline de eventos original provisional hasta aprobar calibración; ver MVP_RELEASE.
6. Abrir `jupyter lab` desde la raíz. Consultar los cuatro notebooks.
7. Anotar videos mediante `python anotar.py --entrada video.mp4` y generar comparaciones mediante `visualizar.py`; ver ANNOTATION_GUIDE.
8. Probar `python correr.py --entrada video.mp4 --salida results/prueba_cli`. `final.yaml` es provisional hasta integrar los métodos mejorados.

No consultar test para ajustar, no usar GT en inferencia y no corregir predicciones manualmente. Los resultados locales no equivalen al evaluador oficial.
