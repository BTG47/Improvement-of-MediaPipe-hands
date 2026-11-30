# Reorganización documental

Esta actualización sustituye documentos vigentes sin eliminar el registro histórico. Los 14 originales están en `docs/archive/2026-11-29/`.

| Documento | Función vigente |
|---|---|
| LEEME / TUTORIAL | Entrada y tutorial de uso |
| PROJECT | Requisitos y responsabilidades |
| DEVELOPMENT_GUIDE / OBJECTIVE_1 / OBJECTIVE_2 | Implementación y extensión por integrante |
| EXPERIMENT_GUIDE | Experimentos, caché, ablaciones, integración |
| EVALUATION_GUIDE | Fórmulas, motivación, ejemplos, interpretación y evidencia |
| DATA_SETUP / INFERENCE_GUIDE / ANNOTATION_GUIDE | Preparación y operación |
| CONTRACT / DECISIONS / REPOSITORY | Referencia técnica, decisiones y estructura |
| STATE / MVP_RELEASE | Estado verificable y checklist de liberación |
| IMPLEMENTATION_PLAN | Enlace al plan histórico |
| models/README | Modelo y huella |

Cambios relevantes: baseline original preservado; detector calibrado documentado; runner y CLI reales; uso de --config, --reuse-poses solo events, --limit por grabación; UI v2; diferencia entre GT y predicción; métricas locales vs oficiales; evidencia real vs sintética. No se añaden clases ni cambios de código. Los ejemplos CLAHE, EMA y detector de dos dedos son tutoriales para implementar, no propuestas medidas ni nuevas decisiones obligatorias.

La auditoría se hizo contra documentos compartidos, reconstrucción de los patches disponibles y resultados de ejecución aportados. No se tuvo el árbol Git actual completo ni acceso a los datos locales. Verifica archivos de entorno, manifiestos, estado real de final.yaml y cualquier cambio posterior antes de aplicar y etiquetar.
