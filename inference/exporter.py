"""Exportación del formato académico y metadatos experimentales separados."""
import csv
from pathlib import Path


def export_prediction(prediction, output, *, frame_base=0, include_metadata=False):
    """Escribe una fila por cuadro y conserva eventos duplicados."""
    if type(frame_base) is not int or frame_base not in (0, 1):
        raise ValueError('Base de cuadros inválida')
    prediction.validate()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'puntos.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['cuadro'] + [f'{axis}{i}' for i in range(21) for axis in ('x', 'y')])
        for pose in prediction.poses:
            coords = [''] * 42 if pose.landmarks is None else pose.landmarks.ravel().tolist()
            writer.writerow([pose.frame_index + frame_base, *coords])
    with (output / 'eventos.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['cuadro', 'evento'])
        for event in sorted(prediction.events, key=lambda e: e.frame_index):
            writer.writerow([event.frame_index + frame_base, event.event_type.value])
    if include_metadata:
        with (output / 'pose_metadata.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['cuadro', 'source', 'handedness', 'confidence'])
            for pose in prediction.poses:
                writer.writerow([pose.frame_index + frame_base, pose.source.value, pose.handedness.value, pose.confidence])
