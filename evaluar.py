"""Evalúa predicciones CSV de un video individual sin ejecutar inferencia."""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from core import Event, EventType, GroundTruth, HandPose, Handedness, PoseSource, SequencePrediction
from data import VideoReader, VideoAnnotations
from experiments import Evaluator
from experiments.event_matching import match_events
from experiments.results import file_hash


def rows(path, header):
    """Valida cabecera y longitud de cada fila antes de interpretar valores."""
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.reader(stream)
        if next(reader, None) != header:
            raise ValueError(f'Cabecera inválida: {path}')
        for line, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f'Fila inválida: {path}:{line}')
            yield row


def read_events(path, n):
    """Conserva duplicados; el evaluador decide cuáles son falsos positivos."""
    events = [Event(int(i), EventType(kind)) for i, kind in rows(path, ['cuadro', 'evento'])]
    if any(e.frame_index >= n for e in events):
        raise ValueError(f'Evento fuera de rango: {path}')
    return events


def read_poses(folder, n):
    """Lee CSV oficial y procedencia opcional; nunca infiere procedencia real."""
    metadata = folder / 'pose_metadata.csv'
    meta = list(rows(metadata, ['cuadro', 'source', 'handedness', 'confidence'])) if metadata.exists() else None
    if meta is not None and len(meta) != n:
        raise ValueError('Cantidad de filas de procedencia incompatible')
    columns = ['cuadro'] + [f'{a}{j}' for j in range(21) for a in ('x', 'y')]
    poses = []
    for i, row in enumerate(rows(folder / 'puntos.csv', columns)):
        if i >= n or int(row[0]) != i:
            raise ValueError('Índices de puntos incompatibles')
        coords = row[1:]
        if any(coords) and not all(coords):
            raise ValueError(f'Pose parcial: {i}')
        points = np.asarray(coords, dtype=np.float32).reshape(21, 2) if any(coords) else None
        if meta is not None:
            idx, source, side, confidence = meta[i]
            if int(idx) != i:
                raise ValueError('Índice de procedencia incompatible')
            source, side = PoseSource(source), Handedness(side)
            confidence = float(confidence) if confidence else None
        else:
            # Etiqueta interna de transporte: el núcleo no admite procedencia desconocida.
            # Se ocultan direct_tp y direct_rate en el resultado, no se presume detección real.
            source = PoseSource.MISSING if points is None else PoseSource.DETECTED
            side, confidence = Handedness.UNKNOWN, None
        poses.append(HandPose(i, points, source, side, confidence))
    if len(poses) != n:
        raise ValueError('Cantidad de poses distinta de la cantidad de cuadros')
    return poses, meta is not None


def event_details(predictions, references, tolerance):
    """Usa exactamente el emparejador del evaluador, sin heurística adicional."""
    pairs = match_events(predictions, references, tolerance)
    p_used = {p for p, _ in pairs}
    r_used = {r for _, r in pairs}
    result = [(predictions[p].event_type.value, references[r].frame_index,
               predictions[p].frame_index, predictions[p].frame_index - references[r].frame_index, 'TP')
              for p, r in pairs]
    result += [(e.event_type.value, '', e.frame_index, '', 'FP') for i, e in enumerate(predictions) if i not in p_used]
    result += [(e.event_type.value, e.frame_index, '', '', 'FN') for i, e in enumerate(references) if i not in r_used]
    return sorted(result, key=lambda row: row[1] if row[1] != '' else row[2])


def evaluate_video(entrada, predicciones, referencias, salida, mode='full'):
    """Valida entradas, evalúa un video y guarda evidencia en un directorio nuevo."""
    entrada, predicciones, referencias, salida = map(Path, (entrada, predicciones, referencias, salida))
    if mode not in ('full', 'pose', 'events'):
        raise ValueError('Modo inválido')
    if salida.exists():
        raise FileExistsError(f'La salida ya existe: {salida}')
    reader = VideoReader(entrada)
    try:
        info = reader.get_info()
        n = sum(1 for _ in reader)
    finally:
        reader.close()
    if not n:
        raise ValueError('Video vacío')
    info = replace(info, num_frames=n)
    pose = mode != 'events'
    events = mode != 'pose'
    paths = {'video': entrada}
    if pose:
        poses, provenance = read_poses(predicciones, n)
        paths['puntos'] = predicciones / 'puntos.csv'
        if provenance:
            paths['pose_metadata'] = predicciones / 'pose_metadata.csv'
        path = referencias / 'visibilidad_gt.csv'
        # La lectura compartida admite seleccionar únicamente las referencias necesarias.
        frames = VideoAnnotations(referencias, info).get_ground_truth(include_events=False).frames
        if frames is None:
            raise ValueError('Falta visibilidad_gt.csv para evaluar pose')
        paths['visibilidad_gt'] = path
    else:
        # El contrato exige N poses incluso cuando solo se evalúan eventos.
        poses = [HandPose(i, None, PoseSource.MISSING, Handedness.UNKNOWN) for i in range(n)]
        frames, provenance = None, False
    predicted_events, reference_events = [], None
    if events:
        predicted_events = read_events(predicciones / 'eventos.csv', n)
        reference_events = read_events(referencias / 'eventos_gt.csv', n)
        paths.update(eventos=predicciones / 'eventos.csv', eventos_gt=referencias / 'eventos_gt.csv')
    prediction = SequencePrediction(info.sequence_id, poses, predicted_events)
    gt = GroundTruth(info.sequence_id, frames, reference_events, frozenset(EventType) if events else frozenset())
    evaluator = Evaluator()
    result = evaluator.evaluate(prediction, gt, mode=mode).to_dict()
    if pose and not provenance:
        result['detection']['direct_tp'] = None
        result['detection']['direct_rate'] = None
    details = event_details(predicted_events, reference_events, evaluator.event_tolerance) if events else None
    metadata = {'mode': mode, 'sequence_id': info.sequence_id, 'frames': n, 'fps': info.fps,
                'width': info.width, 'height': info.height, 'pose_provenance_available': provenance if pose else None,
                'input_identity_verified': False, 'evaluation_version': result['version'],
                'inputs': {k: {'path': str(v), 'sha256': file_hash(v)} for k, v in paths.items()}}
    salida.mkdir(parents=True, exist_ok=False)
    for name, value in [('metrics.json', result), ('metadata.json', metadata)]:
        (salida / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    if details is not None:
        with (salida / 'event_matches.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['evento', 'cuadro_gt', 'cuadro_predicho', 'desfase', 'resultado'])
            writer.writerows(details)
    return result, metadata


def print_summary(result, metadata):
    """Presenta porcentajes sin confundir valores indefinidos con cero."""
    def fmt(value, scale=1, suffix=''):
        return 'No disponible' if value is None else f'{value * scale:.2f}{suffix}'
    print(f"Evaluación individual | {metadata['frames']} cuadros | {metadata['mode']}")
    if result['detection'] is not None:
        d = result['detection']
        print(f"Poses disponibles: {d['available']} | DR: {fmt(d['detection_rate'], suffix='%')} | Cobertura: {fmt(d['coverage'], suffix='%')}")
        print(f"Detección directa: {fmt(d['direct_rate'], suffix='%')} | Jitter: {fmt(result['jitter']['jitter'])} px/cuadro²")
        print(f"PCK@10: {fmt(result['pck']['global_pck'], suffix='%')}")
    if result['events'] is not None:
        for kind, e in [('Global', result['events']), *result['events']['by_type'].items()]:
            print(f"{kind}: TP={e['tp']} FP={e['fp']} FN={e['fn']} | Precision={fmt(e['precision'], 100, '%')} Recall={fmt(e['recall'], 100, '%')} F1={fmt(e['f1'], 100, '%')} | Error medio={fmt(e['mean_error_frames'])}")
    print('Aviso: comprobar que los CSV corresponden al mismo video original.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('entrada', 'predicciones', 'referencias', 'salida'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--mode', choices=('full', 'pose', 'events'), default='full')
    args = parser.parse_args()
    try:
        result, metadata = evaluate_video(args.entrada, args.predicciones, args.referencias, args.salida, args.mode)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Error: {exc}\n')
    print_summary(result, metadata)
    print(f'Salida: {args.salida}')


if __name__ == '__main__':
    main()
