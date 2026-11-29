"""Persistencia de resultados, huellas y reutilización de poses verificable."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from core import HandPose, PoseSource, Handedness, Event, EventType, SequencePrediction


def load_prediction(folder, sequence_id):
    """Reconstruye la predicción exportada desde cero, sin completar ausencias."""
    folder=Path(folder)
    with (folder/'puntos.csv').open(newline='') as f:
        reader=csv.DictReader(f)
        columns=[f'{a}{i}' for i in range(21) for a in ('x','y')]
        if reader.fieldnames!=['cuadro',*columns]:
            raise ValueError('Cabecera de puntos inválida')
        points=list(reader)
    with (folder/'pose_metadata.csv').open(newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=['cuadro','source','handedness','confidence']:
            raise ValueError('Cabecera de procedencia inválida')
        metadata=list(reader)
    poses=[]
    for i,(p,m) in enumerate(zip(points,metadata,strict=True)):
        if int(p['cuadro'])!=i or int(m['cuadro'])!=i:
            raise ValueError('Índices incompatibles')
        coords=[p[k] for k in columns]
        if any(coords) and not all(coords):
            raise ValueError('Pose parcial')
        landmarks=np.asarray(coords,dtype=np.float32).reshape(21,2) if any(coords) else None
        poses.append(HandPose(i,landmarks,PoseSource(m['source']),Handedness(m['handedness']),float(m['confidence']) if m['confidence'] else None))
    with (folder/'eventos.csv').open(newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=['cuadro','evento']:
            raise ValueError('Cabecera de eventos inválida')
        events=[Event(int(r['cuadro']),EventType(r['evento'])) for r in reader]
    return SequencePrediction(sequence_id,poses,events)




def digest(value):
    """Huella de un objeto JSON serializable."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def files_hash(paths):
    """Huella ordenada del contenido, independiente de rutas absolutas."""
    return digest([(Path(p).name, file_hash(p)) for p in paths])


def write_json(path, value):
    """Actualización atómica de metadatos y resultados."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def prediction_folder(run, sequence_id):
    parts = sequence_id.split('/')
    if any(p in ('', '.', '..') or '\\' in p for p in parts):
        raise ValueError('Identificador de secuencia inseguro')
    return Path(run).joinpath('predictions', *parts)


def prediction_hash(folder):
    return files_hash([folder / n for n in ('puntos.csv', 'pose_metadata.csv', 'eventos.csv')])


def reuse_prediction(run, sequence_id, signature, identity):
    """Solo reutiliza poses de ejecuciones completas y entradas idénticas."""
    run = Path(run)
    meta = json.loads((run / 'metadata.json').read_text())
    if meta['status'] != 'completed' or meta['pose_signature'] != signature:
        raise ValueError('Caché no completada o configuración de pose incompatible')
    entry = meta['sequences'].get(sequence_id)
    if entry is None or entry['input'] != identity:
        raise ValueError(f'Entrada de caché incompatible: {sequence_id}')
    folder = prediction_folder(run, sequence_id)
    if prediction_hash(folder) != entry['prediction_hash']:
        raise ValueError('CSV de caché modificado')
    if entry.get('initial_hash') is not None and prediction_hash(folder/'initial') != entry['initial_hash']:
        raise ValueError('CSV inicial de caché modificado')
    pred = load_prediction(folder, sequence_id)
    pred.validate(identity['num_frames'])
    return pred


def write_sequence_table(path, rows):
    """Tabla compacta; los contadores completos permanecen en JSON."""
    columns = [('detection', 'detection_rate'), ('detection', 'direct_rate'),
               ('detection', 'coverage'), ('pck', 'global_pck'),
               ('pck', 'conditional_pck'), ('jitter', 'jitter'),
               ('events', 'precision'), ('events', 'recall'), ('events', 'f1')]
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['sequence_id', *[k for _, k in columns]])
        for r in rows:
            w.writerow([r.sequence_id, *[(getattr(r, g) or {}).get(k) for g, k in columns]])


def compare_runs(baseline, candidate):
    """Compara ejecuciones completas, con idénticas entradas y referencias."""
    from .aggregation import compare_metrics
    from .metrics import common_jitter, jitter_summary
    a, b = Path(baseline), Path(candidate)
    ma, mb = [json.loads((p/'metadata.json').read_text()) for p in (a,b)]
    for m in (ma,mb):
        if m['status'] != 'completed' or set(m['sequences']) != set(m['sequence_ids']):
            raise ValueError('Ejecución incompleta')
    for key in ('dataset','split','mode','input_condition','evaluation_version','evaluation_parameters'):
        if ma[key] != mb[key]:
            raise ValueError(f'Ejecuciones incompatibles: {key}')
    if set(ma['sequence_ids']) != set(mb['sequence_ids']):
        raise ValueError('Subconjuntos incompatibles')
    sums = {'baseline':0.0,'candidate':0.0}
    count = 0
    for sid in ma['sequence_ids']:
        ea, eb = ma['sequences'][sid], mb['sequences'][sid]
        if any(ea[k] != eb[k] for k in ('input','reference_hash')):
            raise ValueError(f'Entradas o referencias distintas: {sid}')
        pa = reuse_prediction(a,sid,ma['pose_signature'],ea['input'])
        pb = reuse_prediction(b,sid,mb['pose_signature'],eb['input'])
        if ma['mode'] != 'events':
            result = common_jitter(pa,pb)
            for key in sums:
                sums[key] += result[key]['sum']
            count += result['baseline']['count']
    sa,sb = [json.loads((p/'metrics.json').read_text()) for p in (a,b)]
    return {'differences':compare_metrics(sa,sb), 'common_jitter': None if ma['mode']=='events' else
            {k:jitter_summary({'sum':v,'count':count}) for k,v in sums.items()}}
