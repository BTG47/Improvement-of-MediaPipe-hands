"""Validación de estructura y huellas reproducibles de entradas."""
import hashlib
from pathlib import Path

def validate_dataset(index):
    """Comprueba correspondencia exacta de índices, no decodificación."""
    for r in index.list_recordings():
        if not (r.path/'pose.npz').is_file():
            raise FileNotFoundError(r.path/'pose.npz')
        for camera in r.cameras:
            folder=r.path/camera
            for prefix,suffix in [('color_','.jpg'),('labels_','.npz'),('aligned_depth_to_color_','.png')]:
                expected={f'{prefix}{i:06d}{suffix}' for i in range(r.num_frames)}
                found={p.name for p in folder.glob(f'{prefix}*{suffix}') if p.is_file()}
                if found!=expected:
                    raise ValueError(f'{folder}: faltan {sorted(expected-found)[:5]}, sobran {sorted(found-expected)[:5]}')

def fingerprint(index):
    """Huella de metadatos y poses globales; no hash de todos los RGB."""
    h=hashlib.sha256()
    for r in index.list_recordings():
        for name in ('meta.yml','pose.npz'):
            h.update(f'{r.id}/{name}'.encode())
            h.update((r.path/name).read_bytes())
    return h.hexdigest()

def validate_prepared(index,output,splits,config):
    """Rechaza caché ausente, incompleta o incompatible con entradas actuales."""
    import csv
    import json
    output=Path(output)
    meta=json.loads((output/'metadata.json').read_text())
    split_hash=hashlib.sha256(json.dumps(splits,sort_keys=True).encode()).hexdigest()
    if (meta.get('version')!=1 or meta.get('input_fingerprint')!=fingerprint(index)
        or meta.get('splits_hash')!=split_hash or meta.get('config')!=config or config.get('calibrated') is not True):
        raise ValueError('Caché obsoleta: ejecutar preparar_datos.py')
    records={r.id:r for r in index.list_recordings()}
    cached=json.loads((output/'index.json').read_text())
    if len(cached)!=len(records) or {f"{r['subject_id']}/{r['recording_id']}" for r in cached}!=set(records):
        raise ValueError('Índice preparado incompleto')
    events={}
    with (output/'grasp_events.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            rid=f"{row['subject_id']}/{row['recording_id']}"
            if rid not in records or rid in events or row['available'] not in ('0','1'):
                raise ValueError('Referencia preparada inválida')
            if row['available']=='1':
                onset=int(row['cuadro'])
                if not 0<=onset<records[rid].num_frames or row['evento']!='agarrar':
                    raise ValueError('Evento preparado fuera de contrato')
                events[rid]=onset
            else:
                if row['cuadro'] or row['evento']:
                    raise ValueError('Referencia indeterminada contiene evento')
                events[rid]=None
    if set(events)!=set(records):
        raise ValueError('Referencias preparadas incompletas')
    return events
