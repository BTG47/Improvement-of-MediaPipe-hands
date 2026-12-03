"""Ejecuta experimentos reproducibles de DexYCB o videos propios."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import json
import uuid
import yaml
from dotenv import load_dotenv
from data import DexYCBIndex, DexYCBReader, DexYCBAnnotations, VideoReader, VideoAnnotations
from data.splits import load_splits
from data.validation import validate_prepared
from inference import load_config
from experiments.runner import ExperimentRunner, Job
from experiments.results import file_hash

BASE = Path(__file__).resolve().parent


def dexycb_jobs(split, limit):
    """Selecciona grabaciones completas del manifiesto congelado."""
    load_dotenv(BASE/'.env')
    index = DexYCBIndex(os.environ['DEXYCB_ROOT'], os.getenv('DEXYCB_SUBJECT','20200709-subject-01'))
    splits = load_splits(index, BASE/'configs/splits')
    prepared = BASE/'datasets/derived/dexycb'
    config = yaml.safe_load((BASE/'configs/ground_truth.yaml').read_text())
    events = validate_prepared(index, prepared, splits, config)
    ids = sorted(splits[split])
    selected = set(ids if limit is None else ids[:limit])
    jobs = []
    for s in index.list_sequences():
        if s.recording.id not in selected:
            continue
        n = s.recording.num_frames
        jobs.append(Job(s.sequence_id, lambda s=s: DexYCBReader(s),
                        lambda info, s=s: DexYCBAnnotations(s, events),
                        tuple(s.path/f'color_{i:06d}.jpg' for i in range(n)),
                        tuple(s.path/f'labels_{i:06d}.npz' for i in range(n)) + (prepared/'grasp_events.csv',),
                        {'camera': s.camera_id, 'object': s.recording.target_id,
                         'recording': s.recording.id, 'hand_side': s.recording.hand_side}))
    return jobs, len(selected)<len(ids), {'prepared':json.loads((prepared/'metadata.json').read_text()),
                                         'events_hash':file_hash(prepared/'grasp_events.csv')}


def own_jobs(limit):
    """Exige las entradas y anotaciones de los tres videos, salvo prueba parcial."""
    conditions = ['buena_luz', 'poca_luz', 'movimiento_rapido']
    chosen = conditions if limit is None else conditions[:limit]
    jobs = []
    for condition in chosen:
        folder = BASE/'videos_propios'/condition
        video = folder/'video.mp4'
        sid = 'own/'+condition
        refs = (folder/'eventos_gt.csv', folder/'visibilidad_gt.csv')
        for path in (video,*refs):
            if not path.is_file():
                raise FileNotFoundError(path)
        jobs.append(Job(sid, lambda v=video,s=sid: VideoReader(v,s),
                        lambda info,f=folder: VideoAnnotations(f,info), (video,), refs,
                        {'condition':condition}))
    return jobs, len(chosen)<len(conditions), {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--dataset', choices=['dexycb','own'], default='dexycb')
    parser.add_argument('--split', choices=['dev','val','test'])
    parser.add_argument('--mode', choices=['pose','events','full'], default='full')
    parser.add_argument('--limit', type=int, help='Grabaciones completas o videos propios')
    parser.add_argument('--reuse-poses', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--confirm-test', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit debe ser positivo')
    if args.reuse_poses and args.mode not in ('events', 'full'):
        parser.error('--reuse-poses requiere --mode events o full')
    if args.dataset == 'own' and args.split is not None:
        parser.error('--split solo aplica a DexYCB')
    split = (args.split or 'dev') if args.dataset=='dexycb' else None
    if split == 'test' and (not args.confirm_test or args.limit is not None):
        parser.error('Test requiere --confirm-test y partición completa')
    config = load_config(args.config)
    jobs, partial, context = dexycb_jobs(split,args.limit) if args.dataset=='dexycb' else own_jobs(args.limit)
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    output = args.output or BASE/'results'/name
    result = ExperimentRunner(BASE,config,dataset=args.dataset,split=split,mode=args.mode).run(
        jobs,output,partial=partial,reuse=args.reuse_poses,context=context)
    print(json.dumps(result['micro'],indent=2,allow_nan=False))
    print('Salida:',output)


if __name__ == '__main__':
    main()
