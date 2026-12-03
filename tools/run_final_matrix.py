"""Ejecuta E0–E3 en modo full, reutilizando exclusivamente poses verificables."""
import argparse
import csv
import json
import sys
from pathlib import Path

from benchmark import BASE, dexycb_jobs, own_jobs
from inference import load_config
from experiments.runner import ExperimentRunner, pose_signature, _versions
from experiments.results import compare_runs, write_json

CONFIGS = {
    'E0': 'configs/baseline_calibrated.yaml',
    'E1': 'configs/experiments/pose_candidate.yaml',
    'E2': 'configs/experiments/events_calibrated.yaml',
    'E3': 'configs/final.yaml',
}


def find_cache(root, config, dataset, split, ids, context):
    """Selecciona un run completo con firma e identidad de partición compatibles.

    ExperimentRunner comprueba además las huellas RGB y de predicciones por vista.
    No se intenta saltar las validaciones si una caché está dañada.
    """
    signature = pose_signature(config, BASE)
    signature.update(versions=_versions(), python=sys.version.split()[0])
    paths = sorted(set(root.glob('*/metadata.json')) | set(root.glob('*/*/metadata.json')))
    for path in paths:
        try:
            meta = json.loads(path.read_text())
            if (meta.get('dataset'), meta.get('split'), meta.get('status'), meta.get('partial')) != (dataset, split, 'completed', False):
                continue
            if (meta.get('pose_signature') != signature or meta.get('context') != context
                    or set(meta.get('sequence_ids', [])) != ids
                    or set(meta.get('sequences', {})) != ids):
                continue
            if config.get('refiner') and any(not item.get('initial_hash') for item in meta['sequences'].values()):
                continue
            return path.parent
        except (OSError, ValueError, TypeError):
            continue
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['dexycb','own'], default='dexycb')
    parser.add_argument('--split', choices=['dev','val','test'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, default=BASE/'results')
    parser.add_argument('--confirm-test', action='store_true')
    args = parser.parse_args()
    if args.dataset == 'own' and args.split is not None:
        parser.error('--split solo aplica a DexYCB')
    split = (args.split or 'dev') if args.dataset == 'dexycb' else None
    if split == 'test' and not args.confirm_test:
        parser.error('Test requiere --confirm-test y parámetros congelados')
    configs = {name: load_config(BASE/path) for name,path in CONFIGS.items()}
    # Comprueba que la matriz aísla los dos factores antes de ejecutar.
    pose = lambda c: (c['estimator'], c.get('refiner'), c.get('seed',42))
    ev = lambda c: c['event_detector']
    if not (pose(configs['E0']) == pose(configs['E2']) and pose(configs['E1']) == pose(configs['E3'])
            and ev(configs['E0']) == ev(configs['E1']) and ev(configs['E2']) == ev(configs['E3'])
            and ev(configs['E2'])['method'] == 'motion_grasp'):
        raise ValueError('Configuraciones E0–E3 incompatibles; congelar primero')
    jobs, partial, context = dexycb_jobs(split,None) if args.dataset=='dexycb' else own_jobs(None)
    ids = {job.sequence_id for job in jobs}
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, cfg in configs.items():
        # Prioriza las poses calculadas en esta misma matriz.
        cache = find_cache(args.output,cfg,args.dataset,split,ids,context) or find_cache(args.cache_root,cfg,args.dataset,split,ids,context)
        print(f'{name}: {"reutiliza " + str(cache) if cache else "inferencia nueva"}', flush=True)
        metrics = ExperimentRunner(BASE,cfg,dataset=args.dataset,split=split,mode='full').run(
            jobs,args.output/name,partial=partial,reuse=cache,context=context)
        m = metrics['micro']
        rows.append(dict(experiment=name, detection_rate=(m['detection'] or {}).get('detection_rate'),
                         global_pck=(m['pck'] or {}).get('global_pck'), jitter=(m['jitter'] or {}).get('jitter'),
                         f1=(m['events'] or {}).get('f1'), tp=(m['events'] or {}).get('tp'),
                         fp=(m['events'] or {}).get('fp'), fn=(m['events'] or {}).get('fn')))
        # Conserva el resumen incluso si el siguiente run no llega a terminar.
        with (args.output/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    for a,b in [('E0','E1'),('E0','E2'),('E0','E3'),('E1','E3'),('E2','E3')]:
        write_json(args.output/f'comparison_{a}_{b}.json',compare_runs(args.output/a,args.output/b))
    print('Resumen:',args.output/'summary.csv')


if __name__ == '__main__':
    main()
