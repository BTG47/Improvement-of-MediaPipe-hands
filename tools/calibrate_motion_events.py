"""Calibra MotionGraspDetector en dev reutilizando poses ya calculadas y mide ablaciones.

Uso (solo dev para seleccionar):
    python -m tools.calibrate_motion_events --run results/baseline_dev_01 \
        --output results/calibration_motion_01

Genera:
    candidates.csv   F1/precision/recall de cada combinación de la rejilla
    ablations.csv    variante seleccionada con cada técnica desactivada por separado
    selected.yaml    configuración lista para copiar a configs/experiments/
    calibration.json resumen reproducible

No ejecuta MediaPipe: lee las predicciones de pose del run indicado, que debe ser
un run completo (mode full) del baseline en dev. No accede a val ni a test.
"""
import argparse
import csv
import json
import sys
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import yaml

from benchmark import BASE, dexycb_jobs
from core import EventType
from experiments.event_matching import compute_event_metrics, event_summary
from experiments.results import digest, files_hash, reuse_prediction, write_json
from experiments.runner import pose_signature, _versions
from inference.events.motion_grasp_detector import MotionGraspDetector, compute_signals

SIGNAL_KEYS = ('use_multi_finger', 'smooth_window', 'max_gap')
ABLATIONS = {'sin_multidedo': dict(use_multi_finger=False), 'sin_movimiento': dict(use_motion=False),
             'sin_suavizado': dict(smooth_window=1), 'sin_relleno_huecos': dict(max_gap=0)}


def load_samples(run):
    """Poses del run + referencias de dev, con las mismas comprobaciones que calibrate_events."""
    meta = json.loads((run / 'metadata.json').read_text())
    config = yaml.safe_load((run / 'config.yaml').read_text())
    if (meta['dataset'], meta['split'], meta['status'], meta['partial'], meta['mode']) != ('dexycb', 'dev', 'completed', False, 'full'):
        raise ValueError('Se requiere un run completo de dev en modo full')
    if digest(config) != meta['config_hash']:
        raise ValueError('config.yaml no coincide con metadata.json')
    if meta['evaluation_parameters'] != {'pck_threshold': 10.0, 'event_tolerance': 5}:
        raise ValueError('Evaluador incompatible')
    jobs, partial, context = dexycb_jobs('dev', None)
    ids = [j.sequence_id for j in jobs]
    if partial or set(ids) != set(meta['sequence_ids']) or context != meta['context']:
        raise ValueError('Partición o referencias incompatibles con el run')
    signature = pose_signature(config, BASE)
    signature.update(versions=_versions(), python=sys.version.split()[0])
    samples = []
    for i, job in enumerate(jobs, 1):
        source = job.source_factory()
        try:
            info = source.get_info()
            identity = dict(asdict(info), rgb_hash=files_hash(job.rgb_paths))
            pred = reuse_prediction(run, job.sequence_id, signature, identity)
            if files_hash(job.reference_paths) != meta['sequences'][job.sequence_id]['reference_hash']:
                raise ValueError('Referencia modificada: ' + job.sequence_id)
            gt = job.annotation_factory(info).get_ground_truth()
        finally:
            source.close()
        lm = np.zeros((len(pred.poses), 21, 2))
        valid = np.zeros(len(pred.poses), bool)
        for k, p in enumerate(pred.poses):
            if p.landmarks is not None:
                lm[k], valid[k] = p.landmarks, True
        samples.append((job.sequence_id, lm, valid, gt))
        if i % 40 == 0:
            print(f'Cargadas {i}/{len(jobs)}', flush=True)
    return samples, config, meta, ids


def evaluate(samples, params, cache):
    """Suma TP/FP/FN de agarres; las señales se calculan una vez por combinación."""
    det = MotionGraspDetector(**params)
    key = tuple(params[k] for k in SIGNAL_KEYS)
    totals = dict(tp=0, fp=0, fn=0, error_sum=0)
    for sid, lm, valid, gt in samples:
        if (sid, key) not in cache:
            cache[(sid, key)] = compute_signals(lm, valid, *key)
        events = det._run_states(*cache[(sid, key)])
        m = compute_event_metrics(events, gt.events, gt.evaluated_event_types, 5)
        if m is not None:
            for k in totals:
                totals[k] += m[k]
    return event_summary(totals)


def rank(row):
    return (row['f1'] if row['f1'] is not None else -1,
            row['precision'] if row['precision'] is not None else -1,
            -(row['mean_error_frames'] if row['mean_error_frames'] is not None else float('inf')))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, default=BASE / 'results/baseline_dev_01')
    parser.add_argument('--base', type=Path, default=BASE / 'configs/experiments/events_candidate.yaml')
    parser.add_argument('--grid', type=Path, default=BASE / 'configs/experiments/grid_motion_grasp.yaml')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    base_cfg = yaml.safe_load(args.base.read_text())
    base = base_cfg['event_detector']['params']
    grid = yaml.safe_load(args.grid.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'grid.yaml').write_text(args.grid.read_text())
    (args.output / 'base.yaml').write_text(args.base.read_text())
    samples, run_cfg, meta, ids = load_samples(args.run)
    cache = {}
    rows = []
    keys = list(grid)
    for values in product(*(grid[k] for k in keys)):
        params = dict(base, **dict(zip(keys, values)))
        try:
            MotionGraspDetector(**params)
        except ValueError:
            continue
        rows.append(dict(candidate=len(rows), **params, **evaluate(samples, params, cache)))
        if len(rows) % 5 == 0:
            print(f'Candidatos evaluados: {len(rows)}', flush=True)
    best = max(rows, key=rank)
    params = {k: best[k] for k in base}
    with (args.output / 'candidates.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    ablations = [dict(variante='completo', **evaluate(samples, params, cache))]
    for name, change in ABLATIONS.items():
        ablations.append(dict(variante=name, **evaluate(samples, dict(params, **change), cache)))
    with (args.output / 'ablations.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(ablations[0])); w.writeheader(); w.writerows(ablations)
    selected = dict(run_cfg, name='events_candidate')
    selected['event_detector'] = dict(method='motion_grasp', params=params)
    (args.output / 'selected.yaml').write_text(yaml.safe_dump(selected, sort_keys=False))
    write_json(args.output / 'calibration.json', dict(
        dataset='dexycb', split='dev', source_run=str(args.run), source_config_hash=meta['config_hash'],
        sequence_ids=ids, candidates=len(rows), selected=best, ablations=ablations,
        source_context=meta['context'], source_pose_signature=meta['pose_signature'], grid=grid,
        selection='F1 micro de agarres, luego precisión y error temporal'))
    print(json.dumps(dict(selected=best, ablations=ablations), indent=2, default=str))


if __name__ == '__main__':
    main()
