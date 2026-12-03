"""Congela E2/E3 y ablaciones desde una calibración de desarrollo completada."""
import argparse
import json
from pathlib import Path
import yaml
from inference import build_pipeline

BASE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    args = parser.parse_args()
    root = args.calibration
    meta = json.loads((root/'calibration.json').read_text())
    if (meta['dataset'], meta['split']) != ('dexycb', 'dev') or len(meta['sequence_ids']) != 480:
        raise ValueError('Se requiere calibración completa de dev')
    selected = yaml.safe_load((root/'selected.yaml').read_text())
    baseline = yaml.safe_load((BASE/'configs/baseline_calibrated.yaml').read_text())
    pose = yaml.safe_load((BASE/'configs/experiments/pose_candidate.yaml').read_text())
    if any(selected.get(k) != baseline.get(k) for k in ('estimator','refiner','seed')):
        raise ValueError('La calibración debe usar las poses del baseline')
    event = selected['event_detector']
    if event['method'] != 'motion_grasp' or any(meta['selected'][k] != v for k,v in event['params'].items()):
        raise ValueError('Configuración seleccionada incompatible con la calibración')
    configs = {
        'configs/experiments/events_calibrated.yaml': dict(baseline, name='E2_events_calibrated', event_detector=event),
        'configs/final.yaml': dict(pose, name='E3_integrated', event_detector=event),
    }
    from tools.calibrate_motion_events import ABLATIONS
    for name, change in ABLATIONS.items():
        configs[f'configs/experiments/calibrated_{name}.yaml'] = dict(baseline, name=name, event_detector=dict(event, params=dict(event['params'], **change)))
    for cfg in configs.values():
        build_pipeline(cfg)
    for path, cfg in configs.items():
        (BASE/path).write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(path)


if __name__ == '__main__':
    main()
