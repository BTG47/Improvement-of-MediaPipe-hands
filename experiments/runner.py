"""Motor secuencial de experimentos; referencias separadas de inferencia."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
import inspect
import sys
from pathlib import Path
import random
import subprocess
import time
import traceback
import numpy as np
import yaml
from inference import build_pipeline, export_prediction
from inference.registry import ESTIMATORS, REFINERS
from .evaluator import Evaluator, EVALUATION_VERSION
from .aggregation import aggregate_metrics
from .results import (digest, file_hash, files_hash, prediction_folder,
                      prediction_hash, reuse_prediction, write_json, write_sequence_table)


@dataclass
class Job:
    """Entrada y referencia diferida; solo la fuente RGB llega al pipeline."""
    sequence_id: str
    source_factory: object
    annotation_factory: object
    rgb_paths: tuple
    reference_paths: tuple
    groups: dict


def _git(base):
    def cmd(*args):
        return subprocess.check_output(['git', *args], cwd=base, stderr=subprocess.DEVNULL, text=True).strip()
    try:
        return {'commit': cmd('rev-parse', 'HEAD'), 'dirty': bool(cmd('status', '--porcelain'))}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'dirty': None}


def pose_signature(config, base):
    """Identifica configuración, modelos y módulos directos del productor de poses."""
    signature = {'seed': config.get('seed', 42)}
    for key, registry in [('estimator', ESTIMATORS), ('refiner', REFINERS)]:
        spec = config.get(key)
        if spec is None:
            signature[key] = None
            continue
        cls = registry[spec['method']]
        path = inspect.getsourcefile(cls)
        params = spec.get('params', {})
        model = params.get('model_path')
        if model is None and 'model_path' in inspect.signature(cls).parameters:
            default = inspect.signature(cls).parameters['model_path'].default
            if default is not inspect.Parameter.empty:
                model = default
        signature[key] = {'spec': spec, 'module_hash': file_hash(path) if path else None,
                          'model_hash': file_hash(Path(base) / model) if model else None}
    return signature


def _versions():
    out = {}
    for package in ('numpy', 'opencv-contrib-python', 'mediapipe', 'scipy', 'PyYAML'):
        try:
            out[package] = version(package)
        except PackageNotFoundError:
            out[package] = None
    return out


class ExperimentRunner:
    """Ejecuta un conjunto fijo de secuencias y conserva evidencia de cada paso."""
    def __init__(self, base, config, *, dataset, split, mode='full', evaluator=None):
        self.base = Path(base)
        self.config = config
        self.dataset, self.split, self.mode = dataset, split, mode
        self.evaluator = evaluator or Evaluator()

    def run(self, jobs, output, *, partial=False, reuse=None, context=None):
        jobs = list(jobs)
        if not jobs or len({j.sequence_id for j in jobs}) != len(jobs):
            raise ValueError('Conjunto vacío o duplicado')
        if self.mode not in ('pose', 'events', 'full') or (reuse and self.mode not in ('events', 'full')):
            raise ValueError('Modo o reutilización inválidos')
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        start = time.monotonic()
        meta = dict(run_id=output.name, dataset=self.dataset, split=self.split, mode=self.mode,
                    status='running', partial=partial, sequence_ids=[j.sequence_id for j in jobs],
                    sequences={}, config_hash=digest(self.config), evaluation_version=EVALUATION_VERSION,
                    git=_git(self.base), seed=self.config.get('seed', 42), versions=_versions(), python=sys.version,
                    evaluation_parameters={'pck_threshold':self.evaluator.pck_threshold,'event_tolerance':self.evaluator.event_tolerance},
                    input_condition='original_rgb', context=context or {},
                    reuse_poses=None if reuse is None else str(Path(reuse).resolve()),
                    started_utc=datetime.now(timezone.utc).isoformat())
        write_json(output/'metadata.json', meta)
        rows = []
        groups = defaultdict(list)
        pipeline = None
        try:
            (output/'config.yaml').write_text(yaml.safe_dump(self.config, sort_keys=False), encoding='utf-8')
            meta['pose_signature'] = pose_signature(self.config, self.base)
            meta['pose_signature']['versions'] = meta['versions']
            meta['pose_signature']['python'] = sys.version.split()[0]
            write_json(output/'metadata.json', meta)
            if reuse:
                import json
                origin = json.loads((Path(reuse)/'metadata.json').read_text())
                if origin['dataset'] != self.dataset or origin['split'] != self.split:
                    raise ValueError('Partición o dataset de caché incompatible')
            pipeline = build_pipeline(self.config)
            with (output/'execution.log').open('w', encoding='utf-8') as log:
                for i, job in enumerate(jobs, 1):
                    # Semilla por secuencia: el orden y subconjunto no alteran el RNG global.
                    seed = int(digest([meta['seed'], job.sequence_id])[:8], 16)
                    random.seed(seed); np.random.seed(seed)
                    source = job.source_factory()
                    try:
                        info = source.get_info()
                        if info.sequence_id != job.sequence_id:
                            raise ValueError('Identidad de fuente incorrecta')
                        identity = dict(asdict(info), rgb_hash=files_hash(job.rgb_paths))
                        folder = prediction_folder(output, job.sequence_id)
                        initial = None
                        def save_initial(pred):
                            if pipeline.refiner is not None:
                                export_prediction(pred, folder/'initial', include_metadata=True)
                        if reuse:
                            initial = reuse_prediction(reuse, job.sequence_id, meta['pose_signature'], identity)
                            if pipeline.refiner is not None:
                                from .results import load_prediction
                                raw = load_prediction(prediction_folder(reuse, job.sequence_id)/'initial', job.sequence_id)
                                raw.validate(info.num_frames)
                                save_initial(raw)
                        pred = pipeline.run(source, mode=self.mode,
                                            cached_poses=None if initial is None else initial.poses,
                                            on_initial_poses=save_initial)
                        export_prediction(pred, folder, include_metadata=True)
                        # La referencia solo se consulta tras terminar la inferencia.
                        gt = job.annotation_factory(info).get_ground_truth()
                        result = self.evaluator.evaluate(pred, gt, mode=self.mode)
                        rows.append(result)
                        write_json(folder/'metrics.json', result.to_dict())
                        meta['sequences'][job.sequence_id] = dict(input=identity,
                            reference_hash=files_hash(job.reference_paths),
                            prediction_hash=prediction_hash(folder),
                            initial_hash=prediction_hash(folder/'initial') if (folder/'initial').exists() else None,
                            groups=job.groups)
                        for key, value in job.groups.items():
                            groups[(key, str(value))].append(result)
                        write_json(output/'metadata.json', meta)
                        line = f'[{i}/{len(jobs)}] {job.sequence_id}'
                        print(line, flush=True); log.write(line+'\n'); log.flush()
                    finally:
                        source.close()
            summary = aggregate_metrics(rows)
            summary['by_group'] = {}
            for (key, value), group_rows in groups.items():
                summary['by_group'].setdefault(key, {})[value] = aggregate_metrics(group_rows)
            write_json(output/'metrics.json', summary)
            write_sequence_table(output/'per_sequence.csv', rows)
            meta['status'] = 'completed'
            return summary
        except BaseException as exc:
            meta['status'] = 'failed'
            meta['error'] = f'{type(exc).__name__}: {exc}'
            with (output/'execution.log').open('a', encoding='utf-8') as log:
                log.write(traceback.format_exc())
            raise
        finally:
            meta['elapsed_seconds'] = time.monotonic()-start
            meta['processed_count'] = len(meta['sequences'])
            write_json(output/'metadata.json', meta)
