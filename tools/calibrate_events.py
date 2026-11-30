"""Calibra la histéresis del baseline exclusivamente en dev, sin inferencia nueva."""
import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path
import csv
import json
import sys
import yaml
from benchmark import BASE, dexycb_jobs
from experiments.runner import pose_signature, _versions
from experiments.results import digest, files_hash, reuse_prediction, write_json
from experiments.event_matching import compute_event_metrics, event_summary
from inference.events.simple_detector import SimpleEventDetector
from core import EventType


def grid(original):
    """Rejilla pequeña prefijada; conserva también la configuración original."""
    candidates = [dict(close_threshold=c, open_threshold=o, persistence=p,
                       max_missing=original['max_missing'])
                  for c,o,p in product((.35,.5,.65,.8),(.5,.65,.8,1.,1.2),(2,3,4)) if c<o]
    return [original.copy()] + [c for c in candidates if c != original]


def rank(row):
    """Maximiza F1 micro; desempata por precisión, error y orden prefijado."""
    return (row['f1'] if row['f1'] is not None else -1,
            row['precision'] if row['precision'] is not None else -1,
            -(row['mean_error_frames'] if row['mean_error_frames'] is not None else float('inf')),
            -row['candidate'])


def evaluate_candidates(samples, candidates):
    """Cada muestra conserva sus poses y referencia; no mezcla vistas ni eventos."""
    rows=[]
    for i, params in enumerate(candidates):
        totals=dict(tp=0,fp=0,fn=0,error_sum=0)
        detector=SimpleEventDetector(**params)
        for source, poses, gt in samples:
            detector.reset(source.get_info())
            try:
                events=detector.detect(source,poses)
            finally:
                detector.close()
            metrics=compute_event_metrics(events,gt.events,gt.evaluated_event_types,5)
            if metrics is not None:
                for k in totals: totals[k]+=metrics[k]
        rows.append(dict(candidate=i,**params,**event_summary(totals)))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=BASE/'results/baseline_dev_01')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    meta=json.loads((args.run/'metadata.json').read_text())
    config=yaml.safe_load((args.run/'config.yaml').read_text())
    if (meta['dataset'],meta['split'],meta['status'],meta['partial'],meta['mode'])!=('dexycb','dev','completed',False,'full'):
        raise ValueError('Se requiere baseline completo de dev')
    if digest(config)!=meta['config_hash'] or config['event_detector']['method']!='simple' or config['refiner'] is not None or config['estimator']['method']!='mediapipe':
        raise ValueError('Configuración baseline incompatible')
    if meta['evaluation_version']!='local-v1' or meta['evaluation_parameters']!={'pck_threshold':10.0,'event_tolerance':5}:
        raise ValueError('Evaluador incompatible')
    jobs,partial,context=dexycb_jobs('dev',None)
    ids=[j.sequence_id for j in jobs]
    if partial or len(ids)!=480 or len(set(ids))!=480 or set(ids)!=set(meta['sequence_ids']) or set(ids)!=set(meta['sequences']) or context!=meta['context']:
        raise ValueError('Partición o referencias incompatibles')
    signature=pose_signature(config,BASE)
    signature.update(versions=_versions(),python=sys.version.split()[0])
    args.output.mkdir(parents=True,exist_ok=False)
    samples=[]
    # El detector simple solo necesita SequenceInfo; no recibe referencias ni imágenes GT.
    class InfoOnly:
        def __init__(self,info): self.info=info
        def get_info(self): return self.info
    for i,job in enumerate(jobs,1):
        source=job.source_factory()
        try:
            info=source.get_info()
            identity=dict(asdict(info),rgb_hash=files_hash(job.rgb_paths))
            pred=reuse_prediction(args.run,job.sequence_id,signature,identity)
            if files_hash(job.reference_paths)!=meta['sequences'][job.sequence_id]['reference_hash']:
                raise ValueError('Referencia modificada: '+job.sequence_id)
            gt=job.annotation_factory(info).get_ground_truth()
            samples.append((InfoOnly(info),tuple(pred.poses),gt))
        finally:
            source.close()
        if i%40==0: print(f'Validación: {i}/{len(jobs)}',flush=True)
    candidates=grid(config['event_detector']['params'])
    rows=evaluate_candidates(samples,candidates)
    reference=json.loads((args.run/'metrics.json').read_text())['micro']['events']
    if any(rows[0][k]!=reference[k] for k in ('tp','fp','fn','error_sum')):
        raise ValueError('No se reprodujo el baseline original; no se seleccionará candidato')
    best=max(rows,key=rank)
    with (args.output/'candidates.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    selected=dict(config,name='baseline_calibrated')
    selected['event_detector']=dict(method='simple',params={k:best[k] for k in config['event_detector']['params']})
    (args.output/'selected.yaml').write_text(yaml.safe_dump(selected,sort_keys=False))
    report=dict(dataset='dexycb',split='dev',source_run=str(args.run),source_config_hash=meta['config_hash'],sequence_ids=ids,context=context,original=rows[0],selected=best,candidates=len(rows),selection='micro F1, precision, temporal error, grid order')
    write_json(args.output/'calibration.json',report)
    print(json.dumps({'original':rows[0],'selected':best},indent=2))


if __name__=='__main__': main()
