"""Evalúa los CSV de la prueba de inferencia conocida sin repetir el modelo."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
import yaml
from dotenv import load_dotenv
from core import HandPose, PoseSource, Handedness, Event, EventType, SequencePrediction
from data import DexYCBIndex
from data.annotations import DexYCBAnnotations
from data.splits import load_splits
from data.validation import validate_prepared
from experiments import Evaluator

BASE=Path(__file__).resolve().parents[1]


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


def main():
    """Compara exclusivamente la vista conocida de dev con su referencia local."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',type=Path,default=BASE/'results/smoke_inference')
    parser.add_argument('--output',type=Path,default=BASE/'results/smoke_evaluation.json')
    args=parser.parse_args()
    load_dotenv(BASE/'.env')
    index=DexYCBIndex(os.environ['DEXYCB_ROOT'],os.getenv('DEXYCB_SUBJECT','20200709-subject-01'))
    rid=f'{index.subject}/20200709_141754'
    splits=load_splits(index,BASE/'configs/splits')
    if rid not in splits['dev']:
        raise ValueError('Grabación no pertenece a dev')
    sequence=index.get_sequence(f'{rid}/836212060125')
    config=yaml.safe_load((BASE/'configs/ground_truth.yaml').read_text())
    events=validate_prepared(index,BASE/'datasets/derived/dexycb',splits,config)
    pred=load_prediction(args.predictions,sequence.sequence_id)
    gt=DexYCBAnnotations(sequence,events).get_ground_truth()
    result=Evaluator().evaluate(pred,gt).to_dict()
    result['missing_frames']=[{'frame':p.frame_index,'visible':gt.frames[p.frame_index].hand_visible} for p in pred.poses if p.landmarks is None]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':
    main()
