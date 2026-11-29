"""Preparación explícita de DexYCB, sin modificar los archivos originales."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import yaml
from dotenv import load_dotenv
from data import DexYCBIndex
from data.splits import save_splits,load_splits
from data.validation import fingerprint,validate_dataset
from data.grasp_ground_truth import generate_grasp_events
from tools.dataset_inspector import inspect_dataset

BASE=Path(__file__).resolve().parent

def prepare(index,output,splits_folder,config):
    """Genera caché únicamente con configuración explícitamente calibrada."""
    validate_dataset(index)
    if config.get('calibrated') is not True:
        raise ValueError('Calibrar ground_truth.yaml exclusivamente en dev antes de preparar')
    splits=load_splits(index,splits_folder)
    events=generate_grasp_events(index,config['threshold'],config['persistence'])
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    records=[{'subject_id':r.subject_id,'recording_id':r.recording_id,'cameras':r.cameras,'num_frames':r.num_frames,'target_id':r.target_id,'hand_side':r.hand_side} for r in index.list_recordings()]
    (output/'index.json').write_text(json.dumps(records,indent=2)+'\n')
    with (output/'grasp_events.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['subject_id','recording_id','cuadro','evento','available'])
        for rid,onset in events.items():
            w.writerow([*rid.split('/'),'' if onset is None else onset,'' if onset is None else 'agarrar',int(onset is not None)])
    meta={'version':1,'frame_base':0,'input_fingerprint':fingerprint(index),'splits_hash':hashlib.sha256(json.dumps(splits,sort_keys=True).encode()).hexdigest(),'config':config,'indeterminate':sum(v is None for v in events.values())}
    (output/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_mutually_exclusive_group()
    actions.add_argument('--inspect-only',action='store_true')
    actions.add_argument('--freeze-splits',action='store_true')
    parser.add_argument('--root',type=Path)
    parser.add_argument('--subject')
    args=parser.parse_args()
    load_dotenv(BASE/'.env')
    root=args.root or os.getenv('DEXYCB_ROOT')
    if not root:
        parser.error('Configurar DEXYCB_ROOT en .env o --root')
    index=DexYCBIndex(root,args.subject or os.getenv('DEXYCB_SUBJECT','20200709-subject-01'))
    output=BASE/'datasets/derived/dexycb'
    if args.inspect_only:
        print(json.dumps(inspect_dataset(index,output),indent=2))
    elif args.freeze_splits:
        validate_dataset(index)
        print({k:len(v) for k,v in save_splits(index,BASE/'configs/splits').items()})
    else:
        config=yaml.safe_load((BASE/'configs/ground_truth.yaml').read_text())
        print(json.dumps(prepare(index,output,BASE/'configs/splits',config),indent=2))

if __name__=='__main__':
    main()
