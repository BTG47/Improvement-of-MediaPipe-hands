"""Acceso de investigación a datos y resultados, sin ejecutar inferencia."""
import json
import os
from pathlib import Path
import yaml
from dotenv import load_dotenv
from data import DexYCBIndex
from data.splits import load_splits
from data.validation import validate_prepared
from data.queries import get_samples

BASE = Path(__file__).resolve().parents[1]

def research_data(split='dev'):
    """Carga referencias preparadas y selecciona únicamente dev o val."""
    if split not in ('dev','val'):
        raise ValueError('Exploración limitada a dev/val')
    load_dotenv(BASE/'.env')
    index = DexYCBIndex(os.environ['DEXYCB_ROOT'],os.getenv('DEXYCB_SUBJECT','20200709-subject-01'))
    splits = load_splits(index,BASE/'configs/splits')
    config = yaml.safe_load((BASE/'configs/ground_truth.yaml').read_text())
    events = validate_prepared(index,BASE/'datasets/derived/dexycb',splits,config)
    samples = get_samples(index,splits,split)
    return index,samples,{s.recording.id:events[s.recording.id] for s in samples},config

def read_run(run):
    """Carga resultados completados y comprueba los IDs registrados."""
    run = Path(run)
    meta = json.loads((run/'metadata.json').read_text())
    metrics = json.loads((run/'metrics.json').read_text())
    ids = meta['sequence_ids']
    if meta['status']!='completed' or len(set(ids))!=len(ids) or set(ids)!=set(meta['sequences']) or set(ids)!=set(metrics['sequence_ids']):
        raise ValueError('Resultados incompletos o incompatibles')
    return meta,metrics
