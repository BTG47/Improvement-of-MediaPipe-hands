"""Particiones agrupadas, balanceadas y persistentes por grabación."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import random

NAMES=('dev','val','test')

def generate_splits(index,seed=42,reserve=('20200709_141754','20200709_150906')):
    """Reserva una vista física de cada lado para val/test por objeto."""
    rng=random.Random(seed)
    groups=defaultdict(list)
    for r in index.list_recordings():
        groups[r.target_id].append(r)
    ids=sorted(groups)
    orientations=['left']*(len(ids)//2)+['right']*(len(ids)-len(ids)//2)
    rng.shuffle(orientations)
    result={name:[] for name in NAMES}
    for obj,side in zip(ids,orientations):
        rows=groups[obj]
        chosen=[]
        for split,hand in [('val',side),('test','right' if side=='left' else 'left')]:
            options=sorted(r.id for r in rows if r.hand_side==hand and r.recording_id not in reserve)
            if not options:
                raise ValueError(f'No hay candidatos para objeto {obj}, {hand}')
            pick=rng.choice(options)
            chosen.append(pick)
            result[split].append(pick)
        result['dev'].extend(r.id for r in rows if r.id not in chosen)
    result={k:sorted(v) for k,v in result.items()}
    validate_splits(index,result,reserve)
    return result

def validate_splits(index,splits,reserve=('20200709_141754','20200709_150906')):
    """Exige cobertura, independencia y distribución acordada de subject-01."""
    records={r.id:r for r in index.list_recordings()}
    if set(splits)!=set(NAMES):
        raise ValueError('Particiones incorrectas')
    all_ids=[i for k in NAMES for i in splits[k]]
    if len(all_ids)!=len(set(all_ids)) or set(all_ids)!=set(records):
        raise ValueError('Particiones solapadas o incompletas')
    objects={r.target_id for r in records.values()}
    for name,count in zip(NAMES,(3,1,1)):
        rows=[records[i] for i in splits[name]]
        if Counter(r.target_id for r in rows)!=Counter({o:count for o in objects}):
            raise ValueError(f'Distribución incorrecta: {name}')
        if Counter(r.hand_side for r in rows)!=Counter({'left':len(rows)//2,'right':len(rows)//2}):
            raise ValueError(f'Lateralidad desequilibrada: {name}')
    if any(r.recording_id in reserve and r.id not in splits['dev'] for r in records.values()):
        raise ValueError('Grabación explorada fuera de dev')

def load_splits(index,folder):
    result={k:json.loads((Path(folder)/f'{k}.json').read_text())['recordings'] for k in NAMES}
    validate_splits(index,result)
    return result

def save_splits(index,folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    if any((folder/f'{k}.json').exists() for k in NAMES):
        return load_splits(index,folder)
    result=generate_splits(index)
    for k,rows in result.items():
        (folder/f'{k}.json').write_text(json.dumps({'split':k,'seed':42,'recordings':rows},indent=2)+'\n')
    return result
