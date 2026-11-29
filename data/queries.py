"""Consultas de investigación con selección explícita de partición."""
from .dexycb_reader import DexYCBReader
from .annotations import DexYCBAnnotations

def get_samples(index,splits,split='dev',target_id=None,hand_side=None):
    """Devuelve vistas filtradas; test no se expone para exploración."""
    if split not in ('dev','val'):
        raise ValueError('Consulta de investigación limitada a dev/val')
    allowed=set(splits[split])
    return [s for s in index.list_sequences() if s.recording.id in allowed and (target_id is None or s.recording.target_id==target_id) and (hand_side is None or s.recording.hand_side==hand_side)]

def get_grasp_events(index,splits,events,split='dev'):
    """Referencias físicas disponibles en la partición autorizada."""
    return {s.recording.id:events[s.recording.id] for s in get_samples(index,splits,split)}

def get_frame_window(sequence,center,radius=5):
    """Lee una ventana RGB; el llamador selecciona una vista autorizada."""
    reader=DexYCBReader(sequence)
    try:
        return [reader.read_frame(i) for i in range(max(0,center-radius),min(sequence.recording.num_frames,center+radius+1))]
    finally:
        reader.close()

def get_dataset_summary(index):
    """Estadísticas estructurales sin leer etiquetas por cuadro."""
    from collections import Counter
    rows=index.list_recordings()
    return {'recordings':len(rows),'sequences':len(index.list_sequences()),'physical_frames':sum(r.num_frames for r in rows),'rgb_frames':sum(r.num_frames*len(r.cameras) for r in rows),'objects':dict(Counter(r.target_id for r in rows)),'hand_sides':dict(Counter(r.hand_side for r in rows)),'min_frames':min(r.num_frames for r in rows),'max_frames':max(r.num_frames for r in rows)}
