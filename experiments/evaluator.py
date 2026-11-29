"""Evaluación local independiente de los algoritmos de inferencia."""
from dataclasses import dataclass, asdict
from .metrics import compute_detection, compute_pck, compute_jitter
from .event_matching import compute_event_metrics

EVALUATION_VERSION = 'local-v1'

@dataclass
class SequenceMetrics:
    """Resultado serializable con métricas y sus suficientes estadísticos."""
    sequence_id: str
    mode: str
    pck_threshold: float
    event_tolerance: int
    detection: dict | None
    pck: dict | None
    jitter: dict | None
    events: dict | None
    version: str = EVALUATION_VERSION

    def to_dict(self):
        return asdict(self)


class Evaluator:
    """Valida identidad, longitud e índices antes de combinar referencias."""
    def __init__(self,pck_threshold=10.0,event_tolerance=5):
        import math
        if not math.isfinite(pck_threshold) or pck_threshold<0 or type(event_tolerance) is not int or event_tolerance<0:
            raise ValueError('Parámetros de evaluación inválidos')
        self.pck_threshold=float(pck_threshold)
        self.event_tolerance=event_tolerance

    def evaluate(self,prediction,ground_truth,mode='full'):
        """Los modos no evaluados se representan mediante None."""
        if mode not in ('pose','events','full'):
            raise ValueError('Modo inválido')
        if prediction.sequence_id!=ground_truth.sequence_id:
            raise ValueError('Identidad de secuencia incompatible')
        frames=ground_truth.frames
        prediction.validate(None if frames is None else len(frames))
        if frames is not None and any(f.frame_index!=i for i,f in enumerate(frames)):
            raise ValueError('Índices GT inválidos')
        if ground_truth.events is not None and any(e.frame_index>=len(prediction.poses) or e.event_type not in ground_truth.evaluated_event_types for e in ground_truth.events):
            raise ValueError('Evento GT inválido')
        pose=mode in ('pose','full')
        return SequenceMetrics(prediction.sequence_id,mode,self.pck_threshold,self.event_tolerance,
            compute_detection(prediction.poses,frames) if pose else None,
            compute_pck(prediction.poses,frames,self.pck_threshold) if pose else None,
            compute_jitter(prediction.poses) if pose else None,
            compute_event_metrics(prediction.events,ground_truth.events,ground_truth.evaluated_event_types,self.event_tolerance) if mode!='pose' else None)
