"""Baseline local de eventos mediante apertura relativa e histéresis."""
import math
import numpy as np
from core import EventDetector, Event, EventType


class SimpleEventDetector(EventDetector):
    """Detector geométrico provisional; no observa el objeto directamente."""

    def __init__(self, close_threshold=0.35, open_threshold=0.65,
                 persistence=3, max_missing=5):
        if not (math.isfinite(close_threshold) and math.isfinite(open_threshold)
                and 0 < close_threshold < open_threshold):
            raise ValueError('Umbrales de apertura inválidos')
        if type(persistence) is not int or persistence < 1 or type(max_missing) is not int or max_missing < 0:
            raise ValueError('Persistencia o tolerancia de ausencia inválida')
        self.close_threshold = close_threshold
        self.open_threshold = open_threshold
        self.persistence = persistence
        self.max_missing = max_missing
        self._info = None

    def reset(self, info):
        """Restablece la referencia de secuencia."""
        self._info = info

    def detect(self, source, poses):
        """Confirma transiciones consecutivas y fecha su primer cuadro."""
        if self._info != source.get_info():
            raise ValueError('Detector sin reset para esta secuencia')
        state = 'unknown'
        pending = None
        count = missing = 0
        events = []
        for i, pose in enumerate(poses):
            if pose.frame_index != i:
                raise ValueError('Poses fuera de orden')
            p = pose.landmarks
            scale = np.linalg.norm(p[0] - p[9]) if p is not None else 0
            if scale <= 1e-6:
                missing += 1
                pending, count = None, 0
                if missing > self.max_missing:
                    state = 'unknown'
                continue
            missing = 0
            opening = np.linalg.norm(p[4] - p[8]) / scale
            candidate = ('holding' if opening <= self.close_threshold else
                         'free' if opening >= self.open_threshold else None)
            if candidate is None or candidate == state:
                pending, count = None, 0
                continue
            if pending != candidate:
                pending, count = candidate, 0
            count += 1
            if count >= self.persistence:
                # La primera observación solo inicializa el estado; no inventa evento.
                if state != 'unknown':
                    kind = EventType.GRASP if candidate == 'holding' else EventType.RELEASE
                    events.append(Event(i - self.persistence + 1, kind))
                state = candidate
                pending, count = None, 0
        return events
