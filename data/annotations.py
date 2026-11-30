"""Lectura separada de referencias DexYCB y videos propios."""
import csv
from pathlib import Path
import numpy as np
from core import AnnotationSource, FrameAnnotation, GroundTruth, Event, EventType

class DexYCBAnnotations(AnnotationSource):
    """Conserva validez geométrica separada de visibilidad por máscara."""
    def __init__(self,sequence,grasp_events=None):
        self.sequence=sequence
        self.grasp_events=grasp_events

    def get_ground_truth(self):
        s=self.sequence
        frames=[]
        for i in range(s.recording.num_frames):
            with np.load(s.path/f'labels_{i:06d}.npz',allow_pickle=False) as f:
                points=f['joint_2d']
                seg=f['seg']
                if points.shape!=(1,21,2) or points.dtype!=np.float32 or seg.shape!=(480,640) or seg.dtype!=np.uint8:
                    raise ValueError(f'Anotación inválida: {s.sequence_id}/{i}')
                points=points[0].copy()
                invalid=~np.isfinite(points).all(axis=1)|np.all(points==-1,axis=1)
                points[invalid]=np.nan
                frames.append(FrameAnnotation(i,None if invalid.all() else points,bool(np.any(seg==255))))
        onset=None if self.grasp_events is None else self.grasp_events[s.recording.id]
        events=None if onset is None else [Event(onset,EventType.GRASP)]
        return GroundTruth(s.sequence_id,frames,events,frozenset({EventType.GRASP}))

class VideoAnnotations(AnnotationSource):
    """Intervalos inclusivos de visibilidad y eventos manuales desde cero."""
    def __init__(self,folder,info):
        self.folder=Path(folder)
        self.info=info

    def get_ground_truth(self, *, include_events=True):
        """Permite evaluar pose sin consultar anotaciones de eventos."""
        n=self.info.num_frames
        if n is None:
            raise ValueError('Se necesita número de cuadros conocido')
        frames=None
        path=self.folder/'visibilidad_gt.csv'
        if path.exists():
            frames=[]
            with path.open(newline='') as f:
                for row in csv.DictReader(f):
                    a,b=int(row['inicio']),int(row['fin'])
                    value=row['visible'].strip().lower()
                    if a!=len(frames) or not a<=b<n or value not in ('0','1','true','false'):
                        raise ValueError('Intervalo de visibilidad inválido')
                    frames.extend(FrameAnnotation(i,None,value in ('1','true')) for i in range(a,b+1))
            if len(frames)!=n:
                raise ValueError('Visibilidad incompleta')
        events=None
        path=self.folder/'eventos_gt.csv'
        if include_events and path.exists():
            with path.open(newline='') as f:
                events=[Event(int(row['cuadro']),EventType(row['evento'])) for row in csv.DictReader(f)]
            if any(e.frame_index>=n for e in events):
                raise ValueError('Evento fuera de rango')
        return GroundTruth(self.info.sequence_id,frames,events,frozenset(EventType))
