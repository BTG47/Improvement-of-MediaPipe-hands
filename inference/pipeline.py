"""Orquestación de inferencia sin dependencias de anotaciones reales."""
from core import SequencePrediction


class InferencePipeline:
    """Procesa una secuencia a la vez; el llamador posee la fuente RGB."""

    def __init__(self, estimator, event_detector, refiner=None):
        self.estimator = estimator
        self.event_detector = event_detector
        self.refiner = refiner

    def run(self, source, *, mode='full', cached_poses=None, on_initial_poses=None):
        """Ejecuta pose, eventos o ambos. La caché debe validarse externamente."""
        if mode not in ('pose', 'events', 'full'):
            raise ValueError('Modo inválido')
        if cached_poses is not None and mode not in ('events', 'full'):
            raise ValueError('Reutilización solo en modos events y full')
        info = source.get_info()
        if cached_poses is None:
            self.estimator.reset(info)
            poses = []
            try:
                for frame in source:
                    if frame.index != len(poses) or (frame.width, frame.height) != (info.width, info.height):
                        raise ValueError('Fuente RGB incompatible con sus metadatos')
                    pose = self.estimator.estimate(frame)
                    if pose.frame_index != frame.index:
                        raise ValueError('Estimador devolvió índice incorrecto')
                    poses.append(pose)
                self.estimator.finish()
            finally:
                self.estimator.close()
            initial = SequencePrediction(info.sequence_id, poses, [])
            initial.validate(info.num_frames)
            if on_initial_poses is not None:
                on_initial_poses(initial)
            if self.refiner is not None:
                poses = self.refiner.refine(source, tuple(poses))
        else:
            poses = list(cached_poses)
        prediction = SequencePrediction(info.sequence_id, poses, [])
        prediction.validate(info.num_frames)
        if mode != 'pose':
            self.event_detector.reset(info)
            try:
                prediction.events = sorted(self.event_detector.detect(source, tuple(prediction.poses)),
                                           key=lambda event: event.frame_index)
            finally:
                self.event_detector.close()
        prediction.validate(info.num_frames)
        return prediction

    def close(self):
        """Libera recursos de ambos algoritmos."""
        try:
            self.estimator.close()
        finally:
            self.event_detector.close()
