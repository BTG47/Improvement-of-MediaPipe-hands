"""Suavizado temporal EMA causal para poses ya estimadas."""
import numpy as np

from core import HandPose, PoseRefiner


class EMARefiner(PoseRefiner):
    """Suaviza posiciones consecutivas sin recuperar huecos ni mezclar secuencias."""

    def __init__(self, alpha=0.6):
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise ValueError('alpha debe ser numérico')
        alpha = float(alpha)
        if not 0 < alpha <= 1:
            raise ValueError('alpha debe pertenecer a (0,1]')
        self.alpha = alpha

    def refine(self, source, poses):
        previous = None
        output = []
        for pose in poses:
            if pose.frame_index != len(output):
                raise ValueError('Índice de pose fuera de orden')
            if pose.landmarks is None:
                previous = None
                output.append(pose)
                continue
            points = pose.landmarks.copy()
            if previous is not None:
                points = (
                    self.alpha * points
                    + (1.0 - self.alpha) * previous
                ).astype(np.float32)
            previous = points
            output.append(HandPose(
                pose.frame_index,
                points,
                pose.source,
                pose.handedness,
                pose.confidence,
            ))
        return output
