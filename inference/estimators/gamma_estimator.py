"""MediaPipe con correccion gamma configurable sobre RGB."""
import cv2
import numpy as np

from core import Frame
from .mediapipe_estimator import MediaPipeEstimator


class GammaEstimator(MediaPipeEstimator):
    """Modifica la luminancia efectiva sin cambiar dimensiones ni coordenadas."""

    def __init__(self, gamma=1.0,
                 model_path='models/hand_landmarker.task',
                 min_hand_detection_confidence=0.5,
                 min_hand_presence_confidence=0.5,
                 min_tracking_confidence=0.5):
        super().__init__(
            model_path=model_path,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
            raise ValueError('gamma debe ser numerico')
        gamma = float(gamma)
        if not 0.1 <= gamma <= 3.0:
            raise ValueError('gamma debe estar en [0.1, 3.0]')
        self.gamma = gamma
        self._lookup = np.array([
            round(255 * (value / 255) ** (1.0 / gamma))
            for value in range(256)
        ], dtype=np.uint8)

    def estimate(self, frame):
        enhanced = cv2.LUT(frame.image, self._lookup)
        return super().estimate(Frame(
            frame.index,
            frame.timestamp_s,
            enhanced,
        ))
