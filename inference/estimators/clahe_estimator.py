"""MediaPipe con contraste adaptativo limitado sobre luminancia RGB."""
import cv2

from core import Frame
from .mediapipe_estimator import MediaPipeEstimator


class CLAHEEstimator(MediaPipeEstimator):
    """Aplica CLAHE sin cambiar el tamaño ni las coordenadas originales."""

    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8),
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
        if not isinstance(clip_limit, (int, float)) or not 0 < clip_limit <= 100:
            raise ValueError('clip_limit debe estar en (0, 100]')
        if (not isinstance(tile_grid_size, (list, tuple)) or len(tile_grid_size) != 2
                or any(type(v) is not int or v < 1 for v in tile_grid_size)):
            raise ValueError('tile_grid_size debe contener dos enteros positivos')
        self.clip_limit = float(clip_limit)
        self.tile_grid_size = tuple(tile_grid_size)
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid_size,
        )

    def estimate(self, frame):
        lab = cv2.cvtColor(frame.image, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return super().estimate(Frame(
            frame.index,
            frame.timestamp_s,
            enhanced,
        ))
