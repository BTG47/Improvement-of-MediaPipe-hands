"""Baseline MediaPipe Tasks: RGB original, CPU y una mano por cuadro."""
from pathlib import Path
import numpy as np
from core import HandPoseEstimator, HandPose, Handedness, PoseSource


class MediaPipeEstimator(HandPoseEstimator):
    """Recrea el seguimiento de MediaPipe al comenzar cada secuencia."""

    def __init__(self, model_path='models/hand_landmarker.task',
                 min_hand_detection_confidence=0.5,
                 min_hand_presence_confidence=0.5,
                 min_tracking_confidence=0.5):
        self.model_path = Path(model_path)
        self.thresholds = dict(min_hand_detection_confidence=min_hand_detection_confidence,
                               min_hand_presence_confidence=min_hand_presence_confidence,
                               min_tracking_confidence=min_tracking_confidence)
        if any(not 0 <= v <= 1 for v in self.thresholds.values()):
            raise ValueError('Confianzas fuera de [0,1]')
        self._model = None
        self._last_ms = -1
        self._next = 0

    def reset(self, info):
        """Inicializa una instancia independiente en modo VIDEO."""
        self.close()
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path),
                                             delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO, num_hands=1, **self.thresholds)
        self._model = vision.HandLandmarker.create_from_options(options)
        self._last_ms = -1
        self._next = 0

    def estimate(self, frame):
        """Convierte coordenadas normalizadas a píxeles sin recortarlas."""
        if self._model is None or frame.index != self._next:
            raise ValueError('Estimador sin reset o índice fuera de orden')
        import mediapipe as mp
        timestamp = max(round(frame.timestamp_s * 1000), self._last_ms + 1)
        result = self._model.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.image), timestamp)
        self._last_ms = timestamp
        self._next += 1
        if not result.hand_landmarks:
            return HandPose(frame.index, None, PoseSource.MISSING, Handedness.UNKNOWN)
        points = np.asarray([(p.x * frame.width, p.y * frame.height)
                             for p in result.hand_landmarks[0]], dtype=np.float32)
        side = Handedness.UNKNOWN
        if result.handedness and result.handedness[0]:
            name = result.handedness[0][0].category_name.lower()
            side = {'left': Handedness.LEFT, 'right': Handedness.RIGHT}.get(name, side)
        # La confianza de lateralidad no es confianza de localización.
        return HandPose(frame.index, points, PoseSource.DETECTED, side)

    def close(self):
        """Libera la instancia nativa; admite llamadas repetidas."""
        if self._model is not None:
            model, self._model = self._model, None
            model.close()
