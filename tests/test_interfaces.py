"""Pruebas del carácter abstracto y extensibilidad de las interfaces."""
import pytest
from core import FrameSource, AnnotationSource, HandPoseEstimator, PoseRefiner, EventDetector, HandPose, Handedness, PoseSource, Frame, SequenceInfo
import numpy as np


@pytest.mark.parametrize('cls', [FrameSource, AnnotationSource, HandPoseEstimator, PoseRefiner, EventDetector])
def test_abstract(cls):
    with pytest.raises(TypeError):
        cls()


def test_minimal_estimator():
    class Dummy(HandPoseEstimator):
        def reset(self, info):
            self.info = info

        def estimate(self, frame):
            return HandPose(frame.index, None, PoseSource.MISSING, Handedness.UNKNOWN)

    estimator = Dummy()
    estimator.reset(SequenceInfo('s', 30, 1, 2, 2))
    pose = estimator.estimate(Frame(0, 0, np.zeros((2, 2, 3), np.uint8)))
    assert pose.frame_index == 0 and pose.landmarks is None
    estimator.finish()
    estimator.close()
