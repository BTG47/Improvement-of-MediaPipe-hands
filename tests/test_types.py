"""Pruebas de invariantes del contrato compartido."""
import numpy as np
import pytest
from core import *


def test_frame_immutable():
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    frame = Frame(0, 0., image)
    image[:] = 255
    assert frame.width == 3 and frame.height == 2
    assert not frame.image.any()
    with pytest.raises(ValueError):
        frame.image.setflags(write=True)


@pytest.mark.parametrize("image", [np.zeros((2, 3), np.uint8), np.zeros((2, 3, 3)), np.zeros((0, 3, 3), np.uint8)])
def test_invalid_image(image):
    with pytest.raises(ValueError):
        Frame(0, 0., image)


@pytest.mark.parametrize("index,time", [(-1, 0), (True, 0), (0, -1), (0, float('nan'))])
def test_invalid_frame_metadata(index, time):
    with pytest.raises(ValueError):
        Frame(index, time, np.zeros((2, 3, 3), np.uint8))


@pytest.mark.parametrize("fps", [0, -1, float('inf'), float('nan')])
def test_invalid_fps(fps):
    with pytest.raises(ValueError):
        SequenceInfo('s', fps, 2, 3, 2)


def test_unknown_length():
    assert SequenceInfo('s', 30, None, 3, 2).num_frames is None


def test_pose_pixels_and_immutability():
    points = np.full((21, 2), -20, np.float32)
    pose = HandPose(0, points, PoseSource.DETECTED, Handedness.RIGHT)
    points[:] = 0
    assert (pose.landmarks == -20).all()
    with pytest.raises(ValueError):
        pose.landmarks[0] = 0


@pytest.mark.parametrize("points", [np.zeros((17, 2), np.float32), np.zeros((21, 2)), np.full((21, 2), np.nan, np.float32)])
def test_invalid_pose(points):
    with pytest.raises(ValueError):
        HandPose(0, points, PoseSource.DETECTED, Handedness.UNKNOWN)


@pytest.mark.parametrize("source", [PoseSource.DETECTED, PoseSource.PREDICTED, PoseSource.INTERPOLATED])
def test_missing_mismatch(source):
    with pytest.raises(ValueError):
        HandPose(0, None, source, Handedness.UNKNOWN)


def test_missing_with_points():
    with pytest.raises(ValueError):
        HandPose(0, np.zeros((21, 2), np.float32), PoseSource.MISSING, Handedness.UNKNOWN)


def missing(i):
    return HandPose(i, None, PoseSource.MISSING, Handedness.UNKNOWN)


def test_preserve_duplicate_events():
    e = Event(0, EventType.GRASP)
    p = SequencePrediction('s', [missing(0)], [e, e])
    assert len(p.events) == 2
    p.validate(1)


def test_gap_and_out_of_range():
    with pytest.raises(ValueError):
        SequencePrediction('s', [missing(1)], [])
    with pytest.raises(ValueError):
        SequencePrediction('s', [missing(0)], [Event(1, EventType.GRASP)])


def test_revalidate_mutable_output():
    p = SequencePrediction('s', [missing(0)], [])
    p.poses.clear()
    with pytest.raises(ValueError):
        p.validate(1)


@pytest.mark.parametrize('confidence', [-1, 1.1, float('nan')])
def test_confidence(confidence):
    with pytest.raises(ValueError):
        Event(0, EventType.GRASP, confidence)


def test_gt_partial_and_unknown():
    points = np.zeros((21, 2), np.float32)
    points[0] = -1
    points[1] = np.nan
    a = FrameAnnotation(0, points, None)
    assert a.hand_visible is None and np.isnan(a.landmarks[1]).all()
    types = frozenset({EventType.GRASP})
    assert GroundTruth('s', [a], None, types).events is None
    assert GroundTruth('s', [a], [], types).events == []


def test_gt_wrong_type():
    with pytest.raises(ValueError):
        GroundTruth('s', None, [Event(0, EventType.RELEASE)], frozenset({EventType.GRASP}))
