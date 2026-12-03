"""Pruebas del detector de Objetivo 2 con trayectorias sintéticas."""
import numpy as np
import pytest
from core import HandPose, PoseSource, Handedness, SequenceInfo, EventType
from inference.events.motion_grasp_detector import MotionGraspDetector, compute_signals
from inference.registry import EVENT_DETECTORS


class Source:
    def __init__(self, n, sid='s'):
        self.info = SequenceInfo(sid, 30.0, n, 640, 480)

    def get_info(self):
        return self.info


def hand(center, opening):
    """Mano esquemática: escala muñeca-medio = 100 px, puntas a 100*opening del centro."""
    p = np.zeros((21, 2), np.float32)
    cx, cy = center
    p[0] = (cx, cy + 50)
    p[9] = (cx, cy - 50)
    for k in (5, 13, 17):
        p[k] = (cx + (k - 9) * 3, cy - 50)
    palm = p[[0, 5, 9, 13, 17]].mean(axis=0)
    for j, tip in enumerate((4, 8, 12, 16, 20)):
        ang = np.pi * (0.2 + 0.15 * j)
        p[tip] = palm + 100 * opening * np.array([np.cos(ang), -np.sin(ang)])
    for k in range(21):
        if not p[k].any():
            p[k] = palm
    return p


def sequence(missing=()):
    """Aproximación (0-19), pausa y cierre (20-29), levantamiento desde 30, suelta en 55."""
    centers, openings = [], []
    x = 100.0
    for t in range(70):
        if t < 20:
            x += 15
        elif t < 30:
            pass
        elif t < 50:
            x += 12
        openings.append(1.0 if t < 22 else 0.6 if t < 55 else 1.0)
        centers.append((x, 240.0))
    return [HandPose(i, None, PoseSource.MISSING, Handedness.UNKNOWN) if i in missing
            else HandPose(i, hand(c, o), PoseSource.DETECTED, Handedness.RIGHT)
            for i, (c, o) in enumerate(zip(centers, openings))]


def run(detector, poses):
    src = Source(len(poses))
    detector.reset(src.get_info())
    return detector.detect(src, poses)


def test_registered_and_buildable():
    from core import EventDetector
    from inference.registry import _build
    assert EVENT_DETECTORS['motion_grasp'] is MotionGraspDetector
    det = _build(dict(method='motion_grasp', params=dict(close_delta=0.1)), EVENT_DETECTORS, EventDetector)
    assert isinstance(det, MotionGraspDetector)


def test_candidate_yaml_files_build():
    import yaml
    from pathlib import Path
    from core import EventDetector
    from inference.registry import _build
    base = Path(__file__).resolve().parents[1] / 'configs/experiments'
    for path in base.glob('events_*.yaml'):
        cfg = yaml.safe_load(path.read_text())
        assert isinstance(_build(cfg['event_detector'], EVENT_DETECTORS, EventDetector), MotionGraspDetector)


def test_grasp_at_lift_onset_and_release_on_opening():
    events = run(MotionGraspDetector(), sequence())
    grasps = [e.frame_index for e in events if e.event_type is EventType.GRASP]
    releases = [e.frame_index for e in events if e.event_type is EventType.RELEASE]
    assert len(grasps) == 1 and abs(grasps[0] - 30) <= 2
    assert len(releases) == 1 and abs(releases[0] - 55) <= 2
    assert grasps[0] < releases[0]


def test_static_hand_emits_nothing():
    poses = [HandPose(i, hand((300, 240), 1.0), PoseSource.DETECTED, Handedness.RIGHT) for i in range(40)]
    assert run(MotionGraspDetector(), poses) == []


def test_missing_hand_is_not_release():
    # La mano desaparece mientras sostiene el objeto: no debe emitirse suelta.
    poses = sequence(missing=set(range(40, 70)))
    events = run(MotionGraspDetector(), poses)
    assert all(e.event_type is not EventType.RELEASE for e in events)


def test_short_gap_is_bridged():
    events = run(MotionGraspDetector(max_gap=3), sequence(missing={29, 30}))
    assert [e.event_type for e in events].count(EventType.GRASP) == 1


def test_no_motion_ablation_uses_closure_only():
    events = run(MotionGraspDetector(use_motion=False), sequence())
    grasps = [e.frame_index for e in events if e.event_type is EventType.GRASP]
    assert len(grasps) == 1 and abs(grasps[0] - 22) <= 2


def test_requires_reset_and_is_stateless_between_sequences():
    det = MotionGraspDetector()
    with pytest.raises(ValueError):
        det.detect(Source(70), sequence())
    first = run(det, sequence())
    second = run(det, sequence())
    assert [(e.frame_index, e.event_type) for e in first] == [(e.frame_index, e.event_type) for e in second]


def test_out_of_order_poses_rejected():
    poses = sequence()
    poses[3], poses[4] = poses[4], poses[3]
    with pytest.raises(ValueError):
        run(MotionGraspDetector(), poses)


@pytest.mark.parametrize('kwargs', [dict(open_delta=0), dict(persistence=0), dict(still_speed=0.2, move_speed=0.1),
                                    dict(use_motion=1), dict(smooth_window=0), dict(onset_offset=0.5)])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        MotionGraspDetector(**kwargs)


def test_signals_are_scale_invariant():
    poses = sequence()
    lm = np.stack([p.landmarks for p in poses]).astype(float)
    valid = np.ones(len(lm), bool)
    a1, v1, _ = compute_signals(lm, valid)
    a2, v2, _ = compute_signals(lm * 2.5, valid)
    assert np.allclose(a1, a2, equal_nan=True) and np.allclose(v1, v2, equal_nan=True)


def test_events_inside_sequence_and_empty_input():
    assert run(MotionGraspDetector(onset_offset=5), sequence()) and all(
        0 <= e.frame_index < 70 for e in run(MotionGraspDetector(onset_offset=5), sequence()))
    assert run(MotionGraspDetector(), []) == []
