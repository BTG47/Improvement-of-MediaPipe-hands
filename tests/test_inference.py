"""Pruebas de inferencia con fuentes sintéticas y MediaPipe simulado."""
import csv
import sys
from types import SimpleNamespace as NS
import numpy as np
import pytest
from core import (Frame, SequenceInfo, FrameSource, HandPoseEstimator, HandPose,
                  Handedness, PoseSource, Event, EventType, SequencePrediction, PoseRefiner)
from inference import InferencePipeline, export_prediction, build_pipeline, load_config
from inference.events.simple_detector import SimpleEventDetector
from inference.estimators.mediapipe_estimator import MediaPipeEstimator
from inference.estimators.clahe_estimator import CLAHEEstimator
from inference.estimators.gamma_estimator import GammaEstimator
from inference.refiners.ema import EMARefiner


class Source(FrameSource):
    """Fuente RGB mínima sin anotaciones."""
    def __init__(self, n):
        self.info = SequenceInfo('synthetic', 30, n, 20, 10)
    def get_info(self):
        return self.info
    def read_frame(self, index):
        return Frame(index, index / 30, np.zeros((10, 20, 3), np.uint8))
    def __iter__(self):
        return (self.read_frame(i) for i in range(self.info.num_frames))
    def close(self):
        pass


def pose(i, opening):
    """Construye una pose con apertura conocida o ausencia."""
    if opening is None:
        return HandPose(i, None, PoseSource.MISSING, Handedness.UNKNOWN)
    p = np.zeros((21, 2), np.float32)
    p[9, 0] = 10
    p[4, 0] = opening * 10
    return HandPose(i, p, PoseSource.DETECTED, Handedness.RIGHT)


class Estimator(HandPoseEstimator):
    """Estimador determinista para comprobar coordinación y reset."""
    def __init__(self, values):
        self.values = values
    def reset(self, info):
        self.next = 0
    def estimate(self, frame):
        assert frame.index == self.next
        self.next += 1
        return pose(frame.index, self.values[frame.index])


@pytest.mark.parametrize('values,expected', [
    ([1]*3+[.1]*3+[1]*3, [(3,EventType.GRASP),(6,EventType.RELEASE)]),
    ([.1]*3, []),
    ([1]*3+[.1]*2+[1]*3, []),
    ([1]*3+[.1]*3+[None]*6+[1]*3, [(3,EventType.GRASP)]),
    ([1]*3+[.1]*3+[None]*2+[1]*3, [(3,EventType.GRASP),(8,EventType.RELEASE)]),
])
def test_events(values, expected):
    source = Source(len(values))
    pipeline = InferencePipeline(Estimator(values), SimpleEventDetector())
    for _ in range(2):
        pred = pipeline.run(source)
        assert [(e.frame_index,e.event_type) for e in pred.events] == expected


def test_modes():
    values = [1]*3+[.1]*3
    source = Source(len(values))
    pipeline = InferencePipeline(Estimator(values), SimpleEventDetector())
    pred = pipeline.run(source, mode='pose')
    assert not pred.events
    reused = pipeline.run(source, mode='events', cached_poses=pred.poses)
    assert reused.events == [Event(3, EventType.GRASP)]
    with pytest.raises(ValueError):
        pipeline.run(source, mode='events', cached_poses=pred.poses[:-1])


def test_refiner():
    class Refiner(PoseRefiner):
        def refine(self, source, poses):
            return [pose(i, .1 if i >= 3 else 1) for i in range(len(poses))]
    source = Source(6)
    result = InferencePipeline(Estimator([1]*6), SimpleEventDetector(), Refiner()).run(source)
    assert result.events == [Event(3, EventType.GRASP)]


def test_export(tmp_path):
    pred = SequencePrediction('s', [pose(0,None),pose(1,1)], [Event(1,EventType.GRASP)]*2)
    export_prediction(pred,tmp_path,include_metadata=True)
    rows = list(csv.reader((tmp_path/'puntos.csv').open()))
    assert len(rows)==3 and all(len(r)==43 for r in rows)
    assert rows[1]==['0']+['']*42
    assert rows[0][-2:]==['x20','y20']
    assert (tmp_path/'eventos.csv').read_text().splitlines()==['cuadro,evento','1,agarrar','1,agarrar']
    assert 'missing' in (tmp_path/'pose_metadata.csv').read_text()
    export_prediction(pred,tmp_path,frame_base=1)
    assert (tmp_path/'eventos.csv').read_text().splitlines()[1]=='2,agarrar'


def test_registry():
    from pathlib import Path
    config=load_config(Path(__file__).resolve().parents[1]/'configs/baseline.yaml')
    assert isinstance(build_pipeline(config).estimator,MediaPipeEstimator)
    config['estimator']['method']='unknown'
    with pytest.raises(ValueError): build_pipeline(config)


def test_candidate_registry():
    from pathlib import Path
    config=load_config(Path(__file__).resolve().parents[1]/'configs/experiments/pose_candidate.yaml')
    pipeline=build_pipeline(config)
    assert isinstance(pipeline.estimator,MediaPipeEstimator)
    assert isinstance(pipeline.refiner,EMARefiner)
    assert pipeline.refiner.alpha == 0.95


@pytest.mark.parametrize('gamma',[0.8,1.0,1.2])
def test_gamma_registry_and_preprocessing(gamma,monkeypatch):
    estimator=GammaEstimator(gamma=gamma)
    source=Source(1)
    frame=source.read_frame(0)
    captured={}

    def fake_estimate(self, enhanced_frame):
        captured['frame']=enhanced_frame
        return HandPose(0,np.zeros((21,2),dtype=np.float32),
                        PoseSource.DETECTED,Handedness.RIGHT)

    monkeypatch.setattr(MediaPipeEstimator,'estimate',fake_estimate)
    result=estimator.estimate(frame)
    assert captured['frame'].image.shape == frame.image.shape
    assert captured['frame'].image.dtype == np.uint8
    assert result.landmarks.shape == (21,2)
    assert result.landmarks.dtype == np.float32


@pytest.mark.parametrize('gamma',[0,0.05,3.1,True,'1.0'])
def test_gamma_rejects_invalid_gamma(gamma):
    with pytest.raises(ValueError):
        GammaEstimator(gamma=gamma)


def test_clahe_registry_and_preprocessing(monkeypatch):
    from pathlib import Path
    config=load_config(Path(__file__).resolve().parents[1]/'configs/experiments/pose_abl_clahe.yaml')
    estimator=build_pipeline(config).estimator
    assert isinstance(estimator, CLAHEEstimator)

    source=Source(1)
    frame=source.read_frame(0)
    captured={}

    def fake_estimate(self, enhanced_frame):
        captured['frame']=enhanced_frame
        return HandPose(0, np.zeros((21,2),dtype=np.float32),
                        PoseSource.DETECTED, Handedness.RIGHT)

    monkeypatch.setattr(MediaPipeEstimator, 'estimate', fake_estimate)
    result=estimator.estimate(frame)
    assert captured['frame'].index == 0
    assert captured['frame'].timestamp_s == frame.timestamp_s
    assert captured['frame'].image.dtype == np.uint8
    assert captured['frame'].image.shape == frame.image.shape
    assert result.landmarks.dtype == np.float32
    assert result.landmarks.shape == (21,2)
    assert result.source is PoseSource.DETECTED


def test_ema_refiner_smoots_and_isolates_sequences():
    refiner=EMARefiner(alpha=0.5)
    source=Source(4)
    poses=[
        pose(0,1),
        pose(1,0),
        pose(2,None),
        pose(3,1),
    ]
    result=refiner.refine(source,poses)
    assert [p.frame_index for p in result] == [0,1,2,3]
    assert result[0].landmarks.dtype == np.float32
    assert np.allclose(result[0].landmarks[4,0],10)
    assert np.allclose(result[1].landmarks[4,0],5)
    assert result[2].landmarks is None
    assert np.allclose(result[3].landmarks[4,0],10)

    second=refiner.refine(source,[pose(0,1),pose(1,0)])
    assert np.allclose(second[1].landmarks[4,0],5)


@pytest.mark.parametrize('alpha',[0,-0.1,1.1,True,'0.5'])
def test_ema_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        EMARefiner(alpha=alpha)


def test_mediapipe_mock(tmp_path,monkeypatch):
    instances=[]
    class Model:
        def __init__(self): self.timestamps=[]; self.closed=False
        def detect_for_video(self,image,timestamp):
            self.timestamps.append(timestamp)
            if len(self.timestamps)==1: return NS(hand_landmarks=[],handedness=[])
            return NS(hand_landmarks=[[NS(x=.5,y=.25)]*21],handedness=[[NS(category_name='Right',score=.99)]])
        def close(self): self.closed=True
    def create(options):
        model=Model(); instances.append(model); return model
    def base_options(**kwargs): return kwargs
    base_options.Delegate=NS(CPU='CPU')
    vision=NS(HandLandmarkerOptions=lambda **kw:kw,RunningMode=NS(VIDEO='VIDEO'),HandLandmarker=NS(create_from_options=create))
    mp=NS(tasks=NS(BaseOptions=base_options),Image=lambda **kw:kw,ImageFormat=NS(SRGB='RGB'))
    monkeypatch.setitem(sys.modules,'mediapipe',mp)
    monkeypatch.setitem(sys.modules,'mediapipe.tasks',mp.tasks)
    monkeypatch.setitem(sys.modules,'mediapipe.tasks.python',NS(vision=vision))
    model_path=tmp_path/'test.task'; model_path.touch()
    estimator=MediaPipeEstimator(model_path)
    source=Source(2)
    for _ in range(2):
        estimator.reset(source.info)
        assert estimator.estimate(source.read_frame(0)).landmarks is None
        result=estimator.estimate(source.read_frame(1))
        assert np.all(result.landmarks==[10,2.5])
        assert result.confidence is None and result.handedness is Handedness.RIGHT
    estimator.close()
    assert all(m.closed and m.timestamps==[0,33] for m in instances)
