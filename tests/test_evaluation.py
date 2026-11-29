"""Casos matemáticos verificables y regresiones del evaluador."""
import numpy as np
import pytest
from core import HandPose, PoseSource, Handedness, FrameAnnotation, GroundTruth, SequencePrediction, Event, EventType
from experiments import Evaluator, aggregate_metrics, compare_metrics
from experiments.metrics import compute_jitter, common_jitter
from experiments.event_matching import match_events, compute_event_metrics


def pose(i,x):
    return HandPose(i,None if x is None else np.full((21,2),[x,0],dtype=np.float32),PoseSource.MISSING if x is None else PoseSource.DETECTED,Handedness.UNKNOWN)


def event(i,kind=EventType.GRASP):
    return Event(i,kind)


def prediction(xs,events=(),sid='s'):
    return SequencePrediction(sid,[pose(i,x) for i,x in enumerate(xs)],list(events))


def test_detection():
    p=prediction([0,None,0,0,None])
    gt=GroundTruth('s',[FrameAnnotation(i,None,v) for i,v in enumerate([True,True,True,False,False])],None,frozenset())
    d=Evaluator().evaluate(p,gt).detection
    assert (d['tp'],d['fn'],d['fp'],d['tn'])==(2,1,1,1)
    assert d['detection_rate']==pytest.approx(200/3)


def test_pck_missing_boundary():
    a=np.full((21,2),np.nan,dtype=np.float32); a[:4]=[[0,0],[5,0],[10,0],[11,0]]
    p=prediction([0,None]); gt=GroundTruth('s',[FrameAnnotation(i,a,True) for i in range(2)],None,frozenset())
    d=Evaluator().evaluate(p,gt).pck
    assert d['global_pck']==37.5 and d['conditional_pck']==75


@pytest.mark.parametrize('xs,expected,count',[([0,10,20],0,21),([0,20,5],35,21),([0,None,5],None,0),([],None,0),([0],None,0)])
def test_jitter(xs,expected,count):
    d=compute_jitter(prediction(xs).poses)
    assert d['jitter']==expected and d['count']==count


def test_common_support():
    d=common_jitter(prediction([0,20,5,10]),prediction([0,10,20,None]))
    assert d['baseline']['jitter']==35 and d['candidate']['jitter']==0
    assert d['candidate']['count']==21


@pytest.mark.parametrize('delta,tp',[(-5,1),(5,1),(6,0)])
def test_tolerance(delta,tp):
    d=compute_event_metrics([event(42+delta)],[event(42)],{EventType.GRASP})
    assert d['tp']==tp


def test_cardinality_first():
    assert match_events([event(0),event(5)],[event(4),event(10)])==[(0,0),(1,1)]


def test_minimum_error_duplicates():
    assert match_events([event(39),event(42),event(42)],[event(42)])[0][0] in (1,2)
    d=compute_event_metrics([event(42),event(42),event(42,EventType.RELEASE)],[event(42)],{EventType.GRASP})
    assert (d['tp'],d['fp'],d['fn'])==(1,1,0)


def test_unknown_and_empty():
    assert compute_event_metrics([],None,{EventType.GRASP}) is None
    assert compute_event_metrics([],[],{EventType.GRASP})['f1'] is None
    assert compute_event_metrics([],[event(0)],{EventType.GRASP})['f1']==0


def test_wrong_type():
    d=compute_event_metrics([event(0,EventType.RELEASE)],[event(0)],set(EventType))
    assert (d['tp'],d['fp'],d['fn'])==(0,1,1)


def test_aggregate_micro_macro():
    ev=Evaluator()
    rows=[]
    for sid,xs in [('a',[0]),('b',[None,None,None])]:
        rows.append(ev.evaluate(prediction(xs,sid=sid),GroundTruth(sid,[FrameAnnotation(i,None,True) for i in range(len(xs))],None,frozenset())))
    a=aggregate_metrics(rows)
    assert a['micro']['detection']['detection_rate']==25
    assert a['macro']['detection']['detection_rate']['mean']==50
    assert a['micro']['pck']['global_pck'] is None
    assert compare_metrics(a,a)['detection_rate']['absolute']==0
    with pytest.raises(ValueError): aggregate_metrics([rows[0],rows[0]])


def test_identity_and_modes():
    p=prediction([0]); gt=GroundTruth('s',None,[],frozenset(EventType))
    assert Evaluator().evaluate(p,gt,'events').detection is None
    assert Evaluator().evaluate(p,gt,'pose').events is None
    with pytest.raises(ValueError): Evaluator().evaluate(p,GroundTruth('other',None,None,frozenset()))


def test_prediction_roundtrip(tmp_path):
    from inference import export_prediction
    from tools.smoke_evaluation import load_prediction
    p=prediction([0,None,10],[event(2)])
    export_prediction(p,tmp_path,include_metadata=True)
    q=load_prediction(tmp_path,'s')
    assert q.events==p.events and q.poses[1].landmarks is None
    np.testing.assert_array_equal(q.poses[2].landmarks,p.poses[2].landmarks)
