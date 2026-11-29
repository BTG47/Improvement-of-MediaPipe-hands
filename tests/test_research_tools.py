"""Pruebas de herramientas sin interfaz gráfica ni dataset externo."""
import numpy as np
import pytest
from anotar import AnnotationSession
from data import VideoAnnotations
from core import SequenceInfo
from tools.drawing import draw_landmarks
from tools.research import research_data
from visualizar import render
from test_inference import Source, pose
from core import SequencePrediction


def test_annotations_roundtrip(tmp_path):
    s=AnnotationSession(20)
    s.mark(0,True); s.mark(15,False); s.mark(5,False); s.undo()
    for i in range(10): s.event(i,'agarrar' if i%2==0 else 'soltar')
    s.save(tmp_path)
    gt=VideoAnnotations(tmp_path,SequenceInfo('own/test',30,20,64,64)).get_ground_truth()
    assert len(gt.events)==10 and [a.hand_visible for a in gt.frames]==[True]*15+[False]*5


def test_incomplete_visibility(tmp_path):
    s=AnnotationSession(10); s.mark(3,True)
    with pytest.raises(ValueError): s.save(tmp_path)
    assert not list(tmp_path.iterdir())


def test_duplicate_event():
    s=AnnotationSession(10); s.event(2,'agarrar')
    with pytest.raises(ValueError): s.event(2,'agarrar')
    s.undo(); assert not s.events


def test_drawing_copy():
    image=np.zeros((80,80,3),np.uint8)
    points=np.ones((21,2),np.float32)*20; points[4]=np.nan
    out=draw_landmarks(image,points)
    assert not image.any() and out.any()


def test_research_guard():
    with pytest.raises(ValueError): research_data('test')


def test_render(tmp_path):
    import cv2
    s=Source(6); p=SequencePrediction(s.get_info().sequence_id,[pose(i,1) for i in range(6)],[])
    output=tmp_path/'compare.mp4'
    render(s,p,p,output)
    cap=cv2.VideoCapture(str(output))
    try:
        assert cap.isOpened()
        count=0
        while cap.read()[0]: count+=1
        assert count==6
    finally: cap.release()
    with pytest.raises(ValueError): render(s,p,p,output)
