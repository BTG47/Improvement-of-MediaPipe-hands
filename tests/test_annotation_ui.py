"""Pruebas del lienzo y la navegacion sin servidor grafico."""
import numpy as np
from anotar import AnnotationSession, draw_ui, timeline_frame


def test_timeline_bounds():
    assert timeline_frame(0, 10, 110, 101) == 0
    assert timeline_frame(60, 10, 110, 101) == 50
    assert timeline_frame(200, 10, 110, 101) == 100
    assert timeline_frame(60, 10, 110, 1) == 0


def test_ui_preserves_source_and_shows_controls():
    image = np.zeros((480, 640, 3), np.uint8)
    session = AnnotationSession(100)
    session.mark(0, False)
    session.mark(20, True)
    session.event(30, 'agarrar')
    canvas, hits = draw_ui(image, session, 30, 30, size=(800, 600))
    assert canvas.shape == (600, 800, 3)
    assert not image.any()
    assert {'g', 's', 'v', 'n', 'h', 'timeline', 'jump:30'} <= hits.keys()
    assert all(0 <= l < r < 800 and 0 <= t < b < 600 for l,t,r,b in hits.values())
    assert session.events == [(30, 'agarrar')]


def test_modals_isolate_actions():
    image = np.zeros((100, 100, 3), np.uint8)
    session = AnnotationSession(1)
    _, hits = draw_ui(image, session, 0, 30, help_open=True)
    assert set(hits) == {'h'}
    _, hits = draw_ui(image, session, 0, 30, confirm_exit=True)
    assert set(hits) == {'enter', 'esc', 'c'}
