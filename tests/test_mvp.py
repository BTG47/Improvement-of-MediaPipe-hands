"""Pruebas de calibración y separación de referencias."""
from tools.calibrate_events import grid, rank, evaluate_candidates
from core import GroundTruth, Event, EventType
from test_inference import Source, pose


def test_grid_preserves_original():
    original=dict(close_threshold=.35,open_threshold=.65,persistence=3,max_missing=5)
    candidates=grid(original)
    assert candidates[0]==original
    assert len({tuple(sorted(c.items())) for c in candidates})==len(candidates)
    assert all(c['close_threshold']<c['open_threshold'] for c in candidates)


def test_calibration_synthetic():
    source=Source(6)
    poses=[pose(i,v) for i,v in enumerate([1,1,1,.1,.1,.1])]
    gt=GroundTruth(source.get_info().sequence_id,None,[Event(3,EventType.GRASP)],frozenset({EventType.GRASP}))
    rows=evaluate_candidates([(source,poses,gt)],[dict(close_threshold=.35,open_threshold=.65,persistence=p,max_missing=5) for p in (4,3)])
    assert rows[0]['f1']==0 and rows[1]['f1']==1
    assert max(rows,key=rank)['candidate']==1


def test_official_cli_rgb_only(tmp_path,monkeypatch):
    """Ejecuta la entrada oficial con video y carpeta, sin GT ni modelo externo."""
    import csv
    import sys
    import cv2
    import numpy as np
    import correr
    from inference import InferencePipeline
    from inference.events.simple_detector import SimpleEventDetector
    from test_inference import Estimator
    from data import DexYCBAnnotations, VideoAnnotations
    def forbidden(*args,**kwargs):
        raise AssertionError('Inferencia intentó consultar GT')
    monkeypatch.setattr(DexYCBAnnotations,'get_ground_truth',forbidden)
    monkeypatch.setattr(VideoAnnotations,'get_ground_truth',forbidden)
    monkeypatch.setattr(correr,'build_pipeline',lambda _:InferencePipeline(Estimator([1]*3+[.1]*3),SimpleEventDetector()))
    frames=tmp_path/'rgb'; frames.mkdir()
    video=tmp_path/'video.mp4'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),30,(64,48))
    assert writer.isOpened()
    try:
        for i in range(6):
            img=np.full((48,64,3),i,np.uint8)
            assert cv2.imwrite(str(frames/f'{i}.png'),img)
            writer.write(img)
    finally:
        writer.release()
    for i,entry in enumerate((frames,video)):
        out=tmp_path/f'out{i}'
        monkeypatch.setattr(sys,'argv',['correr.py','--entrada',str(entry),'--salida',str(out)])
        correr.main()
        assert {p.name for p in out.iterdir()}=={'puntos.csv','eventos.csv'}
        with (out/'puntos.csv').open() as f: rows=list(csv.reader(f))
        assert len(rows)==7 and all(len(r)==43 for r in rows)
        assert [int(r[0]) for r in rows[1:]]==list(range(6))
        assert (out/'eventos.csv').read_text().splitlines()==['cuadro,evento','3,agarrar']
