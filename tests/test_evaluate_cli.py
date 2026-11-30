"""Pruebas de evaluación individual sobre un video sintético sin modelos."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from evaluar import evaluate_video


def write_csv(path, header, rows):
    """Crea referencias y predicciones controladas para la prueba."""
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


@pytest.fixture
def sample(tmp_path):
    """Video de 12 cuadros, tres eventos y dos poses ausentes."""
    video = tmp_path / 'sample.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 48))
    assert writer.isOpened()
    try:
        for _ in range(12):
            writer.write(np.zeros((48, 64, 3), np.uint8))
    finally:
        writer.release()
    p, g = tmp_path / 'pred', tmp_path / 'gt'
    p.mkdir(); g.mkdir()
    write_csv(p / 'puntos.csv', ['cuadro'] + [f'{a}{j}' for j in range(21) for a in ('x', 'y')],
              [[i] + ([i] * 42 if i not in (0, 1) else [''] * 42) for i in range(12)])
    write_csv(p / 'eventos.csv', ['cuadro', 'evento'], [(3, 'agarrar'), (3, 'agarrar'), (11, 'soltar')])
    write_csv(g / 'eventos_gt.csv', ['cuadro', 'evento'], [(2, 'agarrar'), (5, 'soltar')])
    write_csv(g / 'visibilidad_gt.csv', ['inicio', 'fin', 'visible'], [(0, 0, 0), (1, 11, 1)])
    return video, p, g, tmp_path / 'out'


def test_full(sample):
    result, meta = evaluate_video(*sample)
    assert result['detection']['detection_rate'] == pytest.approx(1000 / 11)
    assert result['detection']['direct_rate'] is None
    assert result['detection']['direct_tp'] is None
    assert result['pck']['global_pck'] is None
    assert result['jitter']['jitter'] == 0
    e = result['events']
    assert (e['tp'], e['fp'], e['fn'], e['f1']) == (1, 2, 1, .4)
    assert not meta['input_identity_verified']
    out = sample[-1]
    assert json.loads((out / 'metrics.json').read_text()) == result
    with (out / 'event_matches.csv').open() as stream:
        matches = list(csv.DictReader(stream))
    assert sorted(r['resultado'] for r in matches) == ['FN', 'FP', 'FP', 'TP']
    assert next(r for r in matches if r['resultado'] == 'TP')['desfase'] == '1'
    with pytest.raises(FileExistsError):
        evaluate_video(*sample)


def test_events_only(sample):
    _, p, g, _ = sample
    (p / 'puntos.csv').unlink()
    (g / 'visibilidad_gt.csv').write_text('malformado')
    result, _ = evaluate_video(*sample, mode='events')
    assert result['detection'] is result['pck'] is result['jitter'] is None
    assert result['events']['tp'] == 1


def test_pose_only_with_provenance(sample):
    _, p, g, out = sample
    (p / 'eventos.csv').unlink()
    (g / 'eventos_gt.csv').write_text('malformado')
    write_csv(p / 'pose_metadata.csv', ['cuadro', 'source', 'handedness', 'confidence'],
              [(i, 'missing' if i < 2 else 'predicted' if i == 2 else 'detected', 'unknown', '') for i in range(12)])
    result, meta = evaluate_video(*sample, mode='pose')
    assert result['events'] is None and not (out / 'event_matches.csv').exists()
    assert result['detection']['direct_tp'] == 9
    assert meta['pose_provenance_available']


def test_reject_invalid_input(sample):
    _, p, g, out = sample
    write_csv(p / 'eventos.csv', ['cuadro', 'evento'], [(12, 'agarrar')])
    with pytest.raises(ValueError, match='fuera de rango'):
        evaluate_video(*sample, mode='events')
    assert not out.exists()
    (g / 'visibilidad_gt.csv').unlink()
    with pytest.raises(ValueError, match='Falta visibilidad'):
        evaluate_video(*sample, mode='pose')
    assert not out.exists()
