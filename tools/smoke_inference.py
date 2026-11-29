"""Prueba real sobre una vista explorada de dev, sin leer anotaciones."""
import argparse
import hashlib
import os
from pathlib import Path
from dotenv import load_dotenv
from data import DexYCBIndex, DexYCBReader
from data.splits import load_splits
from inference import build_pipeline, load_config, export_prediction

BASE = Path(__file__).resolve().parents[1]


def main():
    """Ejecuta el baseline y guarda predicciones de una vista dev."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', default='20200709_141754')
    parser.add_argument('--camera', default='836212060125')
    parser.add_argument('--output', type=Path, default=BASE / 'results/smoke_inference')
    args = parser.parse_args()
    load_dotenv(BASE / '.env')
    index = DexYCBIndex(os.environ['DEXYCB_ROOT'], os.getenv('DEXYCB_SUBJECT', '20200709-subject-01'))
    recording_id = f'{index.subject}/{args.recording}'
    if recording_id not in load_splits(index, BASE / 'configs/splits')['dev']:
        parser.error('Solo se permite dev')
    if args.output.exists():
        parser.error('Directorio de salida existente; elegir otro --output')
    source = DexYCBReader(index.get_sequence(f'{recording_id}/{args.camera}'))
    pipeline = build_pipeline(load_config(BASE / 'configs/baseline.yaml'))
    try:
        prediction = pipeline.run(source)
        export_prediction(prediction, args.output, include_metadata=True)
        print('Cuadros:', len(prediction.poses))
        print('Poses disponibles:', sum(p.landmarks is not None for p in prediction.poses))
        print('Eventos:', [(e.frame_index, e.event_type.value) for e in prediction.events])
        print('SHA256 modelo:', hashlib.sha256((BASE / 'models/hand_landmarker.task').read_bytes()).hexdigest())
        print('Salida:', args.output)
    finally:
        source.close()
        pipeline.close()


if __name__ == '__main__':
    main()
