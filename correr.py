"""Entrada oficial: video o carpeta RGB, sin cargar referencias reales."""
import argparse
from pathlib import Path
from data import VideoReader, ImageReader
from inference import build_pipeline, load_config, export_prediction

BASE = Path(__file__).resolve().parent


def main():
    """Procesa la entrada y exporta los dos CSV oficiales."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entrada', required=True, type=Path)
    parser.add_argument('--salida', required=True, type=Path)
    parser.add_argument('--config', type=Path, default=BASE / 'configs/final.yaml')
    parser.add_argument('--fps', type=float, default=30)
    args = parser.parse_args()
    pipeline = build_pipeline(load_config(args.config))
    source = ImageReader(args.entrada, fps=args.fps) if args.entrada.is_dir() else VideoReader(args.entrada)
    try:
        result = pipeline.run(source)
        export_prediction(result, args.salida)
        print(f'Cuadros: {len(result.poses)}; eventos: {len(result.events)}')
    finally:
        try:
            source.close()
        finally:
            pipeline.close()


if __name__ == '__main__':
    main()
