"""Visualiza los CSV de correr.py sobre el video original, sin inferencia."""
import argparse
import csv
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from data import VideoReader
from tools.drawing import draw_landmarks


def load_csv(folder):
    """Lee poses completas o ausentes y eventos con índices base cero."""
    columns = ['cuadro'] + [f'{a}{i}' for i in range(21) for a in ('x', 'y')]
    poses = []
    with (folder / 'puntos.csv').open(newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        if next(reader, None) != columns:
            raise ValueError('Cabecera de puntos inválida')
        for i, row in enumerate(reader):
            if len(row) != 43 or int(row[0]) != i:
                raise ValueError(f'Fila inválida: cuadro {i}')
            coords = row[1:]
            if any(coords) and not all(coords):
                raise ValueError(f'Pose parcial: cuadro {i}')
            points = np.asarray(coords, dtype=np.float32).reshape(21, 2) if any(coords) else None
            if points is not None and not np.isfinite(points).all():
                raise ValueError(f'Pose no finita: cuadro {i}')
            poses.append(points)
    events = defaultdict(list)
    with (folder / 'eventos.csv').open(newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        if next(reader, None) != ['cuadro', 'evento']:
            raise ValueError('Cabecera de eventos inválida')
        for row in reader:
            i, kind = int(row[0]), row[1]
            if len(row) != 2 or not 0 <= i < len(poses) or kind not in ('agarrar', 'soltar'):
                raise ValueError('Evento inválido')
            events[i].append(kind)
    return poses, events


def render(entrada, predicciones, salida, indices=False):
    """Exporta un MP4 anotado y comprueba la longitud de la secuencia."""
    entrada, predicciones, salida = map(Path, (entrada, predicciones, salida))
    if salida.suffix.lower() != '.mp4' or salida.exists():
        raise ValueError('La salida debe ser un MP4 nuevo')
    poses, events = load_csv(predicciones)
    source = VideoReader(entrada)
    temp = None
    writer = None
    try:
        info = source.get_info()
        if info.num_frames is not None and len(poses) != info.num_frames:
            raise ValueError('El video y los CSV tienen distinta longitud')
        salida.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(suffix='.mp4', dir=salida.parent)
        os.close(fd)
        temp = Path(name)
        w, h = info.width, info.height
        writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*'mp4v'), info.fps,
                                 (w + w % 2, h + 64 + h % 2))
        if not writer.isOpened():
            raise RuntimeError('Codec MP4 no disponible')
        n = 0
        last = None
        # El último evento permanece visible como historial, no como estado físico.
        for frame in source:
            if frame.index != n or n >= len(poses):
                raise ValueError('Índices de video y CSV incompatibles')
            points = poses[n]
            image = cv2.cvtColor(draw_landmarks(frame.image, points, indices=indices), cv2.COLOR_RGB2BGR)
            image = cv2.copyMakeBorder(image, 64, h % 2, 0, w % 2, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            current = events.get(n, [])
            if current:
                last = (n, ', '.join(current))
            status = 'Pose disponible' if points is not None else 'Sin pose'
            cv2.putText(image, f'Cuadro {n}/{len(poses)-1} | {status}', (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
            cv2.putText(image, 'Evento: ' + (', '.join(current) or '-'), (8, 39), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,220,255), 1)
            cv2.putText(image, f'Ultimo: {last[1]} ({last[0]})' if last else 'Ultimo: ninguno', (8, 57), cv2.FONT_HERSHEY_SIMPLEX, .45, (200,200,200), 1)
            writer.write(image)
            n += 1
        if n != len(poses) or n == 0:
            raise ValueError('Longitud de predicciones incompatible')
        writer.release()
        # Verifica que el archivo generado se pueda decodificar completamente.
        cap = cv2.VideoCapture(str(temp))
        try:
            count = 0
            while cap.read()[0]:
                count += 1
            if count != n:
                raise RuntimeError('El MP4 generado tiene cuadros faltantes')
        finally:
            cap.release()
        os.link(temp, salida)
    finally:
        if writer is not None:
            writer.release()
        source.close()
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f'Salida: {salida}; cuadros: {n}; eventos: {sum(map(len, events.values()))}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('entrada', 'predicciones', 'salida'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--indices', action='store_true', help='Mostrar índices de landmarks')
    args = parser.parse_args()
    render(args.entrada, args.predicciones, args.salida, args.indices)
