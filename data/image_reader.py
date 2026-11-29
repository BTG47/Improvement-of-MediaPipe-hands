"""Lectura RGB reiterable de carpetas, sin cargar todas las imágenes."""
from pathlib import Path
import re
import cv2
from core import Frame, FrameSource, SequenceInfo


def read_rgb(path):
    """Decodifica una imagen en RGB o falla explícitamente."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'No se pudo decodificar {path}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

class ImageReader(FrameSource):
    """Orden natural; acceso aleatorio independiente de la iteración."""
    def __init__(self, folder, fps=30, sequence_id=None, *, paths=None):
        folder = Path(folder)
        self._paths = tuple(paths) if paths is not None else tuple(sorted(
            (p for p in folder.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'}),
            key=lambda p: (tuple(int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)',p.name)),p.name)))
        if not self._paths:
            raise ValueError('Carpeta sin imágenes')
        h,w = read_rgb(self._paths[0]).shape[:2]
        self._info = SequenceInfo(sequence_id or folder.name,fps,len(self._paths),w,h)

    def get_info(self):
        return self._info

    def read_frame(self,index):
        if type(index) is not int or not 0 <= index < len(self._paths):
            raise IndexError(index)
        image = read_rgb(self._paths[index])
        if image.shape != (self._info.height,self._info.width,3):
            raise ValueError(f'Resolución inconsistente: {self._paths[index]}')
        return Frame(index,index/self._info.fps,image)

    def __iter__(self):
        for i in range(len(self._paths)):
            yield self.read_frame(i)

    def close(self):
        """No mantiene archivos abiertos."""
