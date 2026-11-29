"""Lectura de video con recorridos independientes y timestamps nominales."""
from pathlib import Path
import cv2
from core import Frame, FrameSource, SequenceInfo

class VideoReader(FrameSource):
    """Decodifica secuencialmente; acceso aleatorio exacto por recorrido nuevo."""
    def __init__(self,path,sequence_id=None):
        self._path = Path(path)
        self._captures = []
        cap = self._open()
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok,image = cap.read()
            if not ok:
                raise ValueError(f'Video vacío o ilegible: {path}')
            h,w = image.shape[:2]
            self._info = SequenceInfo(sequence_id or self._path.stem,fps,n if n>0 else None,w,h)
        finally:
            cap.release()

    def _open(self):
        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f'No se pudo abrir {self._path}')
        return cap

    def get_info(self):
        return self._info

    def __iter__(self):
        cap = self._open()
        self._captures.append(cap)
        i=0
        try:
            while True:
                ok,image=cap.read()
                if not ok:
                    break
                if image.shape[:2] != (self._info.height,self._info.width):
                    raise ValueError('Resolución variable no soportada')
                yield Frame(i,i/self._info.fps,cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
                i+=1
            if self._info.num_frames is not None and i != self._info.num_frames:
                raise ValueError(f'Video incompleto: {i} != {self._info.num_frames}')
        finally:
            cap.release()
            if cap in self._captures:
                self._captures.remove(cap)

    def read_frame(self,index):
        if type(index) is not int or index<0:
            raise IndexError(index)
        iterator=iter(self)
        try:
            for frame in iterator:
                if frame.index == index:
                    return frame
            raise IndexError(index)
        finally:
            iterator.close()

    def close(self):
        for cap in self._captures:
            cap.release()
        self._captures.clear()
