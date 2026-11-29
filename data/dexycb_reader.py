"""Fuente RGB DexYCB: no conserva metadatos privilegiados ni abre NPZ."""
from .image_reader import ImageReader

class DexYCBReader(ImageReader):
    """Recibe una vista indexada y conserva únicamente rutas RGB."""
    def __init__(self, sequence):
        paths = [sequence.path/f'color_{i:06d}.jpg' for i in range(sequence.recording.num_frames)]
        super().__init__(sequence.path,30,sequence.sequence_id,paths=paths)
