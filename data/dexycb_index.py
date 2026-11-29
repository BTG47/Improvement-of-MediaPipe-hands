"""Índice de grabaciones y vistas DexYCB; no carga imágenes ni anotaciones."""
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass(frozen=True)
class Recording:
    subject_id: str
    recording_id: str
    path: Path
    cameras: tuple[str, ...]
    num_frames: int
    target_id: int
    target_index: int
    hand_side: str
    object_ids: tuple[int, ...]

    @property
    def id(self):
        return f'{self.subject_id}/{self.recording_id}'

@dataclass(frozen=True)
class Sequence:
    recording: Recording
    camera_id: str

    @property
    def sequence_id(self):
        return f'{self.recording.id}/{self.camera_id}'

    @property
    def path(self):
        return self.recording.path / self.camera_id

class DexYCBIndex:
    """Descubre grabaciones desde metadatos; rutas absolutas solo en memoria."""
    def __init__(self, root, subject='20200709-subject-01'):
        self.root = Path(root).resolve()
        self.subject = subject
        folder = self.root / subject
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        self._recordings = []
        for path in sorted(folder.iterdir()):
            if not path.is_dir():
                continue
            with (path/'meta.yml').open() as f:
                m = yaml.safe_load(f)
            cams = tuple(map(str, m['serials']))
            objects = tuple(m['ycb_ids'])
            n, target = m['num_frames'], m['ycb_grasp_ind']
            sides = m['mano_sides']
            if (type(n) is not int or n <= 0 or type(target) is not int or not 0 <= target < len(objects)
                or not cams or len(set(cams)) != len(cams) or len(set(objects)) != len(objects)
                or any(not c.isdigit() for c in cams) or len(sides) != 1 or sides[0] not in ('left','right')):
                raise ValueError(f'Metadatos inválidos: {path}')
            self._recordings.append(Recording(subject,path.name,path,cams,n,objects[target],target,sides[0],objects))
        if not self._recordings:
            raise ValueError('No se encontraron grabaciones')
        self._sequences = {s.sequence_id:s for r in self._recordings for c in r.cameras for s in [Sequence(r,c)]}

    def list_subjects(self):
        return [self.subject]

    def list_recordings(self):
        return list(self._recordings)

    def list_sequences(self):
        return list(self._sequences.values())

    def get_sequence(self, sequence_id):
        return self._sequences[sequence_id]
