"""Contratos de datos y validaciones independientes de la inferencia."""
from dataclasses import dataclass
from numbers import Integral, Real
import math
import numpy as np
from .enums import PoseSource, Handedness, EventType


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} debe ser entero >= {minimum}")


def _real(value, name, minimum=0, strict=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value) or value < minimum or (strict and value == minimum):
        raise ValueError(f"{name} fuera de rango o no finito")


def _id(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("sequence_id debe ser una cadena no vacía")


def _confidence(value):
    if value is not None:
        _real(value, "confidence")
        if value > 1:
            raise ValueError("confidence debe estar entre 0 y 1")


def _array(value, shape, dtype, finite=False):
    # Copia respaldada por bytes inmutables: no altera el array del llamador.
    if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
        raise ValueError(f"Se esperaba ndarray {shape} de tipo {dtype}")
    if finite and not np.isfinite(value).all():
        raise ValueError("Las coordenadas predichas deben ser finitas")
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


@dataclass(frozen=True, eq=False)
class Frame:
    """Fotograma RGB original; el índice comienza en cero."""
    index: int
    timestamp_s: float
    image: np.ndarray

    def __post_init__(self):
        _integer(self.index, "index")
        _real(self.timestamp_s, "timestamp_s")
        a = self.image
        if not isinstance(a, np.ndarray) or a.ndim != 3 or a.shape[2] != 3 or min(a.shape) <= 0:
            raise ValueError("image debe tener dimensiones H x W x 3 positivas")
        object.__setattr__(self, "image", _array(a, a.shape, np.uint8))

    @property
    def width(self) -> int:
        return self.image.shape[1]

    @property
    def height(self) -> int:
        return self.image.shape[0]


@dataclass(frozen=True)
class SequenceInfo:
    """Información de entrada sin anotaciones privilegiadas."""
    sequence_id: str
    fps: float
    num_frames: int | None
    width: int
    height: int

    def __post_init__(self):
        _id(self.sequence_id)
        _real(self.fps, "fps", strict=True)
        if self.num_frames is not None:
            _integer(self.num_frames, "num_frames")
        _integer(self.width, "width", 1)
        _integer(self.height, "height", 1)


@dataclass(frozen=True, eq=False)
class HandPose:
    """Pose completa en píxeles originales o ausencia explícita."""
    frame_index: int
    landmarks: np.ndarray | None
    source: PoseSource
    handedness: Handedness
    confidence: float | None = None

    def __post_init__(self):
        _integer(self.frame_index, "frame_index")
        if not isinstance(self.source, PoseSource) or not isinstance(self.handedness, Handedness):
            raise ValueError("source y handedness deben ser enumeraciones del núcleo")
        if (self.landmarks is None) != (self.source is PoseSource.MISSING):
            raise ValueError("MISSING debe corresponder exactamente a landmarks=None")
        if self.landmarks is not None:
            object.__setattr__(self, "landmarks", _array(self.landmarks, (21, 2), np.float32, True))
        _confidence(self.confidence)


@dataclass(frozen=True)
class Event:
    """Evento puntual; no representa un estado persistente."""
    frame_index: int
    event_type: EventType
    confidence: float | None = None

    def __post_init__(self):
        _integer(self.frame_index, "frame_index")
        if not isinstance(self.event_type, EventType):
            raise ValueError("event_type debe ser EventType")
        _confidence(self.confidence)


@dataclass
class SequencePrediction:
    """Salida ordenada de una secuencia, sin referencias reales."""
    sequence_id: str
    poses: list[HandPose]
    events: list[Event]

    def __post_init__(self):
        self.poses = list(self.poses)
        self.events = list(self.events)
        self.validate()

    def validate(self, expected_frames: int | None = None) -> None:
        """Revalidar antes de evaluar/exportar, incluso tras modificar listas."""
        _id(self.sequence_id)
        if expected_frames is not None:
            _integer(expected_frames, "expected_frames")
            if len(self.poses) != expected_frames:
                raise ValueError("Cantidad de poses distinta de la cantidad de cuadros")
        if any(not isinstance(p, HandPose) or p.frame_index != i for i, p in enumerate(self.poses)):
            raise ValueError("Debe existir una pose por cuadro en orden desde cero")
        if any(not isinstance(e, Event) or e.frame_index >= len(self.poses) for e in self.events):
            raise ValueError("Evento fuera de la secuencia o inválido")


@dataclass(frozen=True, eq=False)
class FrameAnnotation:
    """Referencia por cuadro; admite puntos inválidos y visibilidad desconocida."""
    frame_index: int
    landmarks: np.ndarray | None
    hand_visible: bool | None

    def __post_init__(self):
        _integer(self.frame_index, "frame_index")
        if self.hand_visible is not None and not isinstance(self.hand_visible, bool):
            raise ValueError("hand_visible debe ser bool o None")
        if self.landmarks is not None:
            # No imponer aquí la semántica de sentinelas del dataset.
            object.__setattr__(self, "landmarks", _array(self.landmarks, (21, 2), np.float32))


@dataclass
class GroundTruth:
    """Referencias independientes: None significa no disponible, no ausencia."""
    sequence_id: str
    frames: list[FrameAnnotation] | None
    events: list[Event] | None
    evaluated_event_types: frozenset[EventType]

    def __post_init__(self):
        _id(self.sequence_id)
        self.evaluated_event_types = frozenset(self.evaluated_event_types)
        if any(not isinstance(t, EventType) for t in self.evaluated_event_types):
            raise ValueError("Tipos de eventos evaluables inválidos")
        if self.frames is not None:
            self.frames = list(self.frames)
            if any(not isinstance(f, FrameAnnotation) or f.frame_index != i for i, f in enumerate(self.frames)):
                raise ValueError("Referencias por cuadro deben estar ordenadas y completas")
        if self.events is not None:
            self.events = list(self.events)
            if any(not isinstance(e, Event) or e.event_type not in self.evaluated_event_types or (self.frames is not None and e.frame_index >= len(self.frames)) for e in self.events):
                raise ValueError("Evento de referencia inválido")
