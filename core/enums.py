"""Enumeraciones compartidas por los componentes del sistema."""
from enum import Enum


class PoseSource(str, Enum):
    """Procedencia de la pose, no una garantía de precisión."""
    MISSING = "missing"
    DETECTED = "detected"
    PREDICTED = "predicted"
    INTERPOLATED = "interpolated"


class Handedness(str, Enum):
    """Lateralidad estimada por el algoritmo."""
    LEFT = "left"
    RIGHT = "right"
    UNKNOWN = "unknown"


class EventType(str, Enum):
    """Transiciones discretas exportables al formato oficial."""
    GRASP = "agarrar"
    RELEASE = "soltar"
