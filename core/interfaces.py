"""Interfaces de lectura e inferencia sin dependencias concretas."""
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from .types import Frame, SequenceInfo, GroundTruth, HandPose, Event


class FrameSource(ABC):
    """Fuente RGB reiterable con acceso aleatorio independiente."""
    @abstractmethod
    def get_info(self) -> SequenceInfo:
        """Obtener los metadatos de entrada permitidos."""

    @abstractmethod
    def __iter__(self) -> Iterator[Frame]:
        """Iniciar un recorrido desde el primer cuadro."""

    @abstractmethod
    def read_frame(self, index: int) -> Frame:
        """Leer un cuadro sin alterar un recorrido activo."""

    @abstractmethod
    def close(self) -> None:
        """Liberar los recursos de lectura."""


class AnnotationSource(ABC):
    """Fuente de referencias reservada para investigación y evaluación."""
    @abstractmethod
    def get_ground_truth(self) -> GroundTruth:
        """Cargar las referencias de la secuencia."""


class HandPoseEstimator(ABC):
    """Estimador por fotograma con estado aislado entre secuencias."""
    @abstractmethod
    def reset(self, info: SequenceInfo) -> None:
        """Eliminar estado anterior e inicializar la secuencia."""

    @abstractmethod
    def estimate(self, frame: Frame) -> HandPose:
        """Entregar una pose para el índice recibido, aun si falta la mano."""

    def finish(self) -> None:
        """Finalizar el recorrido; opcional para implementaciones concretas."""

    def close(self) -> None:
        """Liberar recursos; opcional para implementaciones concretas."""


class PoseRefiner(ABC):
    """Refinamiento opcional de trayectoria, sin acceso a referencias reales."""
    @abstractmethod
    def refine(self, source: FrameSource, poses: Sequence[HandPose]) -> list[HandPose]:
        """Conservar índices y longitud; aislar el estado de cada invocación."""


class EventDetector(ABC):
    """Detector de transiciones basado en RGB y poses estimadas."""
    @abstractmethod
    def reset(self, info: SequenceInfo) -> None:
        """Inicializar el estado para una nueva secuencia."""

    @abstractmethod
    def detect(self, source: FrameSource, poses: Sequence[HandPose]) -> list[Event]:
        """Detectar eventos sin forzar conteos ni alternancia."""

    def close(self) -> None:
        """Liberar recursos si la implementación lo requiere."""
