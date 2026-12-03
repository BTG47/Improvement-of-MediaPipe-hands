"""Registro explícito de métodos y construcción desde configuración YAML."""
from pathlib import Path
import yaml
from core import HandPoseEstimator, EventDetector, PoseRefiner
from .estimators.mediapipe_estimator import MediaPipeEstimator
from .estimators.clahe_estimator import CLAHEEstimator
from .estimators.gamma_estimator import GammaEstimator
from .events.simple_detector import SimpleEventDetector
from .events.motion_grasp_detector import MotionGraspDetector
from .pipeline import InferencePipeline
from .refiners.ema import EMARefiner

BASE = Path(__file__).resolve().parents[1]
ESTIMATORS = {
    'mediapipe': MediaPipeEstimator,
    'clahe': CLAHEEstimator,
    'gamma': GammaEstimator,
}
REFINERS = {'ema': EMARefiner}
EVENT_DETECTORS = {'simple': SimpleEventDetector, 'motion_grasp': MotionGraspDetector}


def load_config(path):
    """Lee configuración sin ejecutar código ni descubrir plugins."""
    with Path(path).open(encoding='utf-8') as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError('Configuración YAML inválida')
    return config


def _build(spec, registry, expected_type):
    if not isinstance(spec, dict) or set(spec) - {'method', 'params'} or spec.get('method') not in registry:
        raise ValueError(f'Método no registrado o configuración inválida: {spec}')
    params = spec.get('params', {})
    if not isinstance(params, dict):
        raise ValueError('params debe ser un mapa')
    params = dict(params)
    if 'model_path' in params:
        params['model_path'] = BASE / params['model_path']
    instance = registry[spec['method']](**params)
    if not isinstance(instance, expected_type):
        raise TypeError('El método no implementa el contrato requerido')
    return instance


def build_pipeline(config):
    """Construye el pipeline sin inicializar modelos hasta reset."""
    if set(config) - {'name', 'seed', 'estimator', 'refiner', 'event_detector'}:
        raise ValueError('Claves de configuración desconocidas')
    return InferencePipeline(
        _build(config.get('estimator'), ESTIMATORS, HandPoseEstimator),
        _build(config.get('event_detector'), EVENT_DETECTORS, EventDetector),
        None if config.get('refiner') is None else _build(config['refiner'], REFINERS, PoseRefiner))
