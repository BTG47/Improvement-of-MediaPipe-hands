"""API pública del evaluador local."""
from .evaluator import Evaluator, SequenceMetrics, EVALUATION_VERSION
from .aggregation import aggregate_metrics, compare_metrics
