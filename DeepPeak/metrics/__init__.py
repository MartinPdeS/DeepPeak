"""Stable metrics namespace."""

from .resolution import gaussian_bounds
from ..analysis.metrics import (
    EventArrivalDistribution,
    PeakAmplitudeDistribution,
    PeakCountSeriesResult,
    PeakWidthDistribution,
    PoissonSeriesDiagnostics,
    TraceRecord,
    WaveNetAnalyzerConfig,
    resolve_series_or_result,
)
from ..core.types import DetectionResult, MetricResult, SeriesResult

__all__ = [
    "gaussian_bounds",
    "DetectionResult",
    "EventArrivalDistribution",
    "MetricResult",
    "PeakAmplitudeDistribution",
    "PeakCountSeriesResult",
    "PeakWidthDistribution",
    "PoissonSeriesDiagnostics",
    "SeriesResult",
    "TraceRecord",
    "WaveNetAnalyzerConfig",
    "resolve_series_or_result",
]
