"""Protocols defining the boundaries between DeepPeak subsystems."""

from __future__ import annotations
from typing import Protocol, TYPE_CHECKING

from .types import DetectionResult, MetricResult, Trace


if TYPE_CHECKING:
    from ..events import Events


class Detector(Protocol):
    """Common interface for classical and neural detectors."""

    def detect(self, trace: Trace) -> DetectionResult | Events:
        """Detect peaks in a trace."""


class MetricCalculator(Protocol):
    """Interface for pure metric calculators."""

    def compute(self, trace: Trace, detection: DetectionResult) -> MetricResult:
        """Compute metrics without creating plots or modifying the inputs."""
