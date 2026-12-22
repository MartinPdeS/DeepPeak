"""High-level composition of generation, detection, and analysis."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .simulation import Dataset
from .events import Events
from .core.config import AnalysisConfig, GenerationConfig
from .core.types import DetectionResult, Trace
from .core.protocols import Detector
from .generation.dataset import DataSet
from .generation.peak_count import PeakCount
from .generation.signal_generator import SignalGenerator
from .generation.kernels.base import BaseKernel


@dataclass
class PipelineResult:
    """Canonical output of one pipeline analysis.

    Parameters
    ----------
    trace : Trace
        Input trace analyzed by the pipeline.
    detection : DetectionResult
        Canonical peak-detection result.
    record : object, optional
        Full analyzer-specific record, when an analyzer was used.
    dataset : DataSet, optional
        Source generated dataset, when returned by ``generate_and_run``.
    metadata : dict, optional
        Per-result metadata.
    """

    trace: Trace
    detection: DetectionResult | Events
    record: Any = None
    dataset: Optional[DataSet] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class Pipeline:
    """Compose a generator, detector, and optional trace analyzer.

    Detection runs once. An optional downstream callable receives the same
    trace and detection and returns the application-specific record.

    Parameters
    ----------
    generator : SignalGenerator, optional
        Generator used by :meth:`generate`.
    detector : Detector
        Detector exposing ``detect(trace)``.
    analyzer : callable, optional
        Downstream callable accepting (trace, detection).
    generation_config : GenerationConfig, optional
        Default generation settings.
    analysis_config : AnalysisConfig, optional
        Default analysis settings.

    Examples
    --------
    >>> from DeepPeak import HeightPeakTrigger, StandardTraceAnalyzer
    >>> detector = StandardTraceAnalyzer(
    ...     std_trigger=HeightPeakTrigger(height=0.5)
    ... )
    >>> pipeline = Pipeline(detector=detector)
    >>> result = pipeline.run([0.0, 1.0, 0.0])
    """

    def __init__(
        self,
        *,
        generator: SignalGenerator | None = None,
        detector: Detector,
        analyzer: Callable[[Trace, DetectionResult], Any] | None = None,
        generation_config: GenerationConfig | None = None,
        analysis_config: AnalysisConfig | None = None,
    ) -> None:
        """Create a pipeline from generation and analysis components.

        Parameters
        ----------
        generator : SignalGenerator, optional
            Generator used by :meth:`generate`.
        detector : Detector
            Detector exposing ``detect(trace)``.
        analyzer : callable, optional
            Downstream callable accepting (trace, detection).
        generation_config : GenerationConfig, optional
            Default generation settings.
        analysis_config : AnalysisConfig, optional
            Default analysis settings.

        """
        self.generator = generator
        self.detector = detector
        self.analyzer = analyzer
        self.generation_config = generation_config
        self.analysis_config = analysis_config or AnalysisConfig()

    def run(
        self,
        signal: Trace | np.ndarray | list[float],
        *,
        dx: float | None = None,
        filename: str | Path | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> PipelineResult:
        """Analyze one trace and return a stable :class:`PipelineResult`.

        Parameters
        ----------
        signal : Trace or array-like
            Trace samples to analyze.
        dx : float, optional
            Sample spacing for array-like input.
        filename : path-like, optional
            Source filename for array-like input.
        metadata : dict, optional
            Metadata attached to the input trace and result.

        Returns
        -------
        PipelineResult
            Trace, detection result, and optional analyzer record.
        """

        config = self.analysis_config
        if isinstance(signal, Trace):
            if dx is not None or filename is not None:
                raise ValueError("dx and filename cannot override an existing Trace.")
            trace = signal
        else:
            trace = Trace(
                signal=np.asarray(signal, dtype=float),
                dx=config.dx if dx is None else dx,
                filename=config.filename if filename is None else filename,
                metadata=metadata or {},
            )

        detection = self.detector.detect(trace)
        record = None if self.analyzer is None else self.analyzer(trace, detection)

        return PipelineResult(
            trace=trace,
            detection=detection,
            record=record,
            metadata=dict(metadata or {}),
        )

    def generate(
        self,
        *,
        n_samples: int,
        kernel: BaseKernel,
        peak_count: PeakCount,
        config: GenerationConfig | None = None,
        **overrides: Any,
    ) -> DataSet:
        """Generate a dataset using configured acquisition conditions.

        Parameters
        ----------
        n_samples : int
            Number of traces to generate.
        kernel : BaseKernel
            Pulse kernel used for synthetic traces.
        peak_count : PeakCount
            Distribution used to sample peak counts.
        config : GenerationConfig, optional
            Generation settings overriding the pipeline default.
        **overrides : object
            Generation keyword arguments overriding ``config``.

        Returns
        -------
        DataSet
            Generated noisy signals and clean targets.
        """

        if self.generator is None:
            raise ValueError("Pipeline.generate requires a SignalGenerator.")
        config = config or self.generation_config
        kwargs = {} if config is None else config.signal_kwargs()
        kwargs.update(overrides)
        if config is not None and config.sequence_length != self.generator.sequence_length:
            raise ValueError("GenerationConfig sequence_length does not match the generator.")
        return self.generator.generate(
            n_samples=n_samples,
            kernel=kernel,
            peak_count=peak_count,
            **kwargs,
        )

    def run_dataset(self, dataset: DataSet | Dataset) -> list[PipelineResult]:
        """Analyze every observed signal in a generated dataset.

        Parameters
        ----------
        dataset : DataSet
            Dataset whose observed signals should be analyzed.

        Returns
        -------
        list of PipelineResult
            One result for each observed signal.
        """

        if isinstance(dataset, Dataset):
            return [self.run(trace, metadata={"dataset_index": index}) for index, trace in enumerate(dataset)]
        coordinates = np.asarray(dataset.x_values, dtype=float)
        spacing = float(coordinates[1] - coordinates[0]) if coordinates.size > 1 else 1.0
        results = []
        for index, signal in enumerate(dataset.signals):
            metadata = {"dataset_index": index}
            trace = Trace(signal=signal, dx=spacing, x_values=coordinates, metadata=metadata)
            results.append(self.run(trace, metadata=metadata))
        return results

    def generate_and_run(self, **kwargs: Any) -> list[PipelineResult]:
        """Generate a dataset and immediately analyze all generated signals.

        Parameters
        ----------
        **kwargs : object
            Arguments forwarded to :meth:`generate`.

        Returns
        -------
        list of PipelineResult
            Results linked to the generated dataset.
        """

        dataset = self.generate(**kwargs)
        results = self.run_dataset(dataset)
        for result in results:
            result.dataset = dataset
        return results


__all__ = ["Pipeline", "PipelineResult"]
