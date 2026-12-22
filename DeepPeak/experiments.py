"""Dilution-series analysis using interchangeable event detectors."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import re
import pandas as pd
from .core.types import Trace


@dataclass
class ExperimentResult:
    """One event table per detector and recording, with count rates in Hz."""

    records: list

    def to_dataframe(self):
        """Return one row per detector and acquisition."""
        return pd.DataFrame([{k: v for k, v in row.items() if k != "events"} for row in self.records])

    @property
    def plot(self):
        """Return the dilution-series plotting interface."""
        from .views import ExperimentPlots

        return ExperimentPlots(self)


@dataclass
class Experiment:
    """Run independent recordings with a shared detector or compare several detectors."""

    detector: object = None
    files: list = field(default_factory=list)
    csv_options: dict = field(default_factory=dict)

    @classmethod
    def from_folder(cls, folder, *, filename_pattern="dilution_{dilution}x_{replicate}.csv", **csv_options):
        """Match numeric dilution factors and replicate IDs in a directory."""
        pattern = re.escape(filename_pattern).replace(re.escape("{dilution}"), r"(?P<dilution>\d+(?:\.\d+)?)").replace(re.escape("{replicate}"), r"(?P<replicate>\d+)")
        if "{dilution}" not in filename_pattern:
            raise ValueError("Include {dilution} in filename_pattern.")
        files = []
        for path in sorted(Path(folder).iterdir()):
            match = re.fullmatch(pattern, path.name)
            if path.is_file() and match:
                dilution = float(match["dilution"])
                if dilution <= 0:
                    raise ValueError("Dilution must be positive.")
                files.append((path, dilution, match.groupdict().get("replicate")))
        if not files:
            raise ValueError("No matching recordings.")
        return cls(files=files, csv_options=csv_options)

    def run(self, *, signals, workers=1):
        """Return one event table per acquisition in input order."""
        if self.detector is None:
            raise ValueError("Supply a detector to Experiment.")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self.detector.detect, signals))

    def analyze(self, *, detector, initial_concentration=None):
        """Analyze a folder with one detector."""
        return self.compare(detectors={type(detector).__name__: detector}, initial_concentration=initial_concentration)

    def compare(self, *, detectors, initial_concentration=None):
        """Evaluate every detector on the same recordings."""
        if not self.files or not detectors:
            raise ValueError("Expected matched files and named detectors.")
        records = []
        for path, dilution, replicate in self.files:
            trace = Trace.from_csv(path, **self.csv_options)
            for name, detector in detectors.items():
                events = trace.detect(detector)
                records.append(
                    dict(
                        filename=path.name,
                        dilution=dilution,
                        replicate=replicate,
                        detector=name,
                        concentration=None if initial_concentration is None else initial_concentration / dilution,
                        count=len(events),
                        count_rate=events.count_rate.m_as("Hz"),
                        events=events,
                    )
                )
        return ExperimentResult(records)
