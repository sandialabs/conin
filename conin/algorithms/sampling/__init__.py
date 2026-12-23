"""Sampling of graphical models and constrained HMMs: :func:`sample`.

The torch MVR stopped sampler is ``conin.algorithms.sampling.mvr.mvr_stopped_sample``.
"""

from .query import SAMPLE_METHODS, default_method, sample
from .results import Sample, SampleResults

__all__ = ["SAMPLE_METHODS", "Sample", "SampleResults", "default_method", "sample"]
