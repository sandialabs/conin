"""The options of each :func:`~conin.algorithms.sampling.sample` method.

Every method takes ``rng`` (``None``, a seed or a
:class:`numpy.random.Generator`, as everywhere in CONIN: see
:func:`conin.util.as_rng`) and ``progress``.
"""

from typing import Any

from .base import Options, opt

_RNG_DOC = (
    "``None`` (seeded from the operating system), a seed or a "
    "``numpy.random.Generator``; pass the same generator to successive calls "
    "to continue its stream."
)


class ForwardSampleOptions(Options):
    """``sample(method="forward")``."""

    rng: Any = opt(None, doc=_RNG_DOC)
    progress: bool = opt(False, doc="Print the steps of the sampling.")


class FFBSSampleOptions(Options):
    """``sample(method="ffbs")``."""

    rng: Any = opt(None, doc=_RNG_DOC)
    progress: bool = opt(False, doc="Print the steps of the sampling.")


class RejectionSampleOptions(Options):
    """``sample(method="rejection")``."""

    max_failures: int = opt(
        1000,
        ge=0,
        doc="Give up when this many draws in a row are rejected (the results "
        "then have the samples accepted so far and the termination condition "
        "``max_iterations``).",
    )
    rng: Any = opt(None, doc=_RNG_DOC)
    progress: bool = opt(False, doc="Print the steps of the sampling.")


class MVRFFBSSampleOptions(Options):
    """``sample(method="mvr_ffbs")``."""

    dtype: Any = opt(None, doc="The torch dtype (default ``torch.float64``).")
    device: Any = opt("cpu", doc="The torch device.")
    return_augmented: bool = opt(
        False, doc="Give each sample its decoded augmented path (``augmented``)."
    )
    rng: Any = opt(
        None,
        doc=_RNG_DOC + " It seeds the torch generator of the draws.",
    )
    progress: bool = opt(False, doc="Print the steps of the sampling.")
