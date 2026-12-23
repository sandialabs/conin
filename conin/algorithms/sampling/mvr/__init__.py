"""MVR sampling on constrained HMMs (torch): stopped sampling.

Forward-filtering backward-sampling is ``sample(method="mvr_ffbs")``
(:func:`conin.algorithms.sampling.sample`).

The algorithms need torch, so the names below are imported on first access:
importing this package does not import torch.
"""

import importlib
from typing import Any

_EXPORTS = {
    "mvr_stopped_sample": ".stopped_sampling",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
