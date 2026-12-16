"""MVR inference on constrained HMMs (torch): MAP (Viterbi) and marginal MAP.

The satisfaction probability and first satisfaction time queries are in
:mod:`conin.algorithms.other_queries.mvr`.

The algorithms need torch, so the names below are imported on first access:
importing this package does not import torch.
"""

import importlib
from typing import Any

_EXPORTS = {
    "MvrMarginalMapSolution": ".marginal_map",
    "MvrViterbiSolution": ".viterbi",
    "mvr_marginal_map": ".marginal_map",
    "mvr_viterbi": ".viterbi",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
