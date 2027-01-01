"""MVR inference on constrained HMMs (torch): MAP (Viterbi) and marginal MAP.

MAP runs through ``fmap_query(method="mvr_viterbi")``.  ``mvr_marginal_map``
is public for now: it is a different query, and it will get its own entry
point when the other tasks (learning, sampling) get theirs.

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
    # TODO: mvr_marginal_map is to become private behind its own task's
    # query function (like fmap_query), with the learning and sampling ones.
    "mvr_marginal_map": ".marginal_map",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
