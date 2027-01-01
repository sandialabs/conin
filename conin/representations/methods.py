"""The query methods and the representation kind each one runs on.

One table for :func:`~conin.algorithms.map.full_map.fmap_query`,
:func:`~conin.algorithms.map.marginal_map.mmap_query` and
:func:`~conin.algorithms.scoring.log_probability_query`: a method that several
queries support (``"variable_elimination"``) runs on the same representation
for all of them.  Which (model type, constraint family) pairs a method supports is
decided by the representation registry, not here.
"""

from collections.abc import Callable, Sequence
from typing import Any

from conin.exceptions import InvalidInputError
from conin.representations.base import ConstrainedModel

_IP_KINDS = {
    "markov_network": "pyomo",
    "strictly_feasible": "pyomo_strictly_feasible",
    "network_flow": "pyomo_network_flow",
}


def _integer_program_kind(cmodel: ConstrainedModel, options: Any) -> str:
    """``options.ip_formulation`` selects the formulation."""
    return _IP_KINDS[options.ip_formulation]


def _a_star_kind(cmodel: ConstrainedModel, options: Any) -> str:
    """Recursive constraints use recursive A*, the others A* with oracles."""
    return "recursive" if "recursive" in cmodel.constraint_families else "oracle"


REPRESENTATION_KINDS: dict[str, str | Callable[[ConstrainedModel, Any], str]] = {
    "integer_program": _integer_program_kind,
    "toulbar2": "toulbar2",
    "variable_elimination": "variable_elimination",
    "a_star": _a_star_kind,
    "viterbi": "matvec",
    "mvr_viterbi": "mvr",
    "minlp": "pyomo_mmap_minlp",
}
"""Method -> representation kind, or a function ``(cmodel, options) -> kind``."""

FULL_MAP_METHODS = (
    "integer_program",
    "toulbar2",
    "a_star",
    "viterbi",
    "variable_elimination",
    "mvr_viterbi",
)
"""The ``method`` values of :func:`~conin.algorithms.map.full_map.fmap_query`."""

MARGINAL_MAP_METHODS = ("minlp", "variable_elimination")
"""The ``method`` values of :func:`~conin.algorithms.map.marginal_map.mmap_query`."""

LOG_PROBABILITY_METHODS = ("variable_elimination",)
"""The ``method`` values of :func:`~conin.algorithms.scoring.log_probability_query`."""


def check_method(method: str, methods: Sequence[str], what: str) -> None:
    """Raise ``InvalidInputError("Unsupported <what>: ...")`` unless ``method`` is in ``methods``."""
    if method not in methods:
        raise InvalidInputError(
            f"Unsupported {what}: {method}. Expected one of: {', '.join(methods)}"
        )


def representation_kind(method: str, cmodel: ConstrainedModel, options: Any) -> str:
    """Return the representation kind that ``method`` runs on for ``cmodel``.

    ``options`` are the query's options (:mod:`conin.options`); they select
    the kind for ``"integer_program"`` (``ip_formulation``).
    """
    kind = REPRESENTATION_KINDS[method]
    return kind(cmodel, options) if callable(kind) else kind
