"""The options of each :func:`~conin.algorithms.marginal_map.mmap_query` method."""

from typing import Any

from .base import Options, opt
from .when import Not, When


class MINLPMarginalMapOptions(Options):
    """``mmap_query(method="minlp")``."""

    solver: str = opt(
        "gurobi_direct_minlp",
        doc="The Pyomo solver: a global MINLP solver that supports ``exp``.",
    )
    solver_options: dict[str, Any] = opt(
        {}, doc="Options passed to the solver as they are."
    )
    solution_with_evidence: bool = opt(
        False,
        applies=When(model=Not("hmm")),
        doc="Include the evidence in the solution's ``states``.",
    )
    solver_output: bool = opt(False, doc="Show the solver's output.")
    W: float | None = opt(
        None,
        doc="The shift of the scenario log-likelihoods, which scales the "
        "objective (default: found with a greedy search).",
    )
    progress: bool = opt(
        False,
        doc="Print CONIN's steps: building the model and its size, solving.",
    )
