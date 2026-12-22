"""The options of each :func:`~conin.algorithms.inference.map_query` method.

The solver mixins (:class:`PyomoSolverOptions`, ...) are for any task on that
solver: e.g. learning with an integer program would combine a learning base
class with :class:`PyomoSolverOptions`.
"""

from pathlib import Path
from typing import Any, Literal

from pydantic import field_validator, model_validator

from .base import Options, opt
from .when import Not, OneOf, When

_FACTOR_IP = OneOf("markov_network", "strictly_feasible")


class SolutionWithEvidence(Options):
    """For methods whose solutions can include the evidence."""

    solution_with_evidence: bool = opt(
        False,
        applies=When(model=Not("hmm")),
        doc="Include the evidence in each solution's ``states``.",
    )


class NumSolutions(Options):
    """For methods that can return several solutions, best first."""

    num_solutions: int = opt(1, ge=1, doc="Number of solutions, best first.")


class PyomoSolverOptions(Options):
    """A MIP or LP solved with Pyomo."""

    solver: str | None = opt(
        None, doc="The Pyomo solver (default: the first MIP solver found)."
    )
    solver_options: dict[str, Any] = opt(
        {},
        doc="Options passed to the solver as they are; options that CONIN "
        "sets itself (e.g. ``num_solutions``, ``tee``) raise.",
    )


class IntegerProgramMapOptions(SolutionWithEvidence, NumSolutions, PyomoSolverOptions):
    """``map_query(method="integer_program")``."""

    ip_formulation: Literal["markov_network", "strictly_feasible", "network_flow"] = (
        opt(
            "markov_network",
            doc="The formulation (``network_flow``: HMMs only).",
        )
    )
    solution_with_evidence: bool = opt(
        False,
        applies=When(model=Not("hmm"), ip_formulation=_FACTOR_IP),
        doc="Include the evidence in each solution's ``states``.",
    )
    tee: bool = opt(
        False,
        applies=When(ip_formulation=_FACTOR_IP),
        doc="Show the solver's output.",
    )
    write_lp_file: str | Path | None = opt(
        None,
        applies=When(ip_formulation=_FACTOR_IP, solver=Not("or_topas")),
        doc="Write the integer program to this LP file.",
    )
    use_cut_generation: bool = opt(
        False,
        applies=When(ip_formulation=_FACTOR_IP),
        doc="Leave out the c5 constraints and add them as lazy cuts (gurobi only).",
    )
    c5_user_cuts: bool = opt(
        False,
        applies=When(solver="gurobi", use_cut_generation=True),
        doc="Also add the c5 constraints as user cuts.",
    )
    c5_cut_tol: float = opt(
        1e-6,
        applies=When(solver="gurobi", use_cut_generation=True),
        doc="Violation tolerance of the c5 cuts.",
    )
    c5_max_cuts_per_node: int = opt(
        100,
        applies=When(solver="gurobi", use_cut_generation=True),
        doc="Most c5 cuts added per node.",
    )
    num_solutions: int = opt(
        1,
        ge=1,
        doc="Number of solutions, best first (above 1: ``solver='or_topas'``).",
    )
    topas_method: Literal["balas", "gurobi_solution_pool"] = opt(
        "balas",
        applies=When(solver="or_topas"),
        doc="How or_topas enumerates the solutions.",
    )
    debug: bool = opt(
        False,
        applies=When(ip_formulation="network_flow"),
        doc="Print progress.",
    )
    quiet: bool = opt(
        True,
        applies=When(ip_formulation="network_flow"),
        doc="Hide the solver's output.",
    )

    @field_validator("ip_formulation", mode="before")
    @classmethod
    def _default_formulation(cls, value: Any) -> Any:
        return "markov_network" if value is None else value

    @model_validator(mode="after")
    def _several_solutions_need_or_topas(self) -> "IntegerProgramMapOptions":
        # Checked again when map_query fills in the default solver.
        n, solver = self._peek("num_solutions"), self._peek("solver")
        if n != 1 and solver is not None and solver != "or_topas":
            raise ValueError(
                f"num_solutions={n} needs solver='or_topas' "
                f"(solver={solver!r} finds one solution)"
            )
        return self


class Toulbar2MapOptions(SolutionWithEvidence):
    """``map_query(method="toulbar2")``."""

    verbose: int = opt(-1, doc="The toulbar2 verbosity.")
    write_uai_file: str | Path | None = opt(
        None, doc="Write the UAI file that toulbar2 reads to this path."
    )


class VariableEliminationMapOptions(SolutionWithEvidence):
    """``map_query(method="variable_elimination")``."""

    write_uai_file: str | Path | None = opt(
        None, doc="Write the factor model, with the constraint factors, to this file."
    )


class AStarMapOptions(NumSolutions):
    """``map_query(method="a_star")``."""

    max_iterations: int | None = opt(None, doc="Stop after this many iterations.")
    max_time: float | None = opt(None, doc="Stop after this many seconds.")
    max_prefixes: int | None = opt(None, doc="Stop after this many prefixes.")
    debug: bool = opt(False, doc="Print progress.")


class ViterbiMapOptions(Options):
    """``map_query(method="viterbi")`` (no options)."""


class MVRViterbiMapOptions(Options):
    """``map_query(method="mvr_viterbi")``."""

    dtype: Any = opt(None, doc="The torch dtype (default ``torch.float32``).")
    device: Any = opt("cpu", doc="The torch device.")
