"""Solve toulbar2 MAP query models.

The models are built by the ``"toulbar2"`` representations
(:mod:`conin.representations.toulbar2`).
"""

from typing import Any

import munch
from pyomo.common.timing import TicTocTimer

from conin.algorithms.inference.query_checks import reject_partial_query
from conin.algorithms.inference.results import (
    RawMapResults,
    RawSolution,
)
from conin.util import try_import

from conin.representations.toulbar2.common import (
    Contradiction,
    Toulbar2FactorRepresentation,
)

with try_import() as pytoulbar2_available:
    import pytoulbar2  # noqa: F401


def _solve_toulbar2(
    repn: Toulbar2FactorRepresentation, q: munch.Munch
) -> RawMapResults:
    """Solve a MAP query on a ``"toulbar2"`` representation of an MN, BN or DBN.

    ``q`` is the query of :func:`~conin.algorithms.inference.map_query` (``variables``,
    ``evidence`` and ``options``).  The options are ``solver_output``
    (show toulbar2's output: its verbosity 0 instead of -1), ``write_uai_file`` (write the
    UAI file that toulbar2 reads to this path), and the options of
    :func:`_solve_cfn`.  An HMM is solved as its unrolled
    DBN (:func:`~conin.algorithms.inference.hmm_results.solve_unrolled_hmm`).

    Raises
    ------
    ImportError
        If pytoulbar2 is not installed.
    """
    if not pytoulbar2_available:
        raise ImportError("method='toulbar2' needs pytoulbar2, which is not installed")
    o = q.options
    verbose = 0 if o.solver_output else -1
    write_uai_file = o.write_uai_file
    with_evidence = o.get("solution_with_evidence")
    reject_partial_query(q.variables, repn.nodes)
    solver_timer = TicTocTimer()
    solver_timer.tic(None)
    q.progress("Building the toulbar2 model")
    try:
        model = repn.create_model(
            evidence=q.evidence,
            verbose=verbose,
            write_uai_file=write_uai_file,
        )
    except Contradiction:
        q.progress("Built: the constraints exclude every assignment")
        # toulbar2 found while the model was built (a constraint that the
        # evidence or the other constraints contradict) that it has no solution.
        return RawMapResults.none(
            solver_timer.toc(None),
            termination_message="toulbar2 found a contradiction while building the "
            "model: the evidence or the constraints exclude every assignment.",
        )
    q.progress(f"Built: {len(model.V)} variables")
    q.progress("Solving with toulbar2")
    raw = _solve_cfn(model, solution_with_evidence=with_evidence)
    q.progress(f"Solved: {raw.termination_condition.value}")
    return raw


def _solve_cfn(model: Any, *, solution_with_evidence: bool = False) -> RawMapResults:
    """Solve a model built by a ``"toulbar2"`` representation (unfinished results).

    The model is a ``pytoulbar2.CFN`` with the ``V``, ``states`` and
    ``V_evidence`` attributes that map its variables back to the nodes.  The
    solution's ``solver_objective`` is the CFN's primal bound; a CFN without
    a solution gives ``infeasible_or_zero_probability``.
    """
    solver_timer = TicTocTimer()
    solver_timer.tic(None)
    res = model.Solve()
    solve_time = solver_timer.toc(None)
    if res is None:
        # pytoulbar2 returns None when no solution exists; conin sets no time
        # limit, so this is never a search that stopped early.
        return RawMapResults.none(solve_time)
    solution, primal_bound, num_solutions = res
    var = {
        name: model.states[i][solution[i]]
        for name, i in model.V.items()
        if solution_with_evidence or name not in model.V_evidence
    }
    soln = RawSolution(states=var, solver_objective=primal_bound)
    return RawMapResults(solutions=[soln], solve_time=solve_time)
