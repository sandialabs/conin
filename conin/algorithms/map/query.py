"""The ``map_query`` entry point, the public MAP function.

It runs a full MAP query with :func:`~conin.algorithms.map.full_map.fmap_query`,
and a marginal MAP query (query variables are given) with
:func:`~conin.algorithms.map.marginal_map.mmap_query`.
"""

from collections.abc import Collection
from typing import Any

from conin.algorithms.map.full_map import fmap_query
from conin.algorithms.map.marginal_map import mmap_query
from conin.algorithms.map.results import MapQueryResults
from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import GraphicalModel
from conin.options import Options


def map_query(
    pgm: GraphicalModel | ConstrainedGraphicalModel,
    *,
    method: str,
    variables: Collection[Any] | None = None,
    evidence: Any = None,
    start: int = 0,
    stop: int | None = None,
    options: Options | None = None,
    **option_keywords: Any,
) -> MapQueryResults:
    """Compute a full or marginal MAP assignment

    Without ``variables``, this is a full MAP query: the most likely states of
    all the variables that are not evidence.  With ``variables``, it is a
    marginal MAP query: the most likely states of those variables, with the
    others summed out.

    The model is normalised to a constrained model (a bare model is used with
    no constraints), ``method`` selects a representation of it (see the table
    below), and the query is solved on that representation.

    ======================== =========================================== =======================
    ``method``               representation kind                         models
    ======================== =========================================== =======================
    ``integer_program``      ``"pyomo"``; ``"pyomo_strictly_feasible"``  MN, BN, DBN, HMM
                             with ``ip_formulation=                      (network flow: HMM)
                             "strictly_feasible"``; or
                             ``"pyomo_network_flow"`` with
                             ``ip_formulation="network_flow"``
    ``toulbar2``             ``"toulbar2"``                              MN, BN, DBN, HMM
    ``variable_elimination`` ``"variable_elimination"``                  MN, BN, DBN, HMM
    ``a_star``               ``"oracle"``, or ``"recursive"`` for        HMM
                             recursive constraints
    ``viterbi``              ``"matvec"`` (no constraints)               HMM
    ``mvr_viterbi``          ``"mvr"`` (needs torch)                     HMM
    ``minlp``                ``"pyomo_mmap_minlp"`` (marginal MAP only,  MN, BN, DBN, HMM
                             linear constraints)
    ======================== =========================================== =======================

    Parameters
    ----------
    pgm : Graphical model to solve.
        A CONIN model or constrained model.  Convert a pgmpy model with
        :func:`conin.util.pgmpy.convert_pgmpy_to_conin` first.
    method : string
        The string name of the inference method.
    variables : list, optional
        The query variables of a marginal MAP query (``None`` or empty: a
        full MAP query).  Only ``variable_elimination`` and ``minlp`` support
        them; the other methods raise ``NotImplementedError``, and so does
        ``minlp`` without them.  Those of a dynamic
        Bayesian network are ``(variable, time)``, and those of a hidden
        Markov model the hidden nodes ``("H", time)``.
    evidence : dict or list, optional
        Observed variable assignments. For static models, a dictionary of
        ``{variable: state}``. For dynamic Bayesian networks, a dictionary
        keyed by ``(variable, time)``. For hidden Markov models, the
        observations (required): a list or tuple, or a dictionary keyed by
        the times ``0..T-1`` (the hidden states are then returned keyed by
        time index); ``mvr_viterbi`` also accepts a sparse ``{time: label}``
        dictionary.
    start : int, optional
        Initial time index for dynamic models (ignored by static models).
        Only ``0`` is supported: any other value raises
        ``InvalidInputError``.
    stop : int, optional
        Final time index for dynamic models (ignored by static models).
        For DBNs it defaults to the latest time in ``evidence`` and
        ``variables``, and at least ``1``.  For HMMs, every method infers over
        ``start..stop`` and ignores the observations after ``stop``, which
        defaults to the last observation (a later ``stop`` raises
        ``InvalidInputError``).  With sparse ``{time: label}`` observations,
        ``mvr_viterbi`` infers over ``0..stop``, where ``stop`` defaults to
        the last observed time and may be after it.
    options : conin.options.Options, optional
        The method options as one object (see below); not with keywords.
    **option_keywords
        The method options (``solver="glpk"``, ...), listed per method with
        when each applies in the "Method options" section of the inference
        API docs (:mod:`conin.options`).  An unknown option raises
        ``TypeError``; an option that does not apply to this query (e.g.
        ``solution_with_evidence`` on an HMM, whose solutions hold only the
        hidden states) raises ``InvalidInputError``.  ``ip_formulation``
        (``"markov_network"``, the default, ``"strictly_feasible"`` or
        ``"network_flow"``) selects the integer program; ``"strictly_feasible"``
        keeps the factor configurations of probability zero, at a large
        penalty, so that it is feasible whenever the constraints and evidence
        are, and tells ``"infeasible"`` from ``"zero_probability"``.

        Two options say what the query prints (both ``False`` by default):
        ``solver_output=True`` shows the log of the outside solver that CONIN
        calls (the MIP solver for ``integer_program``, the MINLP solver for
        ``minlp``, toulbar2 for ``toulbar2``), as that solver writes it; ``progress=True`` prints
        CONIN's own steps, one line each with the seconds since the query
        started: building the model and its size, solving, the termination
        condition, and for ``a_star`` the search state every 100 iterations.
        ``progress`` is taken by every method except ``viterbi`` and
        ``mvr_viterbi``, which print nothing.

    Returns
    -------
    MapQueryResults
        The same for every method (see :mod:`conin.algorithms.map.results`):
        ``solution`` (the best solution), ``solutions`` (a tuple, best first),
        ``status`` (``"ok"``, ``"warning"``, ``"aborted"`` or ``"error"``),
        ``termination_condition`` (``"optimal"`` or why the query stopped),
        ``termination_message`` (the details, for a person) and
        ``solve_time``.  If the evidence or the constraints exclude every
        assignment (or leave only assignments of probability zero),
        ``solution`` is ``None``, ``solutions`` is empty and
        ``termination_condition`` is ``"infeasible"``,
        ``"zero_probability"`` or ``"infeasible_or_zero_probability"``
        (:func:`~conin.algorithms.map.results.has_no_solution`), for
        every method.
        Each solution has ``states`` (``{node: state}``; for an HMM, the hidden states as a
        list, or a dict keyed by time step if the evidence was a dict or
        ``variables`` are given),
        ``log_potential`` (:func:`conin.algorithms.scoring.log_potential` of the
        assignment and the evidence on the model without its constraints;
        for a marginal MAP query, the log of the maximized marginal, which sums
        over the assignments that satisfy the constraints) and ``solver_objective`` (the
        integer program's, MINLP's or toulbar2's objective value, in the
        backend's scale; ``None`` for the other methods).  ``mvr_viterbi`` solutions
        also have ``augmented`` (the decoded augmented path).

    Raises
    ------
    InvalidInputError
        For an unknown ``method``, an invalid option value or an option that
        does not apply to the query, if ``method`` does
        not support the model type or its constraint family (no such
        representation is registered), if the evidence of an HMM is not a
        list, tuple or dict keyed by ``0..T-1``, if ``start`` is not ``0``
        for a DBN or HMM, or if ``stop`` is past the last observation.
    TypeError
        If ``pgm`` is not a supported model type, or for an option that the
        method does not take.
    conin.options.OptionsBugError
        If CONIN's code and its option table disagree (a bug in CONIN).
    NotImplementedError
        For a marginal MAP query (``variables``) with a method other than
        ``variable_elimination`` and ``minlp``, for a full MAP query with
        ``minlp``, or for ``minlp`` with constraints that are not linear in the
        variables' indicators.
    RuntimeError
        If no MIP solver is available for ``integer_program``, or the solver
        of ``minlp`` is not available.
    ImportError
        If the method's backend is not installed (pytoulbar2 for
        ``toulbar2``, torch for ``mvr_viterbi``).

    Examples
    --------
    Static model (Markov network):

    >>> import conin.examples.markov_network
    >>> from conin import map_query
    >>> example = conin.examples.markov_network.abc_mn()
    >>> results = map_query(example, method="integer_program", solver="glpk")  # doctest: +SKIP

    Dynamic model (Hidden Markov model):

    >>> import conin.examples.hidden_markov_model
    >>> from conin import map_query
    >>> pgm = conin.examples.hidden_markov_model.sticky_hmm()
    >>> results = map_query(pgm, method="integer_program", evidence=["o0", "o1"], solver="glpk")  # doctest: +SKIP
    """
    kwds: dict[str, Any] = dict(
        method=method,
        evidence=evidence,
        start=start,
        stop=stop,
        options=options,
        **option_keywords,
    )
    if variables:
        return mmap_query(pgm, variables=variables, **kwds)
    return fmap_query(pgm, **kwds)
