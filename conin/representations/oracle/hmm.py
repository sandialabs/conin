"""The ``"oracle"`` representation of a constrained HMM.

It replaces ``Oracle_CHMM``: the feasibility checks used by A*
(:func:`conin.algorithms.inference.oracle.a_star`) and by rejection sampling
(:func:`conin.algorithms.sampling.oracle.rejection_sample_hidden`), on sequences of
internal hidden-state indices.
"""

from collections.abc import Sequence
from typing import Any, cast

from conin.constraints.oracle import OracleConstraint, oracle_accepts
from conin.constraints.smoek import create_oracle_constraints_from_smoek
from conin.constraints.smoek.add_constraints_oracle import StateSpace
from conin.graphical_models import HiddenMarkovModel
from conin.representations.base import (
    ConstrainedModel,
    Representation,
    register_representation,
)
from conin.representations.matvec import MatVecHMMRepresentation
from conin.util.constraint_data import hmm_time_fields, merge_constraint_data


class OracleHMMRepresentation(Representation):
    """Oracle view of a constrained HMM: feasibility checks on internal indices.

    The oracle constraints are written against dicts of external labels keyed
    by time (``{0: "h0", 1: "h1", ...}``); this representation translates the
    internal-index sequences of the search and sampling code to that form.

    Attributes
    ----------
    model : HiddenMarkovModel
        The wrapped HMM.
    hmm : MatVecHMMRepresentation
        The HMM parameters as arrays (built from ``model``, as
        ``representation("matvec")`` of the bare HMM), used by A* and sampling.
    constraints : tuple of OracleConstraint or SmoekConstraint
        The constraints of the constrained model (not copied or wrapped).
    data : object or None
        The constrained model's application data.

    Notes
    -----
    Nothing here changes after the build, apart from the cache of compiled
    smoek predicates below, so one representation can serve several searches
    or samples.  A predicate ``func(states, data)`` gets
    a copy of the application data with ``T = list(range(T))`` set
    (``Munch(T=...)`` if there is none) for a sequence of length
    ``T``, as in :func:`conin.algorithms.feasibility.is_feasible`.

    ``"smoek"`` constraints are compiled into one predicate on the hidden
    nodes ``("H", t)`` (with
    :func:`~conin.constraints.smoek.create_oracle_constraints_from_smoek`,
    as for variable elimination) the first time a sequence of length ``T``
    is checked, and the predicate is kept for that length.  They have no
    partial check, so A* only rejects a sequence that violates them once it
    is complete.  Constraints on the observed nodes ``("E", t)`` raise
    ``NotImplementedError``, since the checks only see hidden states.
    """

    kind = "oracle"

    def __init__(self, cmodel: ConstrainedModel) -> None:
        self.model: HiddenMarkovModel = cmodel.model
        self.hmm = MatVecHMMRepresentation(self.model)
        self.constraints = cmodel.constraints
        self.data = cmodel.data
        # The constraints of the family "oracle" are OracleConstraints.
        self._oracles = cast(
            tuple[OracleConstraint, ...],
            tuple(c for c in self.constraints if type(c).family == "oracle"),
        )
        self._smoek: tuple[Any, ...] = tuple(
            c for c in self.constraints if type(c).family == "smoek"
        )
        # T -> the compiled smoek predicate for sequences of length T.
        self._smoek_by_length: dict[int, Any] = {}

    def _data(self, T: int) -> Any:
        return merge_constraint_data(
            self.data, hmm_time_fields(0, T - 1, self.hmm.hidden_to_internal)
        )

    def _smoek_predicate(self, T: int, data: Any) -> Any:
        if T not in self._smoek_by_length:
            (predicate,) = create_oracle_constraints_from_smoek(
                pgm=StateSpace.of_hmm(self.hmm, T), constraints=self._smoek, data=data
            )
            # The compiled predicate has a list of nodes (not a function).
            nodes = cast(list[Any], predicate.nodes)
            observed = [node for node in nodes if node[0] == "E"]
            if observed:
                raise NotImplementedError(
                    "The smoek constraints refer to the observed nodes "
                    f'{observed}, which the "oracle" representation (A*, '
                    "rejection sampling) does not support; use "
                    'map_query(method="integer_program"), "toulbar2" or '
                    '"variable_elimination"'
                )
            self._smoek_by_length[T] = predicate
        return self._smoek_by_length[T]

    def _external(self, seq: Sequence[int]) -> dict[int, Any]:
        h2e = self.hmm.hidden_states
        return {t: h2e[h] for t, h in enumerate(seq)}

    def is_feasible(self, seq: Sequence[int]) -> bool:
        """Check a full sequence of internal hidden-state indices.

        Parameters
        ----------
        seq : list or tuple of int

        Returns
        -------
        bool
            ``True`` if every constraint's predicate accepts the sequence.
        """
        if not self.constraints:
            return True
        states = self._external(seq)
        data = self._data(len(seq))
        if not all(oracle_accepts(c, states, data) for c in self._oracles):
            return False
        if not self._smoek:
            return True
        predicate = self._smoek_predicate(len(seq), data)
        return bool(predicate({("H", t): h for t, h in states.items()}, data))

    def partial_is_feasible(self, *, T: int, seq: Sequence[int]) -> bool:
        """Check whether a prefix of internal indices may still be completed.

        Parameters
        ----------
        T : int
            Length of the full sequence.
        seq : list or tuple of int
            The prefix.

        Returns
        -------
        bool
            ``True`` if every oracle constraint's ``partial_func(T, states)``
            accepts the prefix (smoek constraints accept every prefix).
        """
        if not self._oracles:
            return True
        states = self._external(seq)
        return all(c.partial_func(T, states) for c in self._oracles)


@register_representation(
    "oracle", HiddenMarkovModel, families=(None, "oracle", "smoek")
)
def build_oracle_hmm_representation(
    cmodel: ConstrainedModel,
) -> OracleHMMRepresentation:
    return OracleHMMRepresentation(cmodel)
