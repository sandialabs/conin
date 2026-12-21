"""The ``"pyomo_strictly_feasible"`` representation of a (constrained) HMM (``ip_formulation="strictly_feasible"``)."""

from conin.graphical_models import HiddenMarkovModel, create_dbn_from_hmm
from conin.representations.base import ConstrainedModel, register_representation
from conin.representations.matvec import MatVecHMMRepresentation
from conin.representations.unrolled import (
    ObservationsEvidenceMixin,
    UnrolledHMMMixin,
    hmm_time_range,
)

from .common import PyomoStrictlyFeasibleFactorRepresentation
from .dbn import build_pyomo_strictly_feasible_dbn_representation


class PyomoStrictlyFeasibleHMMRepresentation(
    ObservationsEvidenceMixin,
    UnrolledHMMMixin,
    PyomoStrictlyFeasibleFactorRepresentation,
):
    """Strictly feasible factor-repn IP of a constrained HMM unrolled (as a DBN) over ``start..stop``.

    Structure params: ``start`` and ``stop``.  The hidden nodes are
    ``("H", t)`` and the observed nodes ``("E", t)``; the evidence of
    ``create_model`` is keyed by ``("E", t)``, or is the list of observations
    (:class:`~conin.representations.unrolled.ObservationsEvidenceMixin`).
    Constraint functions see
    ``data = Munch(start, stop, variables, evidence,
    T, hmm=Munch(hidden_to_internal))``.  ``pgm`` is the HMM's DBN.
    """


@register_representation(
    "pyomo_strictly_feasible",
    HiddenMarkovModel,
    families=(None, "pyomo", "smoek"),
)
def _build(
    cmodel: ConstrainedModel, *, start: int = 0, stop: int | None = None
) -> PyomoStrictlyFeasibleFactorRepresentation:
    start, stop = hmm_time_range(start, stop)
    hmm = cmodel.model
    dbn = create_dbn_from_hmm(hmm=hmm)
    return build_pyomo_strictly_feasible_dbn_representation(
        dbn,
        cmodel.constraints,
        start=start,
        stop=stop,
        cls=PyomoStrictlyFeasibleHMMRepresentation,
        pgm=dbn,
        hidden_to_internal=MatVecHMMRepresentation(hmm).hidden_to_internal,
        data=cmodel.data,
    )
