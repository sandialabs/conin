from collections.abc import Sequence
from typing import Any

import munch
import math

from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel
from conin.exceptions import InvalidInputError
from conin.algorithms.learning.unconstrained.supervised import supervised_learning
from conin.algorithms.sampling.oracle.rejection_hmm import _rejection_sample_posterior
from conin.util import as_rng
from conin.util.misc import RngLike
from conin.algorithms.scoring import log_probability

nan = float("nan")


def mcem(
    # Monte Carlo EM
    #
    # Replace the expectation in the computation of Q(theta | theta_k) with Monte Carlo
    # integration.
    *,
    app: HiddenMarkovModel | ConstrainedGraphicalModel,
    observed: list[Any],
    hidden_states: Sequence[Any],
    observable_states: Sequence[Any],
    samples_per_iteration: int | None = None,
    max_iterations: int | None = None,
    convergence_tolerance: float | None = None,
    start_tolerance: float | None = None,
    transition_tolerance: float | None = None,
    emission_tolerance: float | None = None,
    rng: RngLike = None,
) -> float:
    """Monte Carlo EM for an HMM with oracle constraints.

    Each iteration samples ``samples_per_iteration`` feasible hidden sequences
    from their posterior given ``observed`` under the current model (forward
    filtering, backward sampling, and rejection of the sequences that
    violate the constraints), scores each one with the current HMM, and
    re-estimates the HMM from them with
    :func:`~conin.algorithms.learning.supervised_learning`.  The next iteration samples
    from the re-estimated HMM (``app.with_model(new_hmm)``), with the same
    constraints and data.

    Parameters
    ----------
    app : HiddenMarkovModel or ConstrainedGraphicalModel (of an HMM)
        The starting model; a bare HMM is sampled without constraints.  It is
        not changed.
    observed : list
        Observed labels.
    hidden_states, observable_states : list
        Passed to ``supervised_learning``.
    samples_per_iteration, max_iterations, convergence_tolerance : optional
        Defaults 10, 100 and 1e-4.  The iterations stop after
        ``max_iterations``, or earlier when the average log-probability of the
        samples changes by less than ``convergence_tolerance`` from one
        iteration to the next.
    start_tolerance, transition_tolerance, emission_tolerance : float, optional
        Passed to ``supervised_learning`` (default 1e-4).
    rng : None, int or numpy.random.Generator, optional
        The random generator of the sampling, or a seed for a new one (see
        :func:`conin.util.as_rng`).

    Returns
    -------
    float
        The average ``log P(observed, hidden)`` of the last iteration's
        samples, under the HMM they were sampled from.

    Raises
    ------
    InvalidInputError
        If an input is empty, an observation is not an observable state, or
        the observations have probability zero under the starting HMM.
    RuntimeError
        If the rejection sampling gives up (the constraints reject every
        sample).
    """
    if len(observed) == 0:
        raise InvalidInputError("No observed states")
    if hidden_states is None or len(hidden_states) == 0:
        raise InvalidInputError("No hidden states specified")
    if observable_states is None or len(observable_states) == 0:
        raise InvalidInputError("No observable states specified")
    if samples_per_iteration is None:
        samples_per_iteration = 10
    if max_iterations is None:
        max_iterations = 100
    if convergence_tolerance is None:
        convergence_tolerance = 1e-4
    if start_tolerance is None:
        start_tolerance = 1e-4
    if transition_tolerance is None:
        transition_tolerance = 1e-4
    if emission_tolerance is None:
        emission_tolerance = 1e-4

    # The re-estimated model is kept locally (a ConstrainedGraphicalModel is
    # immutable) and is not written back to ``app``.
    cmodel = ConstrainedGraphicalModel.ensure(app, HiddenMarkovModel)
    rng = as_rng(rng)

    prev_log_prob = nan
    iteration = 0
    while iteration < max_iterations:
        # Expectation step
        # Sample feasible hidden states
        simulations = []
        log_prob = 0.0
        for _ in range(samples_per_iteration):
            feasible_hidden = _rejection_sample_posterior(cmodel, observed, rng=rng)
            log_prob = log_prob + log_probability(
                cmodel.model, feasible_hidden, observed=observed
            )
            simulations.append(munch.Munch(observed=observed, hidden=feasible_hidden))

        log_prob /= samples_per_iteration

        # Maximization step
        hmm = supervised_learning(
            simulations=simulations,
            hidden_states=hidden_states,
            observable_states=observable_states,
            start_tolerance=start_tolerance,
            transition_tolerance=transition_tolerance,
            emission_tolerance=emission_tolerance,
        )
        cmodel = cmodel.with_model(hmm)

        # Stop when the average log-probability of the samples changes by less
        # than convergence_tolerance.  It is a Monte Carlo estimate, so it need
        # not increase monotonically.
        if (
            not math.isnan(prev_log_prob)
            and abs(log_prob - prev_log_prob) < convergence_tolerance
        ):
            break
        prev_log_prob = log_prob

        iteration += 1

    return log_prob
