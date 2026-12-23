from typing import Any, cast

import math
import time

import munch

from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel
from conin.exceptions import InvalidInputError
from conin.algorithms.learning.results import LearningResults
from conin.algorithms.learning.unconstrained.supervised import supervised_learning
from conin.algorithms.results import TerminationCondition
from conin.algorithms.sampling.oracle.rejection_hmm import _rejection_sample_posterior
from conin.util import as_rng
from conin.util.progress import Progress
from conin.algorithms.scoring import log_probability

nan = float("nan")


def _mcem(
    model: HiddenMarkovModel | ConstrainedGraphicalModel,
    observations: list[Any],
    o: Any,
    progress: Progress,
) -> LearningResults:
    """Monte Carlo EM for an HMM with oracle constraints.

    Each iteration samples ``samples_per_iteration`` feasible hidden sequences
    from their posterior given the observations under the current model
    (forward filtering, backward sampling, and rejection of the sequences
    that violate the constraints), scores each one with the current HMM, and
    re-estimates the HMM from them with
    :func:`~conin.algorithms.learning.supervised_learning`.  The next
    iteration samples from the re-estimated HMM, with the same constraints.

    ``history`` holds, for each iteration, the average
    ``log P(observed, hidden)`` of its samples under the HMM they were
    sampled from (the model before that iteration's update), so
    ``history[-1]`` does not score the returned model.  The options are those
    of :class:`conin.options.MCEMLearnOptions`.

    Raises ``InvalidInputError`` unless there is exactly one, non-empty,
    sequence, and ``RuntimeError`` if the rejection sampling gives up.
    """
    if len(observations) != 1:
        raise InvalidInputError(
            f"learn(method='mcem') takes exactly one observed sequence "
            f"(got {len(observations)})"
        )
    observed = list(observations[0])
    if len(observed) == 0:
        raise InvalidInputError("No observed states")
    samples_per_iteration = o.samples_per_iteration
    max_iterations = o.max_iterations
    convergence_tolerance = o.tolerance
    smoothing = dict(
        start_tolerance=o.start_tolerance,
        transition_tolerance=o.transition_tolerance,
        emission_tolerance=o.emission_tolerance,
    )

    # The re-estimated model is kept locally (a ConstrainedGraphicalModel is
    # immutable) and is not written back to ``app``.
    cmodel = ConstrainedGraphicalModel.ensure(model, HiddenMarkovModel)
    # ensure() checked that the model is an HMM.
    hmm = cast(HiddenMarkovModel, cmodel.model)
    hidden_states = list(hmm.hidden_states)
    observable_states = list(hmm.observable_states)
    rng = as_rng(o.rng)

    start_time = time.perf_counter()
    history: list[float] = []
    converged = False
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
        history.append(log_prob)
        progress(f"Iteration {iteration}: samples' log-probability {log_prob:.10g}")

        # Maximization step
        hmm = supervised_learning(
            simulations=simulations,
            hidden_states=hidden_states,
            observable_states=observable_states,
            **smoothing,
        )
        cmodel = cmodel.with_model(hmm)
        iteration += 1

        # Stop when the average log-probability of the samples changes by less
        # than convergence_tolerance.  It is a Monte Carlo estimate, so it need
        # not increase monotonically.
        if (
            not math.isnan(prev_log_prob)
            and abs(log_prob - prev_log_prob) < convergence_tolerance
        ):
            converged = True
            break
        prev_log_prob = log_prob

    if converged:
        tc = TerminationCondition.converged
        message = (
            f"MCEM converged after {iteration} iterations: the samples' average "
            f"log-probability changed by {abs(history[-1] - history[-2]):.3e} < "
            f"tolerance={convergence_tolerance}."
        )
    elif convergence_tolerance <= 0 or max_iterations == 0:
        tc = TerminationCondition.fixed_iterations
        message = f"MCEM ran the max_iterations={max_iterations} iterations."
    else:
        tc = TerminationCondition.max_iterations
        message = (
            f"MCEM stopped at max_iterations={max_iterations} without reaching "
            f"tolerance={convergence_tolerance}."
        )
    return LearningResults(
        model=cmodel.model,
        history=history,
        iterations=iteration,
        termination_condition=tc,
        termination_message=message,
        solve_time=time.perf_counter() - start_time,
    )
