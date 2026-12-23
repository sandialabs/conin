"""The keyword options of the MVR queries are validated (``conin.options.validated``)."""

import pytest

from conin.constrained_models import ConstrainedGraphicalModel
from conin.constraints.mvr.tests.mvr_builders import make_reach_mvr
from conin.exceptions import InvalidInputError
from conin.graphical_models import random_hmm

# importorskip only catches ImportError; a broken torch install raises OSError.
try:
    import torch
except (ImportError, OSError) as exc:
    pytest.skip(f"torch not available: {exc}", allow_module_level=True)

from conin.algorithms.other_queries.mvr import (  # noqa: E402
    mvr_satisfaction_probability,
    mvr_satisfaction_time,
)
from conin.algorithms.sampling.mvr import mvr_sample, mvr_stopped_sample  # noqa: E402

OBSERVED = ["o0", "o1", "o1", "o0", "o1"]


@pytest.fixture
def model():
    hmm = random_hmm(
        hidden_states=["A", "B", "C"], observable_states=["o0", "o1"], rng=7
    )
    return ConstrainedGraphicalModel(
        hmm, [make_reach_mvr(hidden_states=hmm.hidden_states, target_state="B")]
    )


QUERIES = {
    "mvr_sample": (mvr_sample, {}),
    "mvr_stopped_sample": (mvr_stopped_sample, {"target": 0}),
    "mvr_satisfaction_probability": (mvr_satisfaction_probability, {}),
    "mvr_satisfaction_time": (mvr_satisfaction_time, {}),
}


@pytest.mark.parametrize("name", QUERIES)
@pytest.mark.parametrize(
    "option, value",
    [
        ("dtype", "float64"),
        ("device", 0),
        ("time_horizon", 5.0),
    ],
)
def test_wrong_option_types_raise(model, name, option, value):
    query, required = QUERIES[name]
    with pytest.raises(
        InvalidInputError, match=f"Invalid options for {name}: {option}="
    ):
        query(model, OBSERVED, **required, **{option: value})


@pytest.mark.parametrize(
    "name, option, value",
    [
        ("mvr_sample", "generator", 1),
        ("mvr_sample", "return_indices", 1),
        ("mvr_sample", "return_augmented", "yes"),
        ("mvr_stopped_sample", "generator", 1),
        ("mvr_stopped_sample", "return_times", 1),
        ("mvr_satisfaction_probability", "return_log_weights", 1),
        ("mvr_satisfaction_time", "return_log_weights", 1),
    ],
)
def test_wrong_flag_or_generator_types_raise(model, name, option, value):
    query, required = QUERIES[name]
    with pytest.raises(
        InvalidInputError, match=f"Invalid options for {name}: {option}="
    ):
        query(model, OBSERVED, **required, **{option: value})


@pytest.mark.parametrize("name", QUERIES)
def test_unknown_options_raise_type_error(model, name):
    query, required = QUERIES[name]
    with pytest.raises(TypeError, match=f"Unexpected options for {name}: bogus"):
        query(model, OBSERVED, **required, bogus=1)


@pytest.mark.parametrize("name", QUERIES)
def test_valid_options_run(model, name):
    query, required = QUERIES[name]
    query(
        model,
        OBSERVED,
        **required,
        dtype=torch.float32,
        device=torch.device("cpu"),
        time_horizon=5,
    )
