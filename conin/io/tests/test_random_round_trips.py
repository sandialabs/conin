"""Save and load random models: UAI for MNs and BNs, JSON for HMMs.

The fixed sample files miss cases such as single-state nodes, zero
probabilities and unusual labels.  The models come from the random cases of
the cross-method tests (``conin/algorithms/tests/random_models.py``),
including their degenerate ``tiny`` variants.  ``CONIN_RANDOM_CASES`` sets
the number of seeds (default 10).
"""

import itertools
import math
import os

import numpy as np
import pytest

from conin.algorithms.scoring import log_potential
from conin.algorithms.tests import random_models as rm
from conin.graphical_models import HiddenMarkovModel
from conin.io import load_json, load_model, save_json, save_model

NUM_CASES = int(os.environ.get("CONIN_RANDOM_CASES", "10"))
SEEDS = [
    pytest.param(
        i, tiny, zeros, id=f"{i}{'-tiny' if tiny else ''}{'-zeros' if zeros else ''}"
    )
    for i in range(NUM_CASES)
    for tiny in (False, True)
    for zeros in (False, True)
]


@pytest.mark.parametrize(
    "make", [rm.random_mn_case, rm.random_bn_case], ids=["mn", "bn"]
)
@pytest.mark.parametrize("i, tiny, zeros", SEEDS)
def test_uai_round_trip(make, i, tiny, zeros, tmp_path):
    model = make(np.random.default_rng(i), zeros=zeros, tiny=tiny)
    filename = str(tmp_path / "model.uai")
    save_model(model, filename)
    loaded = load_model(filename)
    assert type(loaded) is type(model)
    # UAI keeps the order of the variables and of their states, not their
    # names: var<k> is model.nodes[k], and states are numbered.
    names = dict(zip(model.nodes, loaded.nodes))
    assert [len(loaded.states[names[n]]) for n in model.nodes] == [
        len(model.states[n]) for n in model.nodes
    ]
    for values in itertools.product(*(model.states[n] for n in model.nodes)):
        x = dict(zip(model.nodes, values))
        renamed = {
            names[n]: loaded.states[names[n]][model.states[n].index(v)]
            for n, v in x.items()
        }
        expected = log_potential(model, x)
        got = log_potential(loaded, renamed)
        if expected == -math.inf:
            assert got == -math.inf, x
        else:
            assert got == pytest.approx(expected, rel=1e-9, abs=1e-9), x


# Labels that the JSON format must keep, with their types.  A model's
# hidden (or observable) states are all of one type: HiddenMarkovModel
# sorts them.
LABELS = {
    "str": ["", " ", "x y", 'q"uote', "back\\slash", "ünï", "\n", "0", "null"],
    "int": [0, -3, 7, 10**20, 1],
    "float": [0.5, -2.25, 1e-300, 3.0, 1e300],
    "bool": [True, False],
}


def _labels(rng, n):
    kinds = [k for k, pool in LABELS.items() if len(pool) >= n]
    pool = LABELS[kinds[int(rng.integers(len(kinds)))]]
    return [pool[k] for k in rng.choice(len(pool), size=n, replace=False)]


def _relabelled(rng, hmm):
    hidden = dict(zip(hmm.hidden_states, _labels(rng, len(hmm.hidden_states))))
    observable = dict(
        zip(hmm.observable_states, _labels(rng, len(hmm.observable_states)))
    )
    return HiddenMarkovModel(
        start_probs={hidden[h]: p for h, p in hmm.start_probs.items()},
        transition_probs={
            (hidden[a], hidden[b]): p for (a, b), p in hmm.transition_probs.items()
        },
        emission_probs={
            (hidden[h], observable[o]): p for (h, o), p in hmm.emission_probs.items()
        },
    )


def _typed_states(hmm):
    return [(type(s), s) for s in [*hmm.hidden_states, *hmm.observable_states]]


@pytest.mark.parametrize("relabel", [False, True], ids=["plain", "labels"])
@pytest.mark.parametrize("i, tiny, zeros", SEEDS)
def test_json_round_trip(relabel, i, tiny, zeros, tmp_path):
    rng = np.random.default_rng(i)
    hmm = rm.random_hmm_case(rng, zeros=zeros, tiny=tiny)
    if relabel:
        hmm = _relabelled(rng, hmm)
    filename = tmp_path / "hmm.json"
    save_model(hmm, str(filename))
    for loaded in [load_model(str(filename)), load_json(string=save_json(hmm))]:
        assert loaded == hmm
        # == doesn't notice True coming back as 1, or 3.0 as 3.
        assert _typed_states(loaded) == _typed_states(hmm)
