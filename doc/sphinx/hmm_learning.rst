Hidden Markov Model Learning
============================

CONIN learns HMM parameters in two ways: ``supervised_learning`` estimates
them from labeled sequences (hidden and observed states), and ``learn`` fits
them to observed sequences alone by EM, under the model's constraints (see
`Learning from Observations`_).

Simulation Format
-----------------

Learning helpers use a list of simulation records. Each record has aligned
``hidden`` and ``observed`` sequences, plus an ``index`` field. The
``convert_to_simulations`` helper creates this format from parallel lists.

.. testcode::

   from conin.algorithms import learning

   hidden = [["h0", "h0", "h1"], ["h1", "h1", "h1", "h0"]]
   observed = [["o0", "o0", "o0"], ["o1", "o1", "o1", "o1"]]

   simulations = learning.convert_to_simulations(
       hidden_list=hidden,
       observed_list=observed,
   )

   assert simulations[0].hidden == ["h0", "h0", "h1"]
   assert simulations[0].observed == ["o0", "o0", "o0"]
   assert simulations[0].index == 0

Supervised Learning
-------------------

``supervised_learning`` estimates start, transition, and emission probabilities
from simulations where both hidden and observed states are known.

.. testcode::

   from conin.algorithms import learning

   hidden_states = ["h0", "h1"]
   observable_states = ["o0", "o1"]
   hidden = [["h0", "h0", "h1"], ["h1", "h1", "h1", "h0"]]
   observed = [["o0", "o0", "o0"], ["o1", "o1", "o1", "o1"]]

   simulations = learning.convert_to_simulations(
       hidden_list=hidden,
       observed_list=observed,
   )
   hmm = learning.supervised_learning(
       simulations=simulations,
       hidden_states=hidden_states,
       observable_states=observable_states,
       start_tolerance=0,
       transition_tolerance=0,
       emission_tolerance=0,
   )

   start_probs = hmm.start_probs
   transition_probs = hmm.transition_probs
   emission_probs = hmm.emission_probs

   assert start_probs["h0"] == 0.5
   assert transition_probs["h0", "h1"] == 0.5
   assert emission_probs["h1", "o1"] == 0.75

By default, the learner uses small tolerances for start, transition, and
emission estimates. These tolerances keep unobserved events from receiving exact
zero probability. You can set tolerances to ``0`` when you want raw empirical
frequencies.

Unobserved States and Priors
----------------------------

The ``hidden_states`` and ``observable_states`` arguments define the full state
spaces, not just states present in the training data. If a hidden state has no
observed outgoing transitions or emissions, ``supervised_learning`` uses uniform
probabilities unless a prior dictionary is supplied. A prior replaces the whole
row of every such state, and the entries it does not list are 0, so it must
give each of these rows probabilities that sum to 1 (here ``h1`` is never
left and ``h2`` is never visited); otherwise the ``HiddenMarkovModel``
constructor raises ``InvalidInputError``.

.. testcode::

   from conin.algorithms import learning

   simulations = learning.convert_to_simulations(
       hidden_list=[["h0", "h1"]],
       observed_list=[["o0", "o1"]],
   )
   hmm = learning.supervised_learning(
       simulations=simulations,
       hidden_states=["h0", "h1", "h2"],
       observable_states=["o0", "o1", "o2"],
       start_tolerance=0,
       transition_tolerance=0,
       emission_tolerance=0,
       transition_prior={("h1", "h1"): 1.0, ("h2", "h2"): 1.0},
       emission_prior={("h2", "o2"): 1.0},
   )

   assert hmm.transition_probs["h1", "h1"] == 1.0
   assert hmm.transition_probs["h2", "h2"] == 1.0
   assert hmm.emission_probs["h2", "o2"] == 1.0

Unknown Hidden States
---------------------

``add_unknowns`` replaces hidden-state values that occur at most ``num`` times
with a token. This is useful for collapsing rare labels before fitting a model.

.. testcode::

   from conin.algorithms import learning

   hidden = [[0, 0, 1], [2], [0, 1, 3], [4]]
   collapsed = learning.add_unknowns(hidden, num=1)

   assert collapsed == [
       [0, 0, 1],
       ["__UNKNOWN__"],
       [0, 1, "__UNKNOWN__"],
       ["__UNKNOWN__"],
   ]

``add_unknowns`` mutates the nested lists it receives. Pass copies if you need
to preserve the original sequences.

Learning from Observations
--------------------------

``learn(model, observations, method=...)`` fits an HMM to observed sequences
by EM, starting from ``model`` (a ``ConstrainedGraphicalModel`` of an HMM, or
a bare HMM), which is not changed. The methods differ in their objective and
in the constraints they take:

- ``"mvr_baum_welch"`` maximizes ``sum_i log P(y_i, C)``, where ``C`` is the
  event that the constraints hold (MVR constraints; needs torch);
- ``"mvr_generalized_em"`` maximizes ``sum_i log P(y_i | C)`` (MVR
  constraints; needs torch);
- ``"mcem"`` is Monte Carlo EM with oracle constraints, on one observed
  sequence: each iteration samples feasible hidden sequences from their
  posterior (by rejection) and refits the HMM from them with
  ``supervised_learning``. It is more experimental.

Every method takes ``max_iterations``, ``tolerance`` and ``progress``; the
other options are listed per method in :ref:`learning-options`. ``learn``
returns a :class:`~conin.algorithms.learning.results.LearningResults`:
``results.model`` is the learned HMM with the constraints of ``model``, so it
can be passed to ``map_query`` as it is, ``results.history`` is the objective
of each iteration, and ``results.termination_condition`` says whether it
converged (``"converged"``) or ran out of iterations (``"max_iterations"``).

.. testcode::

   import conin.examples.hidden_markov_model as examples
   from conin import learn, map_query

   # A sticky HMM whose hidden state h0 occurs a fixed number of times.
   cmodel = examples.sticky_h0_count_hmm()
   observed = ["o0"] * 11
   results = learn(cmodel, [observed], method="mcem", rng=0)

   assert results.status == "ok"
   assert results.model.constraints == cmodel.constraints
   solution = map_query(results.model, method="a_star", evidence=observed)

Reference
---------

.. autofunction:: conin.algorithms.learning.convert_to_simulations

.. autofunction:: conin.algorithms.learning.supervised_learning

.. autofunction:: conin.algorithms.learning.add_unknowns

.. autofunction:: conin.algorithms.learning.learn
