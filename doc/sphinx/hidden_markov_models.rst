Creating a Hidden Markov Model
==============================

This page describes how to create a ``HiddenMarkovModel`` instance and how to
create constrained hidden Markov models.

Hidden Markov models
--------------------

The ``sticky_hmm`` example is a compact starting point. It defines start,
transition, and emission probabilities and then passes them to the
``HiddenMarkovModel`` constructor.

.. testcode::

   from conin import HiddenMarkovModel

   start_probs = {"h0": 0.4, "h1": 0.6}
   transition_probs = {
       ("h0", "h0"): 0.9,
       ("h0", "h1"): 0.1,
       ("h1", "h0"): 0.2,
       ("h1", "h1"): 0.8,
   }
   emission_probs = {
       ("h0", "o0"): 0.7,
       ("h0", "o1"): 0.3,
       ("h1", "o0"): 0.4,
       ("h1", "o1"): 0.6,
   }

   hmm = HiddenMarkovModel(
       start_probs=start_probs,
       transition_probs=transition_probs,
       emission_probs=emission_probs,
   )

The hidden and observable state labels are available from
``hmm.hidden_states`` and ``hmm.observable_states``, and the probabilities from
``hmm.start_probs``, ``hmm.transition_probs`` and ``hmm.emission_probs`` (the
constructor's format, with every entry, zeros included). All of them are
read-only, and the model is immutable; two models with the same states and
probabilities are equal.

The state lists are the model's state order. By default it is the sorted
labels: the hidden states of ``transition_probs`` and the observable states of
``emission_probs``. Pass ``hidden_states=`` and ``observable_states=`` to choose
the order, or to declare an observable state that is never emitted:

.. testcode::

   ordered = HiddenMarkovModel(
       start_probs=start_probs,
       transition_probs=transition_probs,
       emission_probs=emission_probs,
       hidden_states=["h1", "h0"],
       observable_states=["o0", "o1", "o2"],
   )
   assert ordered.hidden_states == ["h1", "h0"]
   assert ordered.emission_probs[("h0", "o2")] == 0

The model itself holds only label-keyed tables. The parameters as arrays on state indices are in
the ``"matvec"`` representation, which is the one place that converts
between labels and indices: ``repn.hidden_states[i]`` is the label of hidden
index ``i`` and ``repn.hidden_to_internal[h]`` the index of label ``h`` (and
likewise for the observable states):

.. code-block:: python

   repn = hmm.representation("matvec")
   repn.transition_mat[repn.hidden_to_internal["h0"]]  # a read-only NumPy row
   repn.hidden_states[0]                               # "h0"

The constructor checks that the probabilities are nonnegative and that
the start probabilities and each row of transition and emission probabilities
sum to 1 (``InvalidInputError`` otherwise). The log-probability of a hidden path and its observations is
``conin.algorithms.scoring.log_probability(hmm, hidden, observed=observed)``.

Sequences are sampled with :func:`conin.sample` (see
:doc:`api_sampling_learning`). ``method="forward"`` draws the hidden states
and the observations over the times ``0..stop``, ``method="ffbs"`` the hidden
states given observations. ``rng`` is a seed, or a ``numpy.random.Generator``
whose stream successive calls continue (without ``rng``, each call draws from
a fresh generator):

.. testcode::

   import numpy as np
   from conin import sample

   rng = np.random.default_rng(0)
   results = sample(hmm, method="forward", stop=4, rng=rng)
   hidden, observed = results.samples[0].states, results.samples[0].observed
   assert len(hidden) == len(observed) == 5
   posterior = sample(hmm, method="ffbs", evidence=list(observed), num_samples=10, rng=rng)
   assert len(posterior.samples) == 10
   assert sample(hmm, method="forward", stop=4, rng=3).samples == sample(
       hmm, method="forward", stop=4, rng=3
   ).samples

For a constrained HMM, ``method="rejection"`` draws until the constraints
accept (oracle and smoek constraints), and ``method="mvr_ffbs"`` samples the
posterior given MVR constraints exactly. Without ``method``, ``sample`` picks one from
the model, its constraints and the evidence (``forward`` here, ``ffbs`` with
observations), and ``results.method`` says which.

Random HMMs
-----------

Use ``random_hmm`` to create a reproducible HMM with randomly generated start,
transition, and emission probabilities over a specified state space.

.. testcode::

   from conin.graphical_models import random_hmm

   hmm = random_hmm(
       hidden_states=["h0", "h1"],
       observable_states=["o0", "o1"],
       rng=10,
   )

   assert hmm.hidden_states == ["h0", "h1"]
   assert hmm.observable_states == ["o0", "o1"]
   assert abs(sum(hmm.start_probs.values()) - 1.0) < 1e-12

JSON I/O
--------

``save_model`` and ``load_model`` (:mod:`conin.io`) write and read hidden
Markov models as JSON (``.json``, or gzipped ``.json.gz``). The file keeps the
state order and the nonzero probabilities, so the loaded model is equal to
the saved one. State labels must be JSON values: strings, numbers, booleans
or ``None``. ``load_model`` also reads the files written by the
``write_to_file`` method of older CONIN versions.

.. testcode::

   from conin.examples.hidden_markov_model import sticky_hmm
   from conin import load_model, save_model

   hmm = sticky_hmm()
   save_model(hmm, "hmm.json")

   loaded = load_model("hmm.json")

   assert loaded == hmm

``conin.io.save_json`` and ``conin.io.load_json`` work on JSON text as well as
files, and gzip a file whose name ends with ``.gz``.

Constrained hidden Markov models
--------------------------------

``ConstrainedGraphicalModel`` wraps a base HMM and a list of
constraints. The public examples include oracle, Pyomo, and Toulbar2 constraints.
Oracle constraints with ``nodes`` (``FactorOracleConstraint``) generate
auxiliary factors for variable-elimination inference.

Constrained models are immutable: ``ConstrainedGraphicalModel(hmm,
constraints, data=None)`` stores the HMM as ``.model`` and the constraints as a
tuple in ``.constraints``. Their families are available as
``.constraint_families`` (and ``.constraint_family`` is the family when there
is only one). Constraints of several families can be combined when one
representation accepts all of them, for example ``"smoek"`` with ``"pyomo"``
for the integer program; otherwise the constructor raises
``InvalidInputError``. Application data
used by constraint functions and MVR factories is passed to the constructor
with ``data=``. Every backend passes it on: constraint functions that take a
``data`` argument see a copy of it with the backend's own fields set. For an
HMM unrolled over ``start..stop``, every backend (and ``is_feasible``) sets
``data.start``, ``data.stop``, ``data.T`` (``list(range(start, stop +
1))``) and ``data.hmm.hidden_to_internal``; the Pyomo and toulbar2 backends
also set ``data.variables`` and ``data.evidence``, and the network-flow
formulation puts its index sets in ``data.hmm``.

Backend representations are built by ``representation(kind)``, on a
constrained HMM or on a bare one (``hmm.representation("matvec")`` is
``ConstrainedGraphicalModel(hmm).representation("matvec")``); each call
builds a new one. HMMs register these kinds: ``"matvec"`` (the HMM
parameters as read-only NumPy arrays on internal indices, with their logarithms;
no constraints only; used by Viterbi, A*, sampling and the torch MVR kernels),
``"oracle"`` (feasibility checks
for A* and rejection sampling; no constraints, oracle or smoek constraints),
``"recursive"`` (for recursive A*; no constraints or recursive constraints),
``"variable_elimination"`` (the factors of the unrolled model; no constraints,
factor-oracle or smoek constraints), ``"pyomo"`` (the integer program of the
unrolled model; no constraints, Pyomo or smoek constraints),
``"pyomo_strictly_feasible"`` (the same integer program, keeping the
factor configurations with probability 0 at a large penalty so that it is
feasible whenever the constraints and evidence are; no constraints, Pyomo
or smoek constraints), ``"pyomo_network_flow"`` (the network-flow integer program; no constraints,
Pyomo or smoek constraints), ``"toulbar2"`` (the cost function network of
the unrolled model; no constraints, Toulbar2 or smoek constraints) and
``"mvr"`` (no constraints or MVR constraints; the built MVRs, aligned to the
HMM, are ``chmm.representation("mvr").mvrs``). The torch MVR algorithms in
``conin.algorithms.inference.mvr``, ``conin.algorithms.other_queries.mvr``,
``conin.algorithms.learning.mvr`` and ``conin.algorithms.sampling.mvr``
take a ``ConstrainedGraphicalModel`` with MVR
constraints; see the notebooks in ``doc/notebooks/MVR``.
``map_query(chmm, method="mvr_viterbi", evidence=observed)`` runs the MVR
Viterbi (``mvr_viterbi``) through the common entry point.

Oracle constraints
^^^^^^^^^^^^^^^^^^

``sticky_h0_count_hmm()`` restricts the number of ``"h0"`` states in the
hidden sequence to 10--12 with the ready-made constraint
``state_count("h0", at_least=10, at_most=12)`` (see
:doc:`api_library_constraints`), which every method can use. The sections
below write the same condition by hand in each constraint family. As two
oracle constraints:

.. testcode::

   from conin import HiddenMarkovModel, ConstrainedGraphicalModel
   from conin.constraints import OracleConstraint
   from conin.examples.hidden_markov_model import sticky_hmm

   hmm = sticky_hmm()

   num_zeros_greater_than_nine = OracleConstraint(
       func=lambda states: sum(1 for v in states.values() if v == "h0") > 9,
       partial_func=lambda T, states: T - len(states) + sum(1 for v in states.values() if v == "h0") >= 10,
   )
   num_zeros_less_than_thirteen = OracleConstraint(
       func=lambda states: sum(1 for v in states.values() if v == "h0") < 13,
       partial_func=lambda T, states: sum(1 for v in states.values() if v == "h0") < 13,
   )

   chmm = ConstrainedGraphicalModel(
       hmm,
       constraints=[num_zeros_greater_than_nine, num_zeros_less_than_thirteen],
   )

Pyomo constraints
^^^^^^^^^^^^^^^^^

``sticky_h0_count_hmm(family="pyomo")`` expresses the condition algebraically:

.. testcode::

   import pyomo.environ as pe
   import conin
   from conin import ConstrainedGraphicalModel
   from conin.examples.hidden_markov_model import sticky_hmm

   hmm = sticky_hmm()

   @conin.pyomo_constraint_fn()
   def num_zeros_greater_than_nine(model, data):
       model.h0_lower = pe.Constraint(
           expr=sum(model.V("H", t, "h0") for t in data.T) >= 10
       )

   @conin.pyomo_constraint_fn()
   def num_zeros_less_than_thirteen(model, data):
       model.h0_upper = pe.Constraint(
           expr=sum(model.V("H", t, "h0") for t in data.T) <= 12
       )

   chmm = ConstrainedGraphicalModel(
       hmm,
       constraints=[num_zeros_greater_than_nine, num_zeros_less_than_thirteen],
   )

Toulbar2 constraints
^^^^^^^^^^^^^^^^^^^^

``sticky_h0_count_hmm(family="toulbar2")`` uses the Toulbar2 linear-constraint interface:

.. testcode::

   from conin import toulbar2_constraint_fn, ConstrainedGraphicalModel
   from conin.examples.hidden_markov_model import sticky_hmm

   hmm = sticky_hmm()

   @toulbar2_constraint_fn()
   def num_zeros_greater_than_nine(model, data):
       model.AddGeneralizedLinearConstraint(
           [model.V("H", t, "h0") for t in data.T],
           ">=",
           10,
       )

   @toulbar2_constraint_fn()
   def num_zeros_less_than_thirteen(model, data):
       model.AddGeneralizedLinearConstraint(
           [model.V("H", t, "h0") for t in data.T],
           "<=",
           12,
       )

   chmm = ConstrainedGraphicalModel(
       hmm,
       constraints=[num_zeros_greater_than_nine, num_zeros_less_than_thirteen],
   )

``map_query(..., method="toulbar2")`` applies these constraints when building
the Toulbar2 model.

Oracle constraints with node scoping
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

As oracle constraints with a scope, the same logic becomes generated factors:

.. testcode::

   from conin import oracle_constraint_fn, ConstrainedGraphicalModel
   from conin.examples.hidden_markov_model import sticky_hmm

   hmm = sticky_hmm()

   def nodes(data):
       for t in data.T:
           yield ("H", t)

   @oracle_constraint_fn(nodes=nodes)
   def num_zeros_greater_than_nine(states, data):
       num = sum(1 for _, value in states.items() if value == "h0")
       return num >= 10

   @oracle_constraint_fn(nodes=nodes)
   def num_zeros_less_than_thirteen(states, data):
       num = sum(1 for _, value in states.items() if value == "h0")
       return num <= 12

   chmm = ConstrainedGraphicalModel(
       hmm,
       constraints=[num_zeros_greater_than_nine, num_zeros_less_than_thirteen],
   )

``oracle_constraint_fn(nodes=...)`` creates a ``FactorOracleConstraint``, which
``map_query(..., method="variable_elimination")`` expands into indicator factors.

Recursive constraints
^^^^^^^^^^^^^^^^^^^^^

A ``RecursiveConstraint`` summarises a prefix of the hidden sequence in a
hashable state, updated one hidden state at a time. A* on recursive constraints merges
prefixes with the same state, which can make it much faster than A* with an
oracle constraint. The condition as a recursive constraint:

.. testcode::

   from conin import ConstrainedGraphicalModel
   from conin.constraints import RecursiveConstraint
   from conin.examples.hidden_markov_model import sticky_hmm
   from conin.algorithms.inference import map_query

   lb, ub = 10, 12
   num_zeros = RecursiveConstraint(
       initial=lambda h: 1 if h == "h0" else 0,
       update=lambda n, h: n + 1 if h == "h0" else n,
       feasible=lambda n: lb <= n <= ub,
       feasible_partial=lambda n, t, T: n + (T - t) >= lb and n <= ub,
   )
   chmm = ConstrainedGraphicalModel(sticky_hmm(), num_zeros)

   results = map_query(chmm, method="a_star", evidence=["o0"] * 15)
   print(results.solution.states.count("h0"))

.. testoutput::

   12

``map_query(chmm, method="a_star", evidence=observed)`` runs the recursive
search when the constraints are recursive, and A* with the oracle
representation otherwise; both return the usual result (see
:doc:`inference`).

Prefixes with the same ``(last hidden state, length, constraint state)``
have the same completions, so the recursive search treats them as one search
node and expands it at most ``num_solutions`` times. Its solutions are still
the ``num_solutions`` most likely feasible sequences, as for ``a_star``.

Notes
-----

- The ``HiddenMarkovModel`` constructor requires non-empty ``start_probs``,
  ``transition_probs``, and ``emission_probs`` dictionaries keyed by hidden and
  observable state labels. Models are immutable after construction.
- ``random_hmm`` is useful for tests, examples, and experiments where exact
  probabilities are less important than a valid model structure.
- ``save_model``/``load_model`` save and load HMMs as JSON files.
- See :doc:`model_conversion_io` for converting HMMs to dynamic Bayesian
  networks.
- See :doc:`hmm_learning` for estimating HMM parameters from labeled
  simulations.
- ``ConstrainedGraphicalModel`` requires all constraints in a model to use
  the same constraint family.
- See :doc:`disjunctive_constraints` for a larger example: a disjunction
  stated as smoek, oracle and recursive constraints.
- ``sticky_hmm`` and ``create_chmm1_*`` are the simplest tested examples for
  documentation and experimentation.
