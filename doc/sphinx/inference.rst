Inference
=========

This page illustrates the main ``map_query`` inference entry point on small
Markov network and hidden Markov model examples. The examples find the most
likely states of all the variables (full MAP). Given some of the variables as
``variables=``, ``map_query`` finds their most likely states with the others
summed out (marginal MAP), with ``method="variable_elimination"`` or
``"minlp"``; see :ref:`marginal-map`.

Some methods require optional backend packages or external solvers. The
``viterbi`` and ``a_star`` HMM examples run with the base package dependencies.
See :doc:`backends` for backend-specific installation and solver requirements.

Markov network inference
------------------------

The ``abc_mn`` example from ``conin.examples.markov_network`` is a compact
Markov network with three variables and pairwise interactions.

.. testcode::
   :skipif: not toulbar2_available or not mip_solver_available

   from conin.config import default_mip_solver
   from conin import map_query
   from conin.examples.markov_network import abc_mn

   pgm = abc_mn()

   cfn_results = map_query(pgm, method="toulbar2")
   ip_results = map_query(pgm, method="integer_program", solver=default_mip_solver)
   ve_results = map_query(pgm, method="variable_elimination")

   print(sorted(cfn_results.solution.states.items()))
   assert ip_results.solution.states == cfn_results.solution.states
   assert ve_results.solution.states == cfn_results.solution.states

.. testoutput::
   :skipif: not toulbar2_available or not mip_solver_available

   [('A', 2), ('B', 2), ('C', 1)]

The ``method`` argument selects the backend: ``toulbar2`` dispatches to the
Toulbar2 backend, ``integer_program`` creates a Pyomo optimization model, and
``variable_elimination`` uses CONIN's variable elimination.

Hidden Markov model inference
-----------------------------

The ``sticky_hmm`` example from ``conin.examples.hidden_markov_model`` is
small enough to use throughout the documentation.

Viterbi and A* inference
^^^^^^^^^^^^^^^^^^^^^^^^

.. testcode::

   from conin.config import default_mip_solver
   from conin import map_query
   from conin.examples.hidden_markov_model import sticky_hmm

   hmm = sticky_hmm()
   observed = ["o0", "o0", "o1", "o0", "o0"]

   a_star_results = map_query(hmm, method="a_star", evidence=observed)
   viterbi_results = map_query(hmm, method="viterbi", evidence=observed)

   print(a_star_results.solution.states)
   print(viterbi_results.solution.states)

.. testoutput::

   ['h0', 'h0', 'h0', 'h0', 'h0']
   ['h0', 'h0', 'h0', 'h0', 'h0']

Both methods accept the observations as a list or tuple, or as a dictionary
keyed by every time ``0..T-1``, such as ``{0: "o0", 1: "o0", 2: "o1"}``, which
returns the hidden states keyed by time index. HMM queries need the
observations: other evidence (including a dictionary with missing times)
raises ``InvalidInputError``. The integer-program, toulbar2 and
variable-elimination methods infer over the times ``start..stop``, with
``stop`` defaulting to the last observation.

Results
^^^^^^^

Every method returns a
:class:`~conin.algorithms.map.results.MapQueryResults`, a frozen
dataclass with ``solution`` (the best solution), ``solutions`` (a tuple,
best first), ``status``, ``termination_condition``,
``termination_message``, ``solve_time`` and ``num_requested``
(``to_dict()`` gives a plain ``dict`` of them). The ``status`` says
whether the answer can be trusted (``"ok"``, ``"warning"``, ``"aborted"`` or
``"error"``) and ``termination_condition`` why the query stopped
(``"optimal"``, ``"infeasible"``, ``"insufficient_solutions"``,
``"max_time"``, ...); ``termination_message`` gives the details, for
example how many solutions were asked for and found. The status follows
from the termination condition
(:data:`~conin.algorithms.results.STATUS_OF`), and the results check when
they are made that their solutions agree with the condition. Each solution
is a :class:`~conin.algorithms.map.results.MapSolution` with

- ``states``: the MAP assignment, ``{node: state}``, or the hidden states of
  an HMM;
- ``log_potential``: the score of the assignment together with the evidence,
  :func:`conin.algorithms.scoring.log_potential` on the model without its constraints
  (for an HMM, ``log P(hidden, observed)``; for a Markov network the sum of
  the log factors). It is not renormalised by the probability of the
  constraints, and it is the same for every method, so it can be compared
  across methods. For a marginal MAP query, it is the log of the maximized
  marginal;
- ``solver_objective``: the objective value of the integer program or the
  toulbar2 cost function network, in the backend's own scale; ``None`` for
  the other methods.

.. testcode::

   from conin import log_potential

   best = viterbi_results.solution
   assert best.log_potential == log_potential(hmm, best.states, observed=observed)
   assert best.log_potential == a_star_results.solution.log_potential
   print(round(best.log_potential, 4), best.solver_objective)

.. testoutput::

   -3.9684 None

If the evidence or the constraints exclude every assignment, there is no
solution: every method then returns ``solution=None``, ``solutions=[]``,
``status="ok"`` and a termination condition in
:data:`~conin.algorithms.map.results.NO_SOLUTION`:
``"infeasible"``, ``"zero_probability"``, or
``"infeasible_or_zero_probability"`` when the method cannot tell the two
apart (the integer program and toulbar2 drop the zero-probability
assignments from their models, so for them a zero is a constraint).
:func:`~conin.algorithms.map.results.has_no_solution` tests for all
three. Here the hidden state ``"y"``
cannot be left and only ``"y"`` emits ``"b"``, so ``"b"`` cannot come before
``"a"``:

.. testcode::

   from conin import HiddenMarkovModel

   absorbing = HiddenMarkovModel(
       start_probs={"x": 0.5, "y": 0.5},
       transition_probs={("x", "x"): 0.5, ("x", "y"): 0.5, ("y", "y"): 1.0},
       emission_probs={("x", "a"): 1.0, ("y", "b"): 1.0},
   )
   results = map_query(absorbing, method="viterbi", evidence=["b", "a"])
   print(results.solution, results.status, results.termination_condition)
   print(results.termination_message)

.. testoutput::

   None ok zero_probability
   Every hidden sequence has probability zero with the observations.

Optimization and Toulbar2 inference on HMMs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Dynamic Bayesian networks and HMMs use the same ``map_query`` function. The
input model type and selected ``method`` determine the backend dispatch.

.. testcode::
   :skipif: not toulbar2_available or not mip_solver_available

   from conin.config import default_mip_solver
   from conin import map_query
   from conin.examples.hidden_markov_model import sticky_hmm

   hmm = sticky_hmm()
   observed = ["o0", "o0", "o1", "o0", "o0"]

   cfn_results = map_query(hmm, method="toulbar2", evidence=observed)
   ip_results = map_query(
       hmm,
       method="integer_program",
       evidence=observed,
       solver=default_mip_solver,
   )

   print(cfn_results.solution.states)
   print(ip_results.solution.states)

.. testoutput::
   :skipif: not toulbar2_available or not mip_solver_available

   ['h0', 'h0', 'h0', 'h0', 'h0']
   ['h0', 'h0', 'h0', 'h0', 'h0']

Variable elimination on HMMs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``variable_elimination`` method first converts the HMM into a dynamic
Bayesian network and then unrolls it into a static Bayesian network.

.. testcode::

   from conin.config import default_mip_solver
   from conin import map_query
   from conin.examples.hidden_markov_model import sticky_hmm

   hmm = sticky_hmm()
   observed = ["o0", "o0", "o1", "o0", "o0"]

   results = map_query(hmm, method="variable_elimination", evidence=observed)
   print(results.solution.states)

.. testoutput::

   ['h0', 'h0', 'h0', 'h0', 'h0']

Constrained HMM inference
-------------------------

The constrained examples from
``conin.examples.hidden_markov_model`` can be used with the same ``map_query``
entry point.
For example, the Pyomo-constrained model ``sticky_h0_count_hmm(family="pyomo")`` works with
``method="integer_program"``, the Toulbar2-constrained model
``sticky_h0_count_hmm(family="toulbar2")`` works with ``method="toulbar2"``,
and ``sticky_h0_count_hmm()``, whose constraint comes from the constraint
library, works with every method, including ``a_star`` and ``mvr_viterbi``
(requires torch).

.. testcode::
   :skipif: not toulbar2_available or not mip_solver_available

   from conin.config import default_mip_solver
   from conin import map_query
   from conin.examples.hidden_markov_model import (
       sticky_h0_count_hmm,
       sticky_h0_count_hmm,
   )

   observed = ["o0"] * 15

   pyomo_hmm = sticky_h0_count_hmm(family="pyomo")
   pyomo_results = map_query(
       pyomo_hmm,
       method="integer_program",
       evidence=observed,
       solver=default_mip_solver,
   )

   toulbar2_hmm = sticky_h0_count_hmm(family="toulbar2")
   toulbar2_results = map_query(
       toulbar2_hmm,
       method="toulbar2",
       evidence=observed,
   )

   print(pyomo_results.solution.states)
   print(toulbar2_results.solution.states)

.. testoutput::
   :skipif: not toulbar2_available or not mip_solver_available

   ['h1', 'h1', 'h1', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0']
   ['h1', 'h1', 'h1', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0', 'h0']

Notes
-----

Backend requirements for these methods are maintained in :doc:`backends`.
