Inference API
=============

This page documents the public inference entry point. Use
``conin.algorithms.inference.map_query`` with a ``method`` argument to select the backend
algorithm. ``map_query`` turns the model into a constrained model (a bare model
has no constraints), builds the representation that
the method needs and dispatches on its type, so the same call shape works
across supported Markov networks, Bayesian networks, dynamic Bayesian
networks, hidden Markov models, and constrained variants when the selected
backend supports them. A method that does not support the model type or its
constraint families raises ``InvalidInputError``.

.. autofunction:: conin.algorithms.inference.map_query

Results
-------

.. automodule:: conin.algorithms.inference.results
   :no-members:

.. autoclass:: conin.algorithms.inference.results.MapQueryResults
   :members: solution, has_no_solution

.. autoclass:: conin.algorithms.inference.results.MapSolution

Methods that report more return subclasses, defined with the method:

.. autoclass:: conin.algorithms.inference.pyomo.IntegerProgramResults

.. autoclass:: conin.algorithms.inference.pyomo.CutStats

.. autoclass:: conin.algorithms.inference.pyomo.NetworkFlowSolution

.. autoclass:: conin.algorithms.inference.mvr.viterbi.MvrViterbiSolution

.. autodata:: conin.algorithms.inference.results.NO_SOLUTION
   :no-value:

.. autodata:: conin.algorithms.inference.results.MAP_TERMINATION_CONDITIONS
   :no-value:

.. autofunction:: conin.algorithms.inference.results.has_no_solution

Shared by every algorithm
^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: conin.algorithms.results
   :no-members:

.. autoclass:: conin.algorithms.results.AlgorithmResults
   :members: status, to_dict

.. autoclass:: conin.algorithms.results.SolverStatus
   :members:
   :undoc-members:

.. autoclass:: conin.algorithms.results.TerminationCondition
   :members:
   :undoc-members:

.. autodata:: conin.algorithms.results.STATUS_OF
   :no-value:

.. autodata:: conin.algorithms.results.DEFAULT_MESSAGES
   :no-value:

Available Methods
-----------------

``integer_program``
   Uses the Pyomo optimization backend. ``ip_formulation="strictly_feasible"``
   keeps the factor configurations of probability zero in the integer
   program, at a large penalty, so that it is feasible whenever the
   constraints and evidence are. A query whose only assignments have
   probability zero then ends with ``"zero_probability"``, and one whose
   constraints exclude every assignment with ``"infeasible"``, instead of
   ``"infeasible_or_zero_probability"`` for both. ``ip_formulation="network_flow"``
   selects the network-flow formulation for hidden Markov models.

``toulbar2``
   Uses the Toulbar2 cost-function-network backend.

``variable_elimination``
   Uses CONIN's variable elimination (exact; supports partial MAP queries).

``a_star``
   Uses A* search for supported hidden Markov model inputs (oracle or smoek
   constraints, or recursive A* for recursive constraints).

``viterbi``
   Uses the Viterbi algorithm for unconstrained hidden Markov models.

``mvr_viterbi``
   Uses the MVR Viterbi algorithm for hidden Markov models with MVR
   constraints (requires torch). On the CPU, when every MVR is homogeneous
   and enforced over the whole horizon, it searches only the reachable
   augmented states, in NumPy. The solution also has ``augmented`` (the
   decoded augmented path).

Backend functions
-----------------

The HMM search algorithms below can also be called directly; each takes a
bare or constrained model and builds the representation it needs. For
``integer_program``, ``toulbar2`` and ``variable_elimination`` (every model
type), call ``map_query``; the functions below solve a model built by a
representation's ``create_model()`` (and ``lp_inference``/``ip_inference`` the
HMM network-flow integer program).

Unconstrained, oracle and recursive search (HMMs)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: conin.algorithms.inference.unconstrained.viterbi

.. autofunction:: conin.algorithms.inference.oracle.a_star

.. autofunction:: conin.algorithms.inference.recursive.recursive_a_star

Pyomo (integer programming)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: conin.algorithms.inference.pyomo.lp_inference

.. autofunction:: conin.algorithms.inference.pyomo.ip_inference

.. autofunction:: conin.algorithms.inference.pyomo.solve_pyomo_map_query_model

Toulbar2
^^^^^^^^

.. autofunction:: conin.algorithms.inference.toulbar2.solve_toulbar2_map_query_model

Variable elimination
^^^^^^^^^^^^^^^^^^^^

.. autofunction:: conin.algorithms.inference.variable_elimination.solve_variable_elimination_map_query_model

.. automodule:: conin.algorithms.util.variable_elimination
   :members: max_product, log_weight

MVR (torch)
^^^^^^^^^^^

These need torch, which is imported on first use.

.. autofunction:: conin.algorithms.inference.mvr.viterbi.mvr_viterbi

.. autofunction:: conin.algorithms.inference.mvr.marginal_map.mvr_marginal_map

The MVR satisfaction probability and first satisfaction time queries are in
:doc:`api_sampling_learning`.
