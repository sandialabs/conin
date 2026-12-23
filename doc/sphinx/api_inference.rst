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

Method options
--------------

Each method takes the options below as keywords.  An unknown option raises
``TypeError``; an option set where it does not apply (see "Applies") raises
``InvalidInputError`` before the query runs.  The options can also be passed
as one object, ``options=<class>(...)``, of the class named in each heading
(in :mod:`conin.options`).

Two options say what a query prints, with the same meaning for every method
that takes them (both ``False`` by default):

- ``solver_output=True`` shows the log of the outside solver that CONIN calls
  (the MIP solver for ``integer_program``, toulbar2 for ``toulbar2``), as
  that solver writes it.
- ``progress=True`` prints CONIN's own steps, each line with the seconds
  since the query started, e.g. for ``map_query(abc_mn(),
  method="integer_program", solver="glpk", progress=True)``::

      [    0.00 s] map_query(method='integer_program') on the 'pyomo' representation
      [    0.00 s] Building the integer program (markov_network)
      [    0.00 s] Built: 45 variables, 36 constraints
      [    0.00 s] Solving with glpk
      [    0.01 s] Solved: optimal
      [    0.01 s] Done: optimal, 1 solution

  ``a_star`` also prints its search state every 100 iterations.

``integer_program`` (``IntegerProgramMapOptions``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. options-table:: conin.options.IntegerProgramMapOptions

``toulbar2`` (``Toulbar2MapOptions``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. options-table:: conin.options.Toulbar2MapOptions

``variable_elimination`` (``VariableEliminationMapOptions``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. options-table:: conin.options.VariableEliminationMapOptions

``a_star`` (``AStarMapOptions``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. options-table:: conin.options.AStarMapOptions

``viterbi`` (``ViterbiMapOptions``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. options-table:: conin.options.ViterbiMapOptions

``mvr_viterbi`` (``MVRViterbiMapOptions``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. options-table:: conin.options.MVRViterbiMapOptions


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

Backend models
--------------

``map_query`` is the only MAP function: every algorithm above runs through
``map_query(pgm, method=...)``. To work with a backend's model directly
(for example to add your own Pyomo constraints), build it from the
constrained model's representation and solve it yourself:

.. code-block:: python

   import pyomo.environ as pyo
   from conin import ConstrainedGraphicalModel

   cmodel = ConstrainedGraphicalModel(pgm)
   model = cmodel.representation("pyomo").create_model(evidence={"A": 0})
   # ... add constraints to model ...
   pyo.SolverFactory("glpk").solve(model)

``model.V(node, state)`` is the indicator variable of each node's state. The
representations are listed in :doc:`api_representations`. The variable
elimination itself is public:

.. automodule:: conin.algorithms.util.variable_elimination
   :members: max_product, log_weight

MVR marginal MAP (torch)
^^^^^^^^^^^^^^^^^^^^^^^^

Marginal MAP over chosen times is a different query from MAP; until it has a
query function of its own, it is called directly. It needs torch, which is
imported on first use.

.. autofunction:: conin.algorithms.inference.mvr.marginal_map.mvr_marginal_map

The MVR satisfaction probability and first satisfaction time queries are in
:doc:`api_sampling_learning`.
