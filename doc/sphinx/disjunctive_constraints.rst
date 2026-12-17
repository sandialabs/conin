Worked Example: Disjunctive Constraints
=======================================

Most constraints on the other pages are linear conditions on the indicator
variables, which every constraint family states the same way. A
*disjunction*, a condition that holds when one of several alternatives does,
is where the families differ: the linear families need an auxiliary
variable and a big-M constant, while oracle and recursive constraints state
the condition as it is. This
page works through one disjunction on a hidden Markov model, writes it in
four ways and solves each with the methods that accept it.

The examples need only the base dependencies, except those with
``integer_program`` and ``toulbar2``, which need a MIP solver and
``pytoulbar2`` (see :doc:`backends`).

The model
---------

A fitness tracker records the wearer's heart rate every ten minutes as
``"low"``, ``"medium"`` or ``"high"``, and the hidden state is what the wearer
was doing: resting, walking or running. Over an hour and a half, the tracker
records nine readings, and the Viterbi algorithm finds that the wearer most
likely went for a walk:

.. testcode::

   from conin import HiddenMarkovModel, map_query

   transition_probs = {
       ("rest", "rest"): 0.8, ("rest", "walk"): 0.15, ("rest", "run"): 0.05,
       ("walk", "rest"): 0.2, ("walk", "walk"): 0.7, ("walk", "run"): 0.1,
       ("run", "rest"): 0.1, ("run", "walk"): 0.3, ("run", "run"): 0.6,
   }
   emission_probs = {
       ("rest", "low"): 0.8, ("rest", "medium"): 0.2,
       ("walk", "low"): 0.1, ("walk", "medium"): 0.7, ("walk", "high"): 0.2,
       ("run", "medium"): 0.4, ("run", "high"): 0.6,
   }
   hmm = HiddenMarkovModel(
       start_probs={"rest": 0.7, "walk": 0.2, "run": 0.1},
       transition_probs=transition_probs,
       emission_probs=emission_probs,
   )

   readings = ["low", "low", "medium", "medium", "high",
               "medium", "medium", "low", "low"]
   results = map_query(hmm, method="viterbi", evidence=readings)
   print(*results.solution.states)

.. testoutput::

   rest rest walk walk walk walk walk rest rest

The wearer says they went for a run. That is a linear constraint (at least
one time step is ``"run"``), which every method except Viterbi applies:

.. testcode::

   from conin import ConstrainedGraphicalModel, smoek_constraint_fn

   @smoek_constraint_fn
   def went_for_a_run(model, data):
       return sum(model.V("H", t, "run") for t in data.T) >= 1

   tracker = ConstrainedGraphicalModel(hmm, constraints=[went_for_a_run])
   for method in ["variable_elimination", "a_star"]:
       results = map_query(tracker, method=method, evidence=readings)
       print(f"{method:21}", *results.solution.states)

.. testoutput::

   variable_elimination  rest rest walk walk run walk walk rest rest
   a_star                rest rest walk walk run walk walk rest rest

The most likely day now mixes walking and running. Suppose that we also know
that the wearer went either for a run or for a walk, but did not mix the
two: the numbers of readings spent running and walking differ by at least
four (40 minutes). With

.. math::

   d = \sum_t \left(x_{\mathrm{run},t} - x_{\mathrm{walk},t}\right),

the condition is :math:`|d| \ge 4`, that is, :math:`d \ge 4` *or*
:math:`d \le -4`. The values in between are excluded, and no linear
constraint on :math:`d` (and no conjunction of them) excludes the middle of
a range while keeping both ends.

Big-M with an auxiliary variable
--------------------------------

The standard formulation in integer programming adds a binary variable
:math:`z` that selects the side, and a constant :math:`M` large enough to
switch the other side off:

.. math::

   d \ge 4 - M (1 - z), \qquad d \le -4 + M z.

With :math:`z = 1` the first constraint is :math:`d \ge 4` and the second
holds for every :math:`d`; with :math:`z = 0` it is the other way around.
Since :math:`-T \le d \le T` over :math:`T` time steps, :math:`M = T + 4` is
large enough. A smoek constraint declares :math:`z` as its own variable by
assigning a ``smoek.binary_variable()`` to an attribute of the model:

.. testcode::

   import smoek

   @smoek_constraint_fn
   def one_kind_of_day(model, data):
       d = sum(model.V("H", t, "run") - model.V("H", t, "walk")
               for t in data.T)
       M = len(data.T) + 4
       model.mostly_runs = smoek.binary_variable()
       z = model.mostly_runs
       return [d >= 4 - M * (1 - z), d <= -4 + M * z]

   one_kind = tracker.with_constraints([went_for_a_run, one_kind_of_day])

``integer_program`` adds :math:`z` to the integer program, and ``toulbar2``
adds it to the cost function network as a variable without cost:

.. testcode::
   :skipif: not toulbar2_available or not mip_solver_available

   for method in ["integer_program", "toulbar2"]:
       results = map_query(one_kind, method=method, evidence=readings)
       print(f"{method:21}", *results.solution.states)

.. testoutput::
   :skipif: not toulbar2_available or not mip_solver_available

   integer_program       rest rest run run run run run rest rest
   toulbar2              rest rest run run run run run rest rest

The wearer went for a run of 50 minutes. Variable elimination and A*
work on the model's own variables only, so they raise
``NotImplementedError`` for a constraint with an auxiliary variable:

.. testcode::

   try:
       map_query(one_kind, method="variable_elimination", evidence=readings)
   except NotImplementedError as error:
       print(str(error).split(",")[0])

.. testoutput::

   A smoek constraint uses the variable mostly_runs

The same formulation can be written as a ``pyomo`` constraint, with a
``pyomo.environ.Var(within=pyomo.environ.Binary)`` for :math:`z`.

``any_of``: the disjunction written for you
-------------------------------------------

:func:`conin.constraints.any_of` states the disjunction from its two sides,
each an ordinary linear constraint, and CONIN adds the binary variable and
the big-M constants (computed from the variables' bounds by Pyomo's
``gdp.bigm`` transformation).  Since the sides themselves have no auxiliary
variable, variable elimination and A* take it too: they evaluate the sides.

.. testcode::

   from conin.constraints import any_of

   def run_minus_walk(model, data):
       return sum(model.V("H", t, "run") - model.V("H", t, "walk")
                  for t in data.T)

   @smoek_constraint_fn
   def mostly_running(model, data):
       return run_minus_walk(model, data) >= 4

   @smoek_constraint_fn
   def mostly_walking(model, data):
       return run_minus_walk(model, data) <= -4

   either = tracker.with_constraints(
       [went_for_a_run, any_of(mostly_running, mostly_walking)])
   for method in ["variable_elimination", "a_star"]:
       results = map_query(either, method=method, evidence=readings)
       print(f"{method:21}", *results.solution.states)

.. testoutput::

   variable_elimination  rest rest run run run run run rest rest
   a_star                rest rest run run run run run rest rest

.. testcode::
   :skipif: not toulbar2_available or not mip_solver_available

   for method in ["integer_program", "toulbar2"]:
       results = map_query(either, method=method, evidence=readings)
       print(f"{method:21}", *results.solution.states)

.. testoutput::
   :skipif: not toulbar2_available or not mip_solver_available

   integer_program       rest rest run run run run run rest rest
   toulbar2              rest rest run run run run run rest rest

``all_of``, ``exactly_one_of``, ``negate`` and ``implies`` combine
constraints the same way, for every constraint family (toulbar2 constraints
take only ``all_of``); see :doc:`api_constraints`.

A case split
------------

A disjunction of constraints can also be solved one side at a time: the
most likely feasible sequence is the more likely of the most likely
sequences on each side. Each side is a linear constraint without auxiliary
variables, so this works with every method that takes constraints.
``log_potential`` is the log-probability of a solution together with the
readings, so the side with the larger one wins:

.. testcode::

   @smoek_constraint_fn
   def mostly_runs(model, data):
       return sum(model.V("H", t, "run") - model.V("H", t, "walk")
                  for t in data.T) >= 4

   @smoek_constraint_fn
   def mostly_walks(model, data):
       return sum(model.V("H", t, "run") - model.V("H", t, "walk")
                  for t in data.T) <= -4

   sides = {}
   for side in [mostly_runs, mostly_walks]:
       cmodel = tracker.with_constraints([went_for_a_run, side])
       results = map_query(cmodel, method="variable_elimination",
                           evidence=readings)
       sides[side.name] = results.solution
       print(f"{side.name:13}", f"{results.solution.log_potential:.3f}",
             *results.solution.states)

   best = max(sides, key=lambda name: sides[name].log_potential)
   print(best)

.. testoutput::

   mostly_runs   -13.213 rest rest run run run run run rest rest
   mostly_walks  -13.573 rest rest walk walk run walk walk walk rest
   mostly_runs

The case split needs one query per side, so it suits disjunctions with few
alternatives. Its queries are independent, and the losing side's solution
is a useful by-product: here, the best day of walking is only slightly less
likely than the run.

An oracle constraint
--------------------

An oracle constraint is a Python predicate on a complete sequence, so the
disjunction is just the condition, with no auxiliary variable and no
constant to choose. A* applies it:

.. testcode::

   from conin import oracle_constraint_fn

   @oracle_constraint_fn
   def one_kind_of_day_oracle(states):
       activities = list(states.values())
       return abs(activities.count("run") - activities.count("walk")) >= 4

   one_kind = tracker.with_constraints(
       [went_for_a_run, one_kind_of_day_oracle])
   results = map_query(one_kind, method="a_star", evidence=readings)
   print(*results.solution.states)

.. testoutput::

   rest rest run run run run run rest rest

Here ``went_for_a_run`` (a smoek constraint) and the oracle are combined,
since the ``"oracle"`` representation of an HMM accepts both families. A*
checks an oracle without a ``partial_func`` only on complete sequences, so
on long sequences it explores many prefixes that can't be completed; a
``partial_func(T, states)`` that rejects such prefixes prunes the search
(see :doc:`hidden_markov_models`).

A recursive constraint
----------------------

A recursive constraint tracks a summary of the prefix, which here is
whether the wearer has run so far and the running value of :math:`d`. It
also states the disjunction directly, and its ``feasible_partial`` test
prunes every prefix whose :math:`|d|` can no longer reach 4 in the time
steps left. Since a recursive constraint can't be combined with constraints
of other families, it includes ``went_for_a_run`` too:

.. testcode::

   from conin.constraints import RecursiveConstraint

   step = {"run": 1, "walk": -1, "rest": 0}
   one_kind_recursive = RecursiveConstraint(
       initial=lambda h: (h == "run", step[h]),
       update=lambda state, h: (state[0] or h == "run", state[1] + step[h]),
       feasible=lambda state: state[0] and abs(state[1]) >= 4,
       feasible_partial=lambda state, t, T: abs(state[1]) + (T - t) >= 4,
   )
   cmodel = ConstrainedGraphicalModel(hmm, one_kind_recursive)
   results = map_query(cmodel, method="a_star", evidence=readings)
   print(*results.solution.states)

.. testoutput::

   rest rest run run run run run rest rest

``map_query(..., method="a_star")`` runs ``recursive_a_star`` for
recursive constraints, which merges prefixes with the same last hidden
state, length and summary.

Summary
-------

.. list-table::
   :header-rows: 1

   * - Formulation
     - Methods
     - Cost
   * - smoek or Pyomo constraint with a binary variable and big-M
     - ``integer_program``, ``toulbar2``
     - An auxiliary variable, and a constant :math:`M` that must be large
       enough (and one that is too large weakens the integer program's relaxation).
   * - ``any_of`` of smoek constraints
     - Every method that takes smoek constraints
     - Nothing to state; the integer program gets one binary variable per
       side, with big-M constants from the variables' bounds.
   * - Case split into one linear constraint per side
     - Every method that takes constraints
     - One query per alternative.
   * - Oracle constraint
     - ``a_star`` (and rejection sampling)
     - Nothing to state; the search checks complete sequences unless a
       ``partial_func`` prunes prefixes.
   * - Recursive constraint
     - ``a_star`` (``recursive_a_star``)
     - A hashable summary of the prefix, updated one state at a time.
