Constraint Declarations
=======================

The ``conin.constraints`` package contains the constraint classes (subclasses
of ``Constraint``) used to create constrained graphical models. For common
knowledge (how often or when a state occurs, orderings, forbidden
transitions, all-different nodes), use the ready-made constraints of
:doc:`api_library_constraints` instead: they need no constraint function and
work with every method. For anything else, create constraints through the
decorators below instead of instantiating the classes directly.

Constraint classes
------------------

.. autoclass:: conin.constraints.Constraint
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: conin.constraints.OracleConstraint
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: conin.constraints.FactorOracleConstraint
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: conin.constraints.RecursiveConstraint
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: conin.constraints.PyomoConstraint
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: conin.constraints.Toulbar2Constraint
   :members:
   :undoc-members:
   :show-inheritance:

Constraint decorators
---------------------

.. autofunction:: conin.constraints.oracle_constraint_fn

.. autofunction:: conin.constraints.pyomo_constraint_fn

.. autofunction:: conin.constraints.toulbar2_constraint_fn

Smoek Constraints
-----------------

``smoek_constraint_fn`` is the high-level constraint interface for writing
linear constraints once and using them with either the Pyomo or Toulbar2
inference backend. It uses ``smoek`` expression objects under the hood so that
``model.V(...)`` references can participate in ordinary Python algebraic
expressions.

Use the two-argument ``model.V(node, state)`` form for static graphical models:

.. testcode::

   from conin import smoek_constraint_fn

   @smoek_constraint_fn()
   def at_most_one_active(model, data):
       return model.V("A", 1) + model.V("B", 1) <= 1

Use the three-argument ``model.V(node, time, state)`` form for dynamic models
and hidden Markov models:

.. testcode::

   from conin import smoek_constraint_fn

   @smoek_constraint_fn()
   def between_ten_and_twelve_h0(model, data):
       num_h0 = sum(model.V("H", t, "h0") for t in data.T)
       return [
           num_h0 >= 10,
           num_h0 <= 12,
       ]

The decorated function may return one expression or a list of expressions, or
it may call ``model.add_components(...)`` to register smoek components
(sequences, indices, and indexed constraints) directly on the model and return
``None``. The ``add_components`` approach is useful for indexed constraints over
a range:

.. testcode::

   from conin import smoek_constraint_fn
   import smoek as smk

   N = 10

   @smoek_constraint_fn()
   def no_adjacent_active(model, data):
       I = smk.sequence(start=1, stop=N - 1)
       i = smk.index()
       c = (
           smk.constraint()
           .expr(model.V(("A", i - 1), 1) + model.V(("A", i), 1) <= 1)
           .forall(i in I)
       )
       model.add_components(I=I, i=i, c=c)

The inference backend translates those expressions into the backend-specific form at
solve time:

- ``map_query(..., method="integer_program")`` translates smoek constraints
  to Pyomo constraints.
- ``map_query(..., method="toulbar2")`` translates supported linear smoek
  constraints to Toulbar2 constraints.
- ``map_query(..., method="variable_elimination")`` compiles them into
  indicator factors, and ``map_query(..., method="a_star")`` (HMMs) into a
  check of complete sequences.

Smoek constraints require ``smoek`` to be installed. They are intended for
linear constraints over CONIN indicator variables; nonlinear or unsupported
expressions may fail during backend translation. A constraint function can
also declare its own smoek variables (e.g. ``model.y = smk.binary_variable()``).
``method="integer_program"`` supports every kind, and ``method="toulbar2"``
binary and bounded integer ones (each becomes a toulbar2 variable without
cost); variable elimination, A* and ``is_feasible`` raise
``NotImplementedError``. :doc:`disjunctive_constraints` uses such a variable
for a disjunction, and compares it with the other ways to state one.

.. autoclass:: conin.constraints.SmoekConstraint
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: conin.constraints.smoek_constraint_fn

Combining constraints
---------------------

``And``, ``Or``, ``Xor`` (exactly one), ``Not`` and ``Implies(condition,
consequence)`` (from ``conin.constraints``) combine constraints of one family into a constraint of the same family, so
a combination is accepted wherever its parts are. Combinations nest.

.. testcode::

   from conin.constraints import Not, OracleConstraint, Or

   has_h0 = OracleConstraint(func=lambda s: "h0" in s.values(), name="has_h0")
   ends_h1 = OracleConstraint(func=lambda s: s[max(s)] == "h1", name="ends_h1")
   either = Or(has_h0, Not(ends_h1))
   print(either.name, either({0: "h1", 1: "h1"}), either({0: "h1", 1: "h0"}))

.. testoutput::

   Or(has_h0, Not(ends_h1)) False True

How each family states a combination:

- Oracle, factor oracle, recursive and MVR constraints evaluate their parts
  (a factor oracle's scope is the union of its parts' scopes; a recursive
  constraint runs its parts' states side by side; MVRs use ``mvr_and``,
  ``mvr_or`` and ``mvr_not``). The oracle forms of ``negate`` can't prune
  partial sequences in A*.
- Pyomo and smoek constraints put each part of ``Or`` and ``Xor`` on a Pyomo disjunct with a binary indicator, and
  Pyomo's ``gdp.bigm`` transformation computes the big-M constants. A
  part's pyomo function gets a block on which its components go (reading
  ``model.V`` and the integer program's other components works as usual).
  For smoek constraints, variable elimination and A* evaluate the parts
  instead. See :doc:`disjunctive_constraints` for a worked example.
- ``Not`` of a pyomo or smoek constraint negates its linear constraints
  (``not (e <= u)`` is ``e >= u + 1``), so they must have integer
  coefficients on integer variables, and the part may not declare
  variables of its own; otherwise solving raises ``InvalidInputError``.
  Negations of combinations are pushed down to their parts first
  (``Not(Or(a, b))`` is ``And(Not(a), Not(b))``).
- Toulbar2 constraints take only ``And``: a toulbar2 cost function can't
  be switched off. Write the parts as smoek constraints instead, which the
  toulbar2 method also takes.

Combining constraints of different families raises ``InvalidInputError``,
except pyomo and smoek constraints: the smoek parts are converted with
``smoek_to_pyomo``, and the combination is a pyomo constraint.
``conin.constraints.smoek_to_pyomo(constraint)`` also converts a single
smoek constraint (or combination), e.g. to see the Pyomo components it
generates.
The same functions combine library constraints (:doc:`api_library_constraints`)
into another library constraint, and library constraints with constraints of
a family into a constraint of that family: ``Or(my_smoek_constraint,
final_state_is("h1"))`` is a smoek constraint.
There are no ``&``, ``|`` and ``~`` operators: write ``Or(a, b)``.

.. automodule:: conin.constraints.logic
   :members: And, Or, Xor, Not, Implies, Logic

.. autofunction:: conin.constraints.smoek_to_pyomo

Specialized Modules
-------------------

Ready-made constraints are in :doc:`api_library_constraints`. The
Toulbar2 helper module also includes utilities for translating supported linear
smoek constraints to Toulbar2 expressions.

.. automodule:: conin.representations.toulbar2.common
   :members:
   :undoc-members:
