Constraint Declarations
=======================

The ``conin.constraints`` package contains the constraint classes (subclasses
of ``Constraint``) used to create constrained graphical models. Most user code
should create these objects through the decorators below instead of
instantiating the classes directly.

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

Specialized Modules
-------------------

Ready-made constraints for every family are in :doc:`api_library_constraints`. The
Toulbar2 helper module also includes utilities for translating supported linear
smoek constraints to Toulbar2 expressions.

.. automodule:: conin.representations.toulbar2.common
   :members:
   :undoc-members:
