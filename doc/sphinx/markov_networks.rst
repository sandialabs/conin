Creating a Markov Network
=========================

This page describes how to create a ``DiscreteMarkovNetwork`` instance and how
to add constraints.

Discrete Factors
----------------

A ``DiscreteFactor`` assigns non-negative weights to one or more nodes.
Factors can be specified either with a dictionary keyed by assignments or with a
flat list interpreted in the model's state order.
For multi-node factors, dictionary values are the most explicit representation
and avoid ambiguity about Cartesian-product ordering.

.. testcode::

   from conin import DiscreteFactor

   f_a = DiscreteFactor(["A"], {0: 1, 1: 1})
   f_ab = DiscreteFactor(
       ["A", "B"],
       {
           (0, 0): 1,
           (0, 1): 3,
           (1, 0): 1,
           (1, 1): 1,
       },
   )

Markov networks
---------------

The smallest complete example in ``conin.examples.markov_network`` is
``two_nodes_mn``. It builds a two-node Markov network with one unary factor
for each node and one pairwise factor.

.. testcode::

   from conin import DiscreteMarkovNetwork, DiscreteFactor

   f_a = DiscreteFactor(["A"], {0: 1, 1: 1})
   f_b = DiscreteFactor(["B"], {0: 1, 1: 2})
   f_ab = DiscreteFactor(
       ["A", "B"],
       {
           (0, 0): 1,
           (0, 1): 3,
           (1, 0): 1,
           (1, 1): 1,
       },
   )

   pgm = DiscreteMarkovNetwork(
       states={"A": [0, 1], "B": [0, 1]},
       edges=[("A", "B")],
       factors=[f_a, f_b, f_ab],
   )

For a slightly larger example, ``abc_mn`` defines three variables with
pairwise interactions:

.. testcode::

   import numpy as np
   from conin import DiscreteMarkovNetwork, DiscreteFactor

   f_a = DiscreteFactor(nodes=["A"], values=[1, 1, 2])
   f_b = DiscreteFactor(nodes=["B"], values=[1, 1, 3])
   f_c = DiscreteFactor(nodes=["C"], values=[1, 2, 1])
   f_ab = DiscreteFactor(nodes=["A", "B"], values=np.ones(9))
   f_bc = DiscreteFactor(nodes=["B", "C"], values=np.ones(9))
   f_ac = DiscreteFactor(nodes=["A", "C"], values=np.ones(9))

   pgm = DiscreteMarkovNetwork(
       states={"A": [0, 1, 2], "B": [0, 1, 2], "C": [0, 1, 2]},
       edges=[("A", "B"), ("B", "C"), ("A", "C")],
       factors=[f_a, f_b, f_c, f_ab, f_bc, f_ac],
   )

Constrained Markov networks
---------------------------

``ConstrainedGraphicalModel`` wraps a base Markov network together with a
list of constraints. The examples in
``conin.examples.markov_network`` use the same three-variable ``abc_mn`` model and
add an all-different constraint.

The Pyomo and Toulbar2 examples require their respective solver backends. Oracle
constraints with ``nodes`` (``FactorOracleConstraint``) are represented as
additional indicator factors by the variable-elimination backend.

Pyomo constraints
^^^^^^^^^^^^^^^^^

``abc_all_different_mn(family="pyomo")`` uses ``@pyomo_constraint_fn`` to add algebraic
constraints to the optimization model:

.. testcode::

   from conin import pyomo_constraint_fn, ConstrainedGraphicalModel
   from conin.examples.markov_network import abc_mn

   base = abc_mn()

   @pyomo_constraint_fn()
   def constraint_fn(model):
       @model.Constraint([0, 1, 2])
       def diff(m, s):
           return m.V("A", s) + m.V("B", s) + m.V("C", s) <= 1

   constrained = ConstrainedGraphicalModel(
       base,
       constraints=constraint_fn,
   )

Toulbar2 constraints
^^^^^^^^^^^^^^^^^^^^

``abc_all_different_mn(family="toulbar2")`` expresses the same all-different constraint
with the Toulbar2 interface:

.. testcode::

   from conin import toulbar2_constraint_fn, ConstrainedGraphicalModel
   from conin.examples.markov_network import abc_mn

   base = abc_mn()

   @toulbar2_constraint_fn()
   def constraint_fn(model):
       for value in [0, 1, 2]:
           model.AddGeneralizedLinearConstraint(
               [model.V("A", value), model.V("B", value), model.V("C", value)],
               "<=",
               1,
           )

   constrained = ConstrainedGraphicalModel(
       base,
       constraints=constraint_fn,
   )

Oracle constraints with node scoping
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``abc_all_different_mn()`` uses the ready-made constraint
``all_different(nodes=["A", "B", "C"], states=[0, 1, 2])`` (see
:doc:`api_library_constraints`). Written by hand as an oracle constraint with
a scope, it becomes an auxiliary factor:

.. testcode::

   from conin import oracle_constraint_fn, ConstrainedGraphicalModel
   from conin.examples.markov_network import abc_mn

   base = abc_mn()

   @oracle_constraint_fn(nodes=["A", "B", "C"])
   def constraint_fn(states):
       values = set(states.values())
       return len(values) == 3

   constrained = ConstrainedGraphicalModel(
       base,
       constraints=constraint_fn,
   )

Notes
-----

- ``factors`` is required and must be non-empty. Models are immutable after
  construction; use ``with_factor`` to get a new model with an extra factor.
- ``states`` defines the allowed values for each random variable. The states
  of nodes that are not listed are the values they take in the factors with
  dictionary values.
- ``edges`` can be given explicitly or inferred from the factor scopes.
- The constructor validates the model: every node
  appears in a factor, the factor values are non-negative and use valid
  states, and a list of values has one value per combination of states. It
  raises ``InvalidInputError`` for an inconsistent model.
- See :doc:`model_conversion_io` for UAI file I/O and Bayesian-network to
  Markov-network conversion.
- Simpler examples such as ``two_nodes_mn`` and ``abc_mn`` are usually the
  best starting point for custom models.
