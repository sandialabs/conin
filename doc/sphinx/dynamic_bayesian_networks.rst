Creating a Dynamic Discrete Bayesian Network
============================================

This page describes how to create a ``DynamicDiscreteBayesianNetwork`` instance using
``DiscreteCPD`` objects.
``DynamicDiscreteBayesianNetwork`` represents a two-slice dynamic Bayesian
network whose conditional probability distributions can reference the symbolic
time variable ``t``. Create a ``TimeIndex`` for ``t``, use it to
define the CPDs, and pass the same object to the constructor, which also
requires a non-empty list of CPDs and at least one of ``states`` or
``dynamic_states``.

Dynamic Bayesian networks
-------------------------

The simplest example is ``simple0_dbn``, which contains one dynamic node
with an initial distribution and one transition CPD.

.. testcode::

   from conin import DynamicDiscreteBayesianNetwork, DiscreteCPD
   from conin.graphical_models import TimeIndex

   t = TimeIndex()

   z_start = DiscreteCPD(node=("Z", 0), values=[0.5, 0.5])
   z_transition = DiscreteCPD(
       node=("Z", t),
       parents=[("Z", t - 1)],
       values={0: [0.7, 0.3], 1: [0.8, 0.2]},
   )

   dbn = DynamicDiscreteBayesianNetwork(
       dynamic_states={"Z": [0, 1]}, cpds=[z_start, z_transition], t=t
   )

The constructor validates the network: every CPD must use static nodes and
``(dynamic node, time)`` pairs, and the network is unrolled over its first
time steps (until every CPD template applies, plus one) and the unrolled
Bayesian network is checked: every dynamic node needs exactly one CPD at every time step (here
``("Z", 0)`` has its own CPD, and the template covers the later times), the
distributions must sum to 1 and the CPDs must have no cycle. It raises
``InvalidInputError`` otherwise.

The ``simple1_dbn`` example introduces two dynamic nodes:

.. testcode::

   from conin import DynamicDiscreteBayesianNetwork, DiscreteCPD
   from conin.graphical_models import TimeIndex

   t = TimeIndex()

   cpd_start_a = DiscreteCPD(node=("A", 0), values=[0.9, 0.1])
   cpd_start_b = DiscreteCPD(
       node=("B", t),
       parents=[("A", t)],
       values={0: [0.2, 0.8], 1: [0.9, 0.1]},
   )
   cpd_trans_a = DiscreteCPD(
       node=("A", t),
       parents=[("A", t - 1)],
       values={0: [0.2, 0.8], 1: [0.9, 0.1]},
   )

   dbn = DynamicDiscreteBayesianNetwork(
       dynamic_states={"A": [0, 1], "B": [0, 1]},
       cpds=[cpd_start_a, cpd_start_b, cpd_trans_a],
       t=t,
   )

Queries
-------

A query on a dynamic Bayesian network is answered on the network unrolled over
the time steps ``0..stop``. Without ``stop``, the last time step is the latest
one in the evidence (and in the ``variables`` of a marginal MAP query), and at
least ``1``:

.. testcode::

   from conin import map_query
   from conin.examples.dynamic_bayesian_network import simple1_dbn

   dbn = simple1_dbn()
   evidence = {("B", t): 0 for t in range(4)}
   results = map_query(dbn, method="variable_elimination", evidence=evidence)
   print([results.solution.states["A", t] for t in range(4)])

.. testoutput::

   [0, 1, 0, 1]

Constrained dynamic Bayesian networks
-------------------------------------

``ConstrainedGraphicalModel`` wraps a base dynamic Bayesian
network together with a list of constraints. The examples in
``conin.examples.dynamic_bayesian_network`` use the same decorators as the
other model families.

The Pyomo and Toulbar2 examples require their respective solver backends. Oracle
constraints with ``nodes`` (``FactorOracleConstraint``) are converted into auxiliary CPDs during supported
inference workflows.

Pyomo constraints
^^^^^^^^^^^^^^^^^

``simple1_steady_dbn(family="pyomo")`` requires the values of ``A`` and ``B``
to stay fixed across the first two time steps:

.. testcode::

   import pyomo.environ as pyo
   from conin import (
       pyomo_constraint_fn,
       ConstrainedGraphicalModel,
   )
   from conin.examples.dynamic_bayesian_network import simple1_dbn

   base = simple1_dbn()

   @pyomo_constraint_fn()
   def constraints(model):
       model.c = pyo.ConstraintList()
       model.c.add(model.V("A", 0, 0) == model.V("A", 1, 0))
       model.c.add(model.V("B", 0, 0) == model.V("B", 1, 0))

   constrained = ConstrainedGraphicalModel(
       base,
       constraints=constraints,
   )

Toulbar2 constraints
^^^^^^^^^^^^^^^^^^^^

``simple1_steady_dbn(family="toulbar2")`` expresses the same condition with
Toulbar2:

.. testcode::

   from conin import (
       toulbar2_constraint_fn,
       ConstrainedGraphicalModel,
   )
   from conin.examples.dynamic_bayesian_network import simple1_dbn

   base = simple1_dbn()

   @toulbar2_constraint_fn()
   def constraints(model):
       model.AddGeneralizedLinearConstraint(
           [model.V("A", 0, 0), model.V("A", 1, 0, coef=-1)],
           "==",
           0,
       )
       model.AddGeneralizedLinearConstraint(
           [model.V("B", 0, 0), model.V("B", 1, 0, coef=-1)],
           "==",
           0,
       )

   constrained = ConstrainedGraphicalModel(
       base,
       constraints=constraints,
   )

Oracle constraints with node scoping
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``simple1_steady_dbn()`` uses ready-made ``all_equal`` constraints (see
:doc:`api_library_constraints`). Written by hand as an oracle constraint, the
condition is a constraint over a generated set of nodes. The ``data`` of a DBN unrolled over ``start..stop`` has
``data.start``, ``data.stop`` and ``data.T = list(range(start, stop + 1))``
for every backend (and for ``is_feasible``):

.. testcode::

   from conin import (
       oracle_constraint_fn,
       ConstrainedGraphicalModel,
   )
   from conin.examples.dynamic_bayesian_network import simple1_dbn

   base = simple1_dbn()

   def nodes(data):
       for t in data.T:
           yield ("A", t)
           yield ("B", t)

   @oracle_constraint_fn(nodes=nodes)
   def constraints(states):
       return states["A", 0] == states["A", 1] and states["B", 0] == states["B", 1]

   constrained = ConstrainedGraphicalModel(
       base,
       constraints=constraints,
   )

Notes
-----

- ``cpds`` is required and must be non-empty, and at least one of ``states``
  and ``dynamic_states`` must be non-empty.
- ``dynamic_states`` lists the state space for time-indexed variables.
- ``t`` is a symbolic ``TimeIndex`` used when declaring repeated CPDs.
  Pass the same object that the CPDs use to the constructor; it is available
  afterwards as ``dbn.t``.
- See :doc:`model_conversion_io` for unrolling dynamic Bayesian networks into
  static Bayesian networks.
- Simpler models such as ``simple0_dbn`` and ``simple1_dbn`` are
  better documentation examples than the larger weather_dbn model.
