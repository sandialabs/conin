Constraint Library
==================

``conin.constraints.library`` has ready-made constraints that are written
once and work in every constraint family that can state them. Each function
returns a :class:`~conin.constraints.library.LibraryConstraint`, a
description of the constraint; its ``to(family)`` method writes it as a
constraint of that family, and its ``families`` attribute lists the families
it can be written in:

.. testcode::

   from conin import ConstrainedGraphicalModel, map_query
   from conin.constraints.library import count
   from conin.examples.hidden_markov_model import sticky_hmm

   ten_to_twelve = count("h0", 10, 12)
   print(ten_to_twelve.families)

   observed = ["o0"] * 15
   for family, method in [("smoek", "variable_elimination"),
                          ("oracle", "a_star"), ("recursive", "a_star")]:
       cmodel = ConstrainedGraphicalModel(sticky_hmm(),
                                          constraints=[ten_to_twelve.to(family)])
       results = map_query(cmodel, method=method, evidence=observed)
       print(f"{family:9}", results.solution.states.count("h0"))

.. testoutput::

   ('oracle', 'factor_oracle', 'recursive', 'mvr', 'smoek')
   smoek     12
   oracle    12
   recursive 12

The MVR form is solved by ``mvr_viterbi``, which needs torch:

.. testcode::
   :skipif: not torch_available

   cmodel = ConstrainedGraphicalModel(sticky_hmm(),
                                      constraints=[ten_to_twelve.to("mvr")])
   results = map_query(cmodel, method="mvr_viterbi", evidence=observed)
   print(results.solution.states.count("h0"))

.. testoutput::
   :skipif: not torch_available

   12

A ``"smoek"`` constraint also works with the methods that take ``"pyomo"``
and ``"toulbar2"`` constraints (``integer_program`` and ``toulbar2``), so the
library doesn't write those two families itself.

Constraints on a sequence
-------------------------

These constrain the states of one node over time. By default the node is
``"H"``, the hidden state of a hidden Markov model; ``node=`` names a node of
a dynamic Bayesian network (``node="W"`` for the nodes ``("W", t)``), and
``times=`` gives the time steps explicitly, e.g. for a Bayesian network whose
nodes are ``("A", 0), ..., ("A", 9)``. Time steps count from the first one,
0, and windows are half-open, ``[lower, upper)``.

==========================================  ===============================================
``count(s, lb, ub)``                        ``s`` at between ``lb`` and ``ub`` time steps
``at_least(s, n)``, ``at_most(s, n)``,      ``s`` at ``n`` or more, ``n`` or fewer, exactly
``exactly(s, n)``                           ``n`` time steps
``appears(s)``, ``never(s)``                ``s`` at some time step, at none
``state_at(s, t)``, ``final_state(s)``      ``s`` at time step ``t``, at the last one
``forbid_transition(a, b)``                 never ``a`` followed by ``b``
``only_in_window(s, lower, upper)``         ``s`` only at the steps ``lower..upper-1``
``in_window(s, lower, upper)``              ``s`` at least once at the steps ``lower..upper-1``
``always_before(a, b)``                     no ``a`` after the first ``b``
``always_after(a, b)``                      no ``a`` before the last ``b``
``once_before(a, b)``                       if ``b`` occurs, ``a`` occurs before it
``once_after(a, b)``                        if ``b`` occurs, ``a`` occurs after its first
                                            occurrence
``distinct(states)``                        a different state at every time step
``contiguous()``                            each state in one block of time steps
==========================================  ===============================================

They take the ``"oracle"``, ``"factor_oracle"``, ``"recursive"`` and
``"smoek"`` families, and ``"mvr"`` if they don't depend on the time step
(not ``state_at`` with ``t >= 0``, nor the windows). ``contiguous`` has no
smoek form, and ``distinct`` has one only if it is given the states. The
oracle, recursive and MVR families are for hidden Markov models.

Constraints on several nodes
----------------------------

These work on any model and take the ``"factor_oracle"`` and ``"smoek"``
families:

=================================  ================================================
``count_nodes(targets, lb, ub)``   between ``lb`` and ``ub`` of the nodes ``v`` of
                                   the dict ``targets`` have state ``targets[v]``
``all_different(nodes, states)``   no two of ``nodes`` have the same state
``all_equal(nodes, states)``       all of ``nodes`` have the same state
=================================  ================================================

.. testcode::

   from conin.constraints.library import all_different
   from conin.examples.markov_network import abc_mn

   differ = all_different(["A", "B", "C"], [0, 1, 2])
   cmodel = ConstrainedGraphicalModel(abc_mn(), constraints=[differ.to("smoek")])
   print(map_query(cmodel, method="variable_elimination").solution.states)

.. testoutput::

   {'A': 0, 'B': 2, 'C': 1}

Combining constraints
---------------------

``all_of``, ``any_of``, ``one_of`` (exactly one), ``negate`` and ``implies``
combine library constraints into another library constraint; ``a & b``,
``a | b``, ``a ^ b`` and ``~a`` are the same as the first four. A
combination is written in a family by writing each part in it, so it takes
the families that all its parts take, except smoek:

- ``all_of`` takes smoek when its parts do;
- ``negate`` takes smoek when the negation of its part is again a library
  constraint with a smoek form: ``~at_least(s, k)`` is ``at_most(s, k - 1)``,
  ``~at_most(s, k)`` is ``at_least(s, k + 1)``, and ``~any_of(a, b)`` is
  ``all_of(~a, ~b)``;
- ``any_of`` and ``one_of`` have no smoek form (a linear disjunction needs an
  auxiliary variable, see :doc:`disjunctive_constraints`).

.. testcode::

   from conin.constraints.library import appears, at_least, final_state, implies

   ran = appears("h1")
   either = at_least("h0", 13) | final_state("h1")
   print(either.families)
   print((~at_least("h0", 13)).families)

   cmodel = ConstrainedGraphicalModel(
       sticky_hmm(), constraints=[implies(ran, final_state("h1")).to("recursive")])
   print(*map_query(cmodel, method="a_star", evidence=observed).solution.states)

.. testoutput::

   ('oracle', 'factor_oracle', 'recursive', 'mvr')
   ('oracle', 'factor_oracle', 'recursive', 'mvr', 'smoek')
   h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0

The oracle forms of ``negate`` can't prune partial sequences, so A* checks
them only on complete ones. To combine constraints written for one family,
use that family's tools instead (a predicate for oracles, ``mvr_and`` and
``mvr_or`` for MVRs).

Reference
---------

.. automodule:: conin.constraints.library
   :members:
   :imported-members:
