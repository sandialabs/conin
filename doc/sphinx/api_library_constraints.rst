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
   from conin.constraints.library import state_count
   from conin.examples.hidden_markov_model import sticky_hmm

   ten_to_twelve = state_count("h0", at_least=10, at_most=12)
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

A constrained model also takes library constraints as they are. Each method
then writes them in a family it accepts (``"mvr"`` for ``mvr_viterbi``,
``"oracle"`` for ``a_star``, ``"factor_oracle"`` for variable elimination,
``"smoek"`` for ``integer_program`` and ``toulbar2``; see
:data:`~conin.constraints.library.base.FAMILY_PREFERENCE`), so the same model
works with every method that can solve its constraints:

.. testcode::
   :skipif: not toulbar2_available

   cmodel = ConstrainedGraphicalModel(sticky_hmm(), constraints=[ten_to_twelve])
   for method in ["variable_elimination", "a_star", "toulbar2"]:
       results = map_query(cmodel, method=method, evidence=observed)
       print(f"{method:20}", results.solution.states.count("h0"))

.. testoutput::
   :skipif: not toulbar2_available

   variable_elimination 12
   a_star               12
   toulbar2             12

They can be mixed with constraints of a family, if one method accepts them
all; ``cmodel.constraints`` keeps the library constraints as they were given.

Constraints on a sequence
-------------------------

These constrain the states of one node over time. By default the node is
``"H"``, the hidden state of a hidden Markov model; ``node=`` names a node of
a dynamic Bayesian network (``node="W"`` for the nodes ``("W", t)``), and
``time_steps=`` gives the time steps explicitly, e.g. for a Bayesian network
whose nodes are ``("A", 0), ..., ("A", 9)``. Time steps count from the first
one, 0. The state is the first argument; every other option is a keyword.

.. important::

   A window ``start=s, end=e`` is the time steps ``s, s + 1, ..., e - 1``:
   ``end`` is **exclusive**, as in ``range(s, e)``. ``end=None`` (the
   default) is the end of the sequence, and ``start`` defaults to 0.

=================================================  ==========================================================
``state_count(s, at_least=m, at_most=n)``          ``s`` at between ``m`` and ``n`` time steps (either
                                                   bound may be left out)
``state_count(s, exactly=n)``                      ``s`` at exactly ``n`` time steps
``state_occurs(s)``                                ``s`` at one time step or more
``state_never_occurs(s)``                          ``s`` at no time step
``state_at_time(s, time_step=t)``                  ``s`` at time step ``t`` (``-1``: the last one)
``final_state_is(s)``                              ``s`` at the last time step
``forbid_transition(from_state=a, to_state=b)``    never ``a`` at one time step and ``b`` at the next
``occurs_in_window(s, start=i, end=j)``            ``s`` at least once at the time steps ``i, ..., j - 1``
``occurs_only_in_window(s, start=i, end=j)``       ``s`` at no time step outside ``i, ..., j - 1``
``never_occurs_after(s, after_first=r)``           no ``s`` after the first ``r``
``occurs_before(s, before_first=r)``               if ``r`` occurs, ``s`` occurs before the first ``r``
``occurs_after(s, after_first=r)``                 if ``r`` occurs, ``s`` occurs after the first ``r``
``no_repeated_states(states=...)``                 a different state at every time step
``states_in_contiguous_blocks()``                  each state in one block of consecutive time steps
=================================================  ==========================================================

They take the ``"oracle"``, ``"factor_oracle"``, ``"recursive"`` and
``"smoek"`` families, and ``"mvr"`` if they don't depend on the time step
(not ``state_at_time`` with ``time_step >= 0``, nor the windows).
``states_in_contiguous_blocks`` has no smoek form, and ``no_repeated_states``
has one only if it is given the states. The oracle, recursive and MVR
families are for hidden Markov models.

Constraints on several nodes
----------------------------

These work on any model and take the ``"factor_oracle"`` and ``"smoek"``
families:

===========================================================  ==============================================
``count_nodes_in_state(targets, at_least=m, at_most=n)``     between ``m`` and ``n`` of the nodes ``v`` of
                                                             the dict ``targets`` have state
                                                             ``targets[v]`` (or ``exactly=n``)
``all_different(nodes=[...], states=[...])``                 no two of ``nodes`` have the same state
``all_equal(nodes=[...], states=[...])``                     all of ``nodes`` have the same state
===========================================================  ==============================================

.. testcode::

   from conin.constraints.library import all_different
   from conin.examples.markov_network import abc_mn

   differ = all_different(nodes=["A", "B", "C"], states=[0, 1, 2])
   cmodel = ConstrainedGraphicalModel(abc_mn(), constraints=[differ.to("smoek")])
   print(map_query(cmodel, method="variable_elimination").solution.states)

.. testoutput::

   {'A': 0, 'B': 2, 'C': 1}

Combining constraints
---------------------

``And``, ``Or``, ``Xor``, ``Not`` and ``Implies`` (from
``conin.constraints``) combine library constraints into another library
constraint, a :class:`~conin.constraints.Logic`. A combination is written in a family by writing
each part in it and combining them with the family's own combinations (see
"Combining constraints" in :doc:`api_constraints`), so it takes every family
that all its parts take. ``Not`` of a constraint whose negation is again
a library constraint is written as that negation: ``Not(state_count(s,
at_least=k))`` is ``state_count(s, at_most=k - 1)``, which in smoek needs no
binary variable.

.. testcode::

   from conin.constraints import Implies, Not, Or
   from conin.constraints.library import final_state_is, state_occurs

   either = Or(state_count("h0", at_least=13), final_state_is("h1"))
   print(either.families)
   print(Not(state_count("h0", at_least=13)).families)

   ran_then_ended_running = Implies(state_occurs("h1"), final_state_is("h1"))
   cmodel = ConstrainedGraphicalModel(
       sticky_hmm(), constraints=[ran_then_ended_running.to("recursive")])
   print(*map_query(cmodel, method="a_star", evidence=observed).solution.states)

.. testoutput::

   ('oracle', 'factor_oracle', 'recursive', 'mvr', 'smoek')
   ('oracle', 'factor_oracle', 'recursive', 'mvr', 'smoek')
   h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0

The oracle forms of ``Not`` can't prune partial sequences, so A* checks
them only on complete ones. The same functions combine constraints written
for one family (see :doc:`api_constraints`).

Reference
---------

.. automodule:: conin.constraints.library
   :members:
   :imported-members:
