Constraint Library
==================

``conin.constraints.library`` has ready-made constraints for common
knowledge: how often a state occurs, when, in which order, which transitions
are forbidden, and how several nodes relate. Pass them to a constrained model
as they are; every method that can solve them then uses them, so the model
works with ``map_query`` whatever ``method`` you choose:

.. testcode::

   from conin import ConstrainedGraphicalModel, map_query
   from conin.constraints.library import state_count
   from conin.examples.hidden_markov_model import sticky_hmm

   ten_to_twelve = state_count("h0", at_least=10, at_most=12)
   cmodel = ConstrainedGraphicalModel(sticky_hmm(), constraints=[ten_to_twelve])

   observed = ["o0"] * 15
   for method in ["variable_elimination", "a_star"]:
       results = map_query(cmodel, method=method, evidence=observed)
       print(f"{method:20}", results.solution.states.count("h0"))

.. testoutput::

   variable_elimination 12
   a_star               12

The same model works with ``integer_program`` and ``toulbar2`` (with a MIP
solver or pytoulbar2 installed) and with ``mvr_viterbi`` (with torch):

.. testcode::
   :skipif: not (toulbar2_available and torch_available)

   for method in ["toulbar2", "mvr_viterbi"]:
       results = map_query(cmodel, method=method, evidence=observed)
       print(f"{method:20}", results.solution.states.count("h0"))

.. testoutput::
   :skipif: not (toulbar2_available and torch_available)

   toulbar2             12
   mvr_viterbi          12

Library constraints can be mixed with constraints you write yourself (see
:doc:`api_constraints`), and combined with ``And``, ``Or``, ``Xor``, ``Not``
and ``Implies`` (below). A few constraints can't be used by every method:
``states_in_contiguous_blocks`` has no linear form, so ``integer_program``
and ``toulbar2`` can't use it, and constraints that depend on the time step
(``state_at_time`` and the windows) have no automaton for ``mvr_viterbi``.
A method that can't use a constraint says so, and names the constraint.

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

These work on any model, with the methods that take ``"factor_oracle"``
or ``"smoek"`` constraints (all but ``mvr_viterbi``):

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
   cmodel = ConstrainedGraphicalModel(abc_mn(), constraints=[differ])
   print(map_query(cmodel, method="variable_elimination").solution.states)

.. testoutput::

   {'A': 0, 'B': 2, 'C': 1}

Combining constraints
---------------------

``And``, ``Or``, ``Xor``, ``Not`` and ``Implies`` (from
``conin.constraints``) combine library constraints into another library
constraint, which works with every method that all its parts work with.
``Not`` of a constraint whose negation is again a library constraint is
written as that negation: ``Not(state_count(s, at_least=k))`` is
``state_count(s, at_most=k - 1)``.

.. testcode::

   from conin.constraints import Implies, Or
   from conin.constraints.library import final_state_is, state_occurs

   ran_then_ended_running = Implies(state_occurs("h1"), final_state_is("h1"))
   either = Or(state_count("h0", at_least=13), final_state_is("h1"))
   for constraint in [ran_then_ended_running, either]:
       cmodel = ConstrainedGraphicalModel(sticky_hmm(), constraints=[constraint])
       results = map_query(cmodel, method="a_star", evidence=observed)
       print(*results.solution.states)

.. testoutput::

   h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0
   h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0 h0

They also combine library constraints with constraints you write yourself:
``Or(my_smoek_constraint, final_state_is("h1"))`` is a smoek constraint.

Advanced: choosing the form
---------------------------

Each method writes a library constraint in a constraint family that its
representation accepts (``"mvr"`` for ``mvr_viterbi``, ``"oracle"`` for
``a_star``, ``"factor_oracle"`` for variable elimination, ``"smoek"`` for
``integer_program`` and ``toulbar2``; see
:data:`~conin.constraints.library.base.FAMILY_PREFERENCE`). Its
``families`` attribute lists the families it can be written in, and
``to(family)`` writes it in one, for code that needs a constraint of a
given family; ``a_star`` with ``to("recursive")``, for example, uses
recursive A* search instead of oracles.

Reference
---------

.. automodule:: conin.constraints.library
   :members:
   :imported-members:
