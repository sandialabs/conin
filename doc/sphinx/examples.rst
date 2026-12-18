Examples
========

The ``conin.examples`` modules build small models for each model type, which
the documentation and the tests use.  Each builder returns the model: a
:class:`~conin.graphical_models.DiscreteMarkovNetwork`,
:class:`~conin.graphical_models.DiscreteBayesianNetwork`,
:class:`~conin.graphical_models.DynamicDiscreteBayesianNetwork` or
:class:`~conin.graphical_models.HiddenMarkovModel`, or a
:class:`~conin.constrained_models.ConstrainedGraphicalModel` of one of them.
The suffix of a builder's name (``_mn``, ``_bn``, ``_dbn``, ``_hmm``) is the
type of its model, and its docstring gives the MAP solution.

A constrained example is one builder whose ``family`` argument chooses how
the constraint is written: ``"library"`` (the default) uses a ready-made
constraint of :doc:`api_library_constraints`, which every method can use, and
``"pyomo"`` and ``"toulbar2"`` write it by hand for those backends:

.. testcode::

   from conin import map_query
   from conin.examples import families
   from conin.examples.markov_network import abc_all_different_mn

   print(families(abc_all_different_mn))
   model = abc_all_different_mn()
   print(map_query(model, method="variable_elimination").solution.states)

.. testoutput::

   ['library', 'pyomo', 'toulbar2']
   {'A': 0, 'B': 2, 'C': 1}

The examples construct native CONIN models; see :doc:`backends` for the
packages and solvers each constraint family and method needs.

.. autofunction:: conin.examples.families

Markov networks
---------------

.. automodule:: conin.examples.markov_network
   :members:

Bayesian networks
-----------------

.. automodule:: conin.examples.bayesian_network
   :members:

Dynamic Bayesian networks
-------------------------

.. automodule:: conin.examples.dynamic_bayesian_network
   :members:

Hidden Markov models
--------------------

.. automodule:: conin.examples.hidden_markov_model
   :members:
