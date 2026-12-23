Sampling, Learning and Other Queries
====================================

Sampling
--------

The unconstrained samplers, ``DBNSampler``, rejection sampling and
``learn(method="mcem")`` take an ``rng`` argument (``None``, a seed or a ``numpy.random.Generator``; see
:func:`conin.util.as_rng`) and never use NumPy's global random state; the torch
MVR samplers take a ``torch.Generator`` (``generator``).

.. autofunction:: conin.util.as_rng

.. autofunction:: conin.algorithms.sampling.unconstrained.generate_hidden

.. autofunction:: conin.algorithms.sampling.unconstrained.generate_hidden_until_state

.. autofunction:: conin.algorithms.sampling.unconstrained.generate_observed_from_hidden

.. autofunction:: conin.algorithms.sampling.unconstrained.generate_observed

.. autoclass:: conin.algorithms.sampling.unconstrained.DBNSampler
   :members:
   :show-inheritance:

.. autofunction:: conin.algorithms.sampling.oracle.rejection_sample_hidden

MVR sampling (torch). The keyword options of the MVR samplers and queries
below are validated as the method options are (:mod:`conin.options`): an
unknown keyword raises ``TypeError`` and a value of the wrong type or out of
range ``InvalidInputError``.

.. autofunction:: conin.algorithms.sampling.mvr.ffbs.mvr_sample

.. autofunction:: conin.algorithms.sampling.mvr.stopped_sampling.mvr_stopped_sample

Learning
--------

``learn``, ``supervised_learning``, ``convert_to_simulations`` and
``add_unknowns`` (``conin.algorithms.learning``) are documented in :doc:`hmm_learning`.
``learn`` returns a ``LearningResults``:

.. automodule:: conin.algorithms.learning.results
   :no-members:

.. autoclass:: conin.algorithms.learning.results.LearningResults

.. autodata:: conin.algorithms.learning.results.LEARNING_TERMINATION_CONDITIONS
   :no-value:

.. _learning-options:

Learning options
^^^^^^^^^^^^^^^^

The options of each ``learn`` method, as keywords or as one object
(``learn(..., options=conin.options.MCEMLearnOptions(...))``); see
:mod:`conin.options`. An unknown option raises ``TypeError`` and a value of
the wrong type or out of range ``InvalidInputError``.

``mvr_baum_welch`` (``MVRBaumWelchLearnOptions``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. options-table:: conin.options.MVRBaumWelchLearnOptions

``mvr_generalized_em`` (``MVRGeneralizedEMLearnOptions``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. options-table:: conin.options.MVRGeneralizedEMLearnOptions

``mcem`` (``MCEMLearnOptions``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. options-table:: conin.options.MCEMLearnOptions

The constrained posterior that ``mvr_baum_welch`` is built on (torch):

.. autofunction:: conin.algorithms.learning.mvr.baum_welch.mvr_forward_backward

Other queries
-------------

The satisfaction probability and first satisfaction time of MVR constraints
(torch):

.. autofunction:: conin.algorithms.other_queries.mvr.sat_prob.mvr_satisfaction_probability

.. autofunction:: conin.algorithms.other_queries.mvr.sat_time.mvr_satisfaction_time
