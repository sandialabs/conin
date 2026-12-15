Sampling, Learning and Other Queries
====================================

Sampling
--------

The unconstrained samplers, ``DBNSampler``, rejection sampling and ``mcem``
take an ``rng`` argument (``None``, a seed or a ``numpy.random.Generator``; see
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

MVR sampling (torch):

.. autofunction:: conin.algorithms.sampling.mvr.ffbs.mvr_sample

.. autofunction:: conin.algorithms.sampling.mvr.stopped_sampling.mvr_stopped_sample

Learning
--------

``supervised_learning``, ``mcem``, ``convert_to_simulations`` and
``add_unknowns`` (``conin.algorithms.learning``) are documented in :doc:`hmm_learning`.
The learners return a ``LearningResults``:

.. automodule:: conin.algorithms.learning.results
   :no-members:

.. autoclass:: conin.algorithms.learning.results.LearningResults

.. autodata:: conin.algorithms.learning.results.LEARNING_TERMINATION_CONDITIONS
   :no-value:

The MVR learning algorithms (torch):

.. autofunction:: conin.algorithms.learning.mvr.baum_welch.mvr_forward_backward

.. autofunction:: conin.algorithms.learning.mvr.baum_welch.mvr_baum_welch

.. autofunction:: conin.algorithms.learning.mvr.generalized_em.mvr_generalized_em

Other queries
-------------

The satisfaction probability and first satisfaction time of MVR constraints
(torch):

.. autofunction:: conin.algorithms.other_queries.mvr.sat_prob.mvr_satisfaction_probability

.. autofunction:: conin.algorithms.other_queries.mvr.sat_time.mvr_satisfaction_time
