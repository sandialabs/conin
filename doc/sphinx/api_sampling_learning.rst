Sampling, Learning and Other Queries
====================================

Sampling
--------

``sample(model, method=..., num_samples=..., evidence=..., stop=...)`` draws
samples with one of the methods below, as ``map_query`` solves MAP queries
(:mod:`conin.algorithms.sampling.query`). Without ``method``, the model and its
constraints choose one (:func:`~conin.algorithms.sampling.default_method`), and
``results.method`` says which.  Every method takes ``rng``
(``None``, a seed or a ``numpy.random.Generator``; see
:func:`conin.util.as_rng`) and never uses NumPy's global random state.

.. autofunction:: conin.algorithms.sampling.sample

.. autofunction:: conin.algorithms.sampling.default_method

.. autofunction:: conin.util.as_rng

``sample`` returns a ``SampleResults``:

.. automodule:: conin.algorithms.sampling.results
   :no-members:

.. autoclass:: conin.algorithms.sampling.results.SampleResults
   :members: states

.. autoclass:: conin.algorithms.sampling.results.Sample

.. autodata:: conin.algorithms.sampling.results.SAMPLE_TERMINATION_CONDITIONS
   :no-value:

.. _sampling-options:

Sampling options
^^^^^^^^^^^^^^^^

The options of each ``sample`` method, as keywords or as one object
(``sample(..., options=conin.options.RejectionSampleOptions(...))``); see
:mod:`conin.options`. An unknown option raises ``TypeError`` and a value of
the wrong type or out of range ``InvalidInputError``.

``forward`` (``ForwardSampleOptions``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. options-table:: conin.options.ForwardSampleOptions

``ffbs`` (``FFBSSampleOptions``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. options-table:: conin.options.FFBSSampleOptions

``rejection`` (``RejectionSampleOptions``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. options-table:: conin.options.RejectionSampleOptions

``mvr_ffbs`` (``MVRFFBSSampleOptions``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. options-table:: conin.options.MVRFFBSSampleOptions

Stopped sampling
^^^^^^^^^^^^^^^^

The MVR stopped sampler (torch) draws paths that stop when a constraint
first holds; it takes a ``torch.Generator`` (``generator``).  Its keyword
options, and those of the MVR queries below, are validated as the method
options are (:mod:`conin.options`): an unknown keyword raises ``TypeError``
and a value of the wrong type or out of range ``InvalidInputError``.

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
