Architecture and Design Notes
=============================

This page is for contributors. It describes how ``conin`` is organised and
records design decisions that are not obvious from the code.

Package layout
--------------

``conin``
   The top-level public API, ``conin.__all__`` (see :doc:`api_conin`): the
   names most code needs, re-exported from the subpackages below. Functions
   specific to one model type (the HMM samplers, learning and inference
   functions, ``partial_is_feasible``) stay in their subpackages.
   ``conin/tests/test_public_api.py`` pins the list.
``conin.graphical_models``
   Unconstrained, immutable models (``DiscreteMarkovNetwork``,
   ``DiscreteBayesianNetwork``, ``DynamicDiscreteBayesianNetwork``,
   ``HiddenMarkovModel``) and the conversions between them.
``conin.constraints``
   Constraint containers. Each class declares a ``family`` (``"pyomo"``,
   ``"toulbar2"``, ``"smoek"``, ``"oracle"``, ``"factor_oracle"``,
   ``"recursive"``, ``"mvr"``) and holds no backend logic.
``conin.constrained_models``
   ``ConstrainedGraphicalModel(model, constraints=(), *, data=None)``: an
   immutable pair of a model and a tuple of constraints, plus application
   data. The constraints can belong to several families if one
   representation accepts all of them (``constraint_families``). One class wraps every model type; its ``model_type`` is
   the model class the representations are registered under.
``conin.representations``
   The registry and the representations built from a constrained model, one
   subpackage per backend (``pyomo``, ``toulbar2``, ``variable_elimination``,
   ``matvec``, ``oracle``, ``recursive``, ``mvr``).
``conin.algorithms``
   The algorithms. ``conin.algorithms.map``,
   ``conin.algorithms.learning`` and ``conin.algorithms.sampling`` are each
   organised by representation (``unconstrained``, ``pyomo``, ``toulbar2``,
   ``variable_elimination``, ``oracle``, ``recursive``, ``mvr``);
   in ``conin.algorithms.map``, the public ``map_query`` calls
   ``full_map.fmap_query``, or ``marginal_map.mmap_query`` when query
   variables are given, and what the two share is beside them (``results``,
   ``query_checks``, whose ``run_query`` has the steps of a query, and
   ``variable_elimination``);
   ``conin.algorithms.other_queries.mvr`` has the MVR satisfaction
   probability and first satisfaction time queries;
   ``conin.algorithms.scoring`` scores assignments (``log_potential``,
   ``log_probability``), and ``conin.algorithms.feasibility`` checks them
   against the constraints (``is_feasible``, dispatched on the wrapped
   model and then on each constraint's class, and ``partial_is_feasible``
   for constrained HMMs). ``conin.algorithms.results`` is the base of every result. ``conin.algorithms.util`` holds the code they
   share (the torch MVR kernels and variable elimination). ``map_query`` and ``log_probability_query``
   are the entry points: one public function per task, which takes
   ``method=`` and the method's options, checks the query, runs the private
   algorithm and finishes its results (so every method gives the same
   guarantees). The algorithms themselves are private. (``mvr_marginal_map``
   is still public, until it is a method of ``map_query``; learning and
   sampling are to follow the same pattern.)
``conin.io``
   File I/O (UAI, CFN, JSON, BIF), all implemented in CONIN.
``conin.examples``
   The example factories used by the docs and the tests.
``conin.util``, ``conin.exceptions``
   Small shared helpers. ``conin.util.pgmpy`` converts models between pgmpy
   and CONIN (``convert_pgmpy_to_conin``, ``convert_conin_to_pgmpy_bn``/``_mn``);
   it is the only code that uses pgmpy, nothing else in CONIN imports it, and
   it imports pgmpy only when a converter is called.

Layering
--------

- ``util``, ``exceptions``, ``config`` and ``options`` are the bottom layer: they import
  nothing from the packages above them.
- ``graphical_models`` and ``constraints`` sit above them and do not import
  each other (``constraints`` does not import the models).
- ``constrained_models``, ``representations`` and ``io`` form the model
  layer. They import each other (``constrained_models`` imports the
  representation registry, the toulbar2 representations import ``io``, and
  ``io`` builds constrained models), which is why the registry imports its
  builders on first use.
- The ``algorithms`` packages sit above the model layer, in the order
  ``util``, ``results``, ``feasibility``, ``scoring``, ``map``, ``other_queries``,
  ``sampling``, ``learning``: each imports only the ones before it. ``examples`` and the
  ``algorithms`` package itself (which imports all of them) come next, and
  the top-level ``conin`` package, which re-exports the public API, is
  above everything. ``util.pgmpy`` sits with ``examples``: it imports the
  models, and nothing imports it.
- There are no module-level import cycles between modules. A conin module is
  imported inside a function only if it needs torch (the MVR algorithms and
  ``algorithms.util.mvr_kernels``); other function-level imports are of
  optional dependencies (torch, pgmpy).
- ``import conin`` must not import torch or pgmpy (pgmpy imports torch, and
  takes several seconds to import). The MVR packages export their
  algorithms through a lazy module ``__getattr__``, and ``conin.util.pgmpy``
  imports pgmpy inside the converters.
- ``conin/tests/test_layering.py`` checks these rules; its ``LAYERS`` table
  is the authoritative layer order, and a new package must be added to it.
- Tests follow the same layers, so that each package's tests check that
  package: the tests in ``<package>/tests`` import what their package may
  import, plus the packages that build their inputs (``graphical_models``,
  ``constrained_models``, ``io`` and ``conin.examples``) and
  ``conin.tests.optional``. A test that needs an algorithm from a higher
  layer is usually checking two things: check what the package itself
  produces instead (compare a loaded file's tables with the original, or a
  representation's factors or model, rather than their MAP solutions). A
  test that is about an algorithm lives with that algorithm, and the few
  tests that check packages together on purpose live in ``conin/tests``.
  Test helpers shared across layers live in the tests of the lowest layer
  that uses them (``conin/graphical_models/tests/random_cases.py``,
  ``conin/constraints/mvr/tests/mvr_builders.py``,
  ``conin/io/tests/renaming.py``, ``conin/examples/tests/builders.py``).

Representations and dispatch
----------------------------

- Builders are registered with ``@register_representation(kind, model_type,
  families)``. The registry is the single source of truth for which
  ``(kind, model type, constraint family)`` combinations work, and a
  constrained model accepts a constraint family only if some builder is
  registered for it. Supporting a new family or model means registering a
  builder.
- Library constraints (``conin.constraints.library``) have the pseudo-family
  ``"library"``, for which no builder is registered: a constrained model
  keeps them as they were given, and ``representation(kind)`` writes each
  one in the first family of ``FAMILY_PREFERENCE`` that it takes and the
  ``kind`` builder accepts, before it calls the builder. Builders therefore
  only see constraints of registered families.
- There is one constrained model class, ``ConstrainedGraphicalModel``. Its
  ``model_type`` is the nearest class in ``type(model).__mro__`` with a
  registered builder, so a subclass of a model class uses the builders of
  that class. Queries wrap bare models in it
  (``ConstrainedGraphicalModel.ensure``), and ``model.representation(kind)``
  is ``ConstrainedGraphicalModel(model).representation(kind)`` (the class
  registers itself in ``conin.graphical_models.base``, the layer below).
  Code that depends on the model type dispatches on ``cmodel.model``. A new
  model type needs a ``GraphicalModel`` subclass and registered builders,
  and no list to edit.
- Each backend has one function that applies the constraints of a family
  (e.g. ``apply_toulbar2_constraints`` and
  ``apply_variable_elimination_constraints``). Each passes ``apply_constraints``
  (``conin.representations.base``) a table from family to applier;
  ``apply_constraints`` applies the constraints family by family and
  rejects unsupported families with one message. The smoek translators all start from ``build_smoek_model``.
- The DBN and HMM representations of every backend get ``start``, ``stop``,
  ``time_steps`` and their constraint-``data`` time fields from the mixins in
  ``conin.representations.unrolled``, so the backends cannot drift apart.
- ``map_query`` (and ``log_probability_query``) normalise the model (bare
  models are wrapped as ``ConstrainedGraphicalModel(model)``; pgmpy models are rejected),
  map the method to a representation kind (one table for both queries,
  ``conin.representations.methods``), build the representation with its
  structure parameters, and dispatch with ``ovld`` on the representation
  class. The factor backends have one solver each (``_solve_pyomo``,
  ``_solve_toulbar2``, ``_solve_variable_elimination``, and
  ``_solve_mmap_minlp`` for marginal MAP), registered on the
  backend's base representation class for MN, BN and DBN; their HMM
  representations are solved as the unrolled DBN by ``solve_unrolled_hmm``
  (``conin.algorithms.map.full_map.hmm_results``). Network flow, Viterbi, A*,
  recursive A* and the MVR Viterbi have their own overloads. A* and
  recursive A* are thin wrappers around one search
  (``conin.algorithms.map.full_map.hmm_a_star``), which sees the constraints
  through a search state (``initial``, ``update``, ``feasible_partial``,
  ``feasible``); for oracle constraints the state is the prefix itself, so no
  prefixes are merged.
- Every MAP result is a ``MapQueryResults``
  (``conin.algorithms.map.results``) of ``MapSolution`` objects, for
  every method; it and the learners' ``LearningResults`` are frozen
  subclasses of ``conin.algorithms.results.AlgorithmResults``, which derives
  the status from the termination condition and lets each subclass reject
  the conditions (and condition/answer combinations) it cannot have. What
  only one method reports is a field of a subclass defined next to that
  method (``IntegerProgramResults.cut_stats`` in ``map.full_map.pyomo``,
  ``NetworkFlowSolution.variables``, ``MvrViterbiSolution.augmented``), so
  the shared classes name nothing backend-specific and the import goes from
  the method to ``map.results``, never back.
- Results are made once. A solver or search returns a mutable
  ``RawMapResults`` (internal), which the layers above it shape in place
  (labels, ``states`` keyed by time, evidence, node order), and one function,
  ``finish`` in ``map.results``, makes the frozen ``MapQueryResults``:
  it scores the solutions with the scorer it is given, drops those of
  probability zero and settles the termination condition.  ``finish`` knows
  only what every MAP method reports (solutions, condition, message,
  ``solve_time``, ``num_requested``, the classes to make); what a method
  alone knows (its labels, its limits, its solver's termination) stays in
  the method.  ``conin/algorithms/map/tests/test_results_built_once.py``
  fails if library code outside ``map/results.py`` builds a
  ``MapQueryResults``, a ``MapSolution`` or a subclass directly.
  ``log_potential`` is computed from the assignment by
  ``conin.algorithms.scoring`` (``model_scorer`` for an MN, BN or DBN,
  ``hmm_scorer`` for an HMM), never read from a solver objective, so it is
  the same for every method. This is why the method table is in ``conin.representations``
  rather than ``conin.algorithms.map``: ``conin.algorithms.scoring``
  imports it, and ``conin.algorithms.map`` imports
  ``conin.algorithms.scoring``.
- Argument names: the generic queries (``map_query``,
  ``log_probability_query``) take ``evidence=`` for every model type,
  including the observations of an HMM. The HMM-specific functions
  (the MVR algorithms, ``is_feasible``, ``log_probability`` and
  ``log_potential``) take ``observed``, and the MVR learners, which take
  several sequences, take ``observations``.
- Structure parameters (``start``/``stop`` for DBNs and HMMs,
  ``x_binary``/``y_binary`` for network flow) are build arguments. Per-query
  inputs (evidence, ``variables``, solver options, toulbar2's ``verbose``,
  ``write_uai_file``) are ``create_model()`` or algorithm options, and
  ``create_model()`` does not change the representation, so one
  representation can serve several queries.
- The query is checked once, by ``run_query``
  (``conin.algorithms.map.query_checks``), for ``fmap_query`` and
  ``mmap_query``: it checks the evidence and the query variables against
  the model (unrolled over ``start..stop``) and builds a ``MAPQueryData``
  (``conin.representations.query``) in which every node is evidence, a
  query variable or a nuisance variable, with the observations of an HMM as
  the evidence ``{("E", t): label}``. The factor representations'
  ``create_model()`` and the solvers use it as it is and check nothing, so
  every method rejects a bad query with the same ``InvalidInputError``.
- Constraint functions see the constrained model's ``data``: a shallow copy
  with the backend's fields set (``conin.util.constraint_data``). The time
  fields are the same everywhere: ``start``, ``stop`` and ``T`` for a DBN;
  ``start``, ``stop``, ``T`` and ``hmm = Munch(hidden_to_internal)`` for an HMM.
  Backends add their own fields on top (the query's ``variables`` and
  ``evidence`` for Pyomo, toulbar2 and the MINLP, the index sets in ``hmm``
  for network flow).

Decisions
---------

No representation cache
   ``representation()`` builds a new object on every call. A cache existed
   briefly and was removed because nothing reused it (``map_query`` wraps a
   bare model anew each call, and learning changes the model every
   iteration), while it made it necessary to reason about mutation after the
   build and about which arguments are cache keys. If one is needed, it can be
   added inside ``representation()`` without an API change.
Variable elimination is CONIN's own
   The ``"variable_elimination"`` representation materialises each constraint
   once, as an indicator factor, into a Markov network of the model's factors
   (a Bayesian network's CPDs). ``conin.algorithms.util.variable_elimination``
   eliminates on numpy tables of log values, in a greedy (smallest new table)
   order, for MAP, marginal MAP and ``log_probability_query``. Working in
   log space keeps long sequences from underflowing, and each constraint is
   one factor (no extra nodes or evidence, and no second elimination to
   detect infeasibility).
Composition, not inheritance
   A constrained model holds its model (``cmodel.model``) rather than
   subclassing it, so code written for bare models cannot silently accept a
   constrained model and drop its constraints. ``ensure(model)`` wraps a bare
   model.
Immutability
   Models, constraints (including MVRs), constrained models and the
   read-only arrays of the ``"matvec"`` and MVR representations are not
   changed after construction, and the constructors validate them.
   Assigning an attribute of a constraint raises ``AttributeError``;
   constraint classes set their attributes in ``__init__`` with
   ``Constraint._set``, and the library derives changed constraints (an MVR
   with another name or time range, an MVR aligned to an HMM) with
   ``Constraint._replace``. The functions a constraint holds and the
   constrained model's ``data`` are the caller's: CONIN never changes them,
   and copies ``data`` before adding the query's fields to it. Use ``with_model``/``with_constraints`` (or
   ``with_cpd``/``with_factor`` for Bayesian and Markov networks) to derive
   new objects. The lists and dicts of the models, factors and CPDs
   are ``FrozenList``/``FrozenDict`` (``conin.util.frozen``): read-only
   subclasses of ``list`` and ``dict``, so they compare equal to and print
   like the built-in types, and code that reads them needs no change. Test
   for them with ``isinstance(x, list)``/``isinstance(x, dict)``, not
   ``type(x) is list``. The constructors (also those of the constraints)
   copy their arguments into them (``freeze``). A DBN's ``t`` is the exception: it
   is the time index that unrolling and sampling set while they evaluate the
   CPD templates.
MVR static context
   The torch kernels (``conin.algorithms.util.mvr_kernels``) build their
   per-query context (tensors, shapes, active sets) from ``repn.mvrs``,
   because it depends on the horizon, the dtype, the device and the semiring.
   The ``"mvr"`` representation uses prebuilt MVRs as they are (they are
   immutable) and aligns them to the HMM with copies. They work over the full
   product of the mediation spaces, which grows exponentially in the number
   of MVRs. When every MVR is homogeneous and enforced over the whole
   horizon, the augmented chain is the same at every step, so ``mvr_viterbi``
   instead compiles its reachable states once
   (``conin.algorithms.util.mvr_reachable``, NumPy) and runs on the CPU over
   those.
DBN unrolling
   DBNs and HMMs are unrolled from ``start=0``; unrolling from a later time
   would need the marginal distribution at that time.
One error policy
   ``conin.exceptions`` lists which error CONIN raises when, and new code
   should follow it: ``InvalidInputError`` (a ``ValueError``) for invalid
   argument values, ``TypeError`` for an argument of the wrong model class
   or a wrong call, ``KeyError`` for an unknown node, ``ImportError`` for a
   missing optional dependency, ``NotImplementedError`` for valid input
   that CONIN does not support, and ``RuntimeError`` for a computation
   that failed (and internal errors). Don't raise a bare ``ValueError``.
   ``conin.io`` adds ``ModelFileError`` and ``FileNotFoundError``.
No solutions of probability zero
   Every method returns "no solution" when the evidence and the constraints
   leave only assignments of probability zero. ``finish``
   (``conin.algorithms.map.results``) drops such solutions, because
   toulbar2 encodes a zero probability as a large finite cost and returns
   them.

Testing across methods
----------------------

``conin/algorithms/tests/test_random_cross_method.py`` builds small random
models (``conin/graphical_models/tests/random_cases.py``: MNs, BNs, DBNs
and HMMs, some with zero probabilities), random evidence and a random count constraint written in
every constraint family, and checks every MAP method, A* top-k, marginal MAP
and ``log_probability_query`` against brute force. The cases are seeded and
reproducible (case ``hmm-17`` is always the same). ``CONIN_RANDOM_CASES``
sets the number of cases per model type: 10 by default (a few seconds), and
a few thousand for a sweep after changing an inference method. A new method
or constraint family should be added to its method table.
