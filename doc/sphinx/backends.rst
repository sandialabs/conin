Backend and Optional Dependencies
=================================

Many ``conin`` features work with the base package dependencies, while some
inference and interoperability features require optional packages or external
solvers. This page summarizes what is needed for each backend.

Base Package
------------

The base package dependencies are declared in ``pyproject.toml``:

- ``munch``
- ``numpy``
- ``pyomo``
- ``ovld``
- ``smoek`` (the ``"smoek"`` constraint family)

With only the base dependencies, users can create native CONIN models, work with
HMM utilities, declare every kind of constraint, and run HMM Viterbi/A*
inference.

.. list-table:: Base functionality
   :header-rows: 1

   * - Feature
     - Available with base dependencies
   * - Markov network, Bayesian network, dynamic Bayesian network, and HMM model construction
     - Yes
   * - Oracle, factor-oracle, recursive, Pyomo, Toulbar2, smoek and MVR constraint declaration
     - Yes
   * - HMM generation with ``random_hmm`` and sampling with ``conin.algorithms.sampling``
     - Yes (the MVR samplers need torch)
   * - HMM supervised learning and Monte Carlo EM
     - Yes
   * - HMM ``map_query`` with ``method="viterbi"`` or ``method="a_star"``
     - Yes
   * - ``log_probability`` and ``log_potential`` (``conin.algorithms.scoring``)
     - Yes

Optional extras are declared in ``pyproject.toml``:

.. code-block:: shell

   python -m pip install -e '.[pgmpy]'     # pgmpy model conversion
   python -m pip install -e '.[toulbar2]'  # pytoulbar2
   python -m pip install -e '.[torch]'     # the MVR algorithms
   python -m pip install -e '.[regex]'     # greenery, for mvr_regex
   python -m pip install -e '.[docs]'      # Sphinx
   python -m pip install -e '.[test]'      # pytest

Pyomo Solvers
-------------

``pyomo`` is a base dependency, but Pyomo-based inference also needs an
available optimization solver. Without a ``solver`` option, the
``"integer_program"`` method uses ``conin.config.default_mip_solver``: the
first available one of

- ``gurobi``
- ``glpk``
- ``highs``
- ``appsi_highs``

``conin`` looks for them the first time a default solver is needed (not when
it is imported), and raises ``RuntimeError`` if none is available.

Use ``map_query(..., method="integer_program")`` for Pyomo-backed inference.

You can also pass a solver explicitly to ``map_query``:

.. testcode::
   :skipif: not mip_solver_available

   from conin.config import default_mip_solver
   from conin import map_query
   from conin.examples.markov_network import abc_mn

   pgm = abc_mn()
   results = map_query(pgm, method="integer_program", solver=default_mip_solver)

The marginal MAP method ``"minlp"`` solves a nonlinear program, so it does not
use these solvers: by default it uses ``gurobi_direct_minlp``, which needs
``gurobipy`` 12 or later.

If no supported solver is installed, Pyomo model construction may still work,
but optimization-based inference will not be able to solve the model.

``solver="or_topas"`` enumerates several optimal solutions with the
`or_topas <https://github.com/sandialabs/or_topas>`_ package, which is not
on PyPI; the conda environment files install it from GitHub. The options
``num_solutions`` (the number of solutions, 1 by default) and
``topas_method`` (``"balas"``, the default, or ``"gurobi_solution_pool"``)
choose what it enumerates; ``solver_options`` are passed to or_topas as
they are (e.g. ``rel_opt_gap``)::

   results = map_query(pgm, method="integer_program", solver="or_topas",
                       num_solutions=3)

Toulbar2
--------

Toulbar2-backed inference requires ``pytoulbar2`` (the ``toulbar2`` extra).

Use ``map_query(..., method="toulbar2")`` for Toulbar2-backed inference.

Toulbar2 CFN model files (``.cfn``, ``.cfn.gz``) can be loaded into CONIN
Markov networks with ``conin.io.load_model``. Linear constraints in these
files are loaded as Toulbar2 constraints. Loading does not require
``pytoulbar2``, but inference with the loaded constraints does; see
:doc:`model_conversion_io`.

When ``pytoulbar2`` is unavailable, ``map_query(..., method="toulbar2")``
raises ``ImportError``, as the other methods do when their backend is
missing.

Smoek Constraints
-----------------

The ``smoek_constraint_fn`` decorator uses ``smoek`` (a base dependency)
to let users write linear constraints with normal algebraic syntax. For
example, an HMM constraint can return expressions such as
``sum(model.V("H", t, "h0") for t in data.T) <= 12`` instead of mutating a
Pyomo model or Toulbar2 model directly.

Smoek constraints can be used with:

- ``map_query(..., method="integer_program")``, which translates them to Pyomo.
- ``map_query(..., method="toulbar2")``, which translates supported linear
  constraints to Toulbar2.
- ``map_query(..., method="variable_elimination")`` and
  ``log_probability_query``, which compile them into factor-oracle constraints.
- ``map_query(..., method="a_star")`` and rejection sampling (HMMs), which
  compile them into one predicate and check it on complete sequences.

Smoek constraints can also declare their own variables, such as an auxiliary
``smoek.binary_variable()``. ``integer_program`` supports every kind;
``toulbar2`` supports binary and bounded integer ones (with values
``lb..ub``, each becomes a toulbar2 variable without cost, so large ranges
make large domains) and raises ``NotImplementedError`` for continuous or
unbounded ones; the factor-oracle translation (variable elimination,
``log_probability_query``, A*, rejection sampling, ``is_feasible``) accepts
only ``model.V(...)`` variables and raises ``NotImplementedError``.

The selected inference method still needs its own backend dependencies, such as
a Pyomo-supported MIP solver for ``integer_program`` or ``pytoulbar2`` for
``toulbar2``.

pgmpy
-----

``pgmpy`` is optional and can be installed with:

.. code-block:: shell

   python -m pip install -e '.[pgmpy]'

It is needed only by the converters of ``conin.util.pgmpy``
(``convert_pgmpy_to_conin``, ``convert_conin_to_pgmpy_bn`` and
``convert_conin_to_pgmpy_mn``), which import it when they are called. CONIN's
algorithms take CONIN models only; a pgmpy model is converted with
``convert_pgmpy_to_conin`` first. CONIN reads and writes BIF files itself,
and its variable elimination does not need pgmpy.

torch (MVR algorithms)
----------------------

The MVR algorithms in ``conin.algorithms.map.full_map.mvr``,
``conin.algorithms.other_queries.mvr``, ``conin.algorithms.learning.mvr`` and
``conin.algorithms.sampling.mvr``, and
``map_query(..., method="mvr_viterbi")``, require ``torch`` (the ``torch``
extra). torch is imported the first time one of these algorithms is used:
``import conin`` and importing these packages do not import it. Declaring MVR
constraints (``conin.constraints.mvr``) does not need torch, but
``mvr_regex`` needs ``greenery`` (the ``regex`` extra).

Development Environments
------------------------

The repository also includes conda environment files:

- ``environment.yml`` for a runtime-style environment.
- ``dev_environment.yml`` for development and testing.

Both include ``pytoulbar2``, ``highspy``, ``smoek`` and ``or_topas`` through
pip. The development environment additionally includes ``pytest``,
``pytest-cov``, ``pytest-xdist``, ``nbmake`` and ``nbstripout``.

Quick Selection Guide
---------------------

.. list-table:: Which backend do I need?
   :header-rows: 1

   * - Goal
     - Dependency
   * - Build CONIN models and examples
     - Base package
   * - Run HMM Viterbi/A* inference
     - Base package
   * - Run supervised HMM learning
     - Base package
   * - Run variable elimination inference or ``log_probability_query``
     - Base package
   * - Use smoek constraints
     - Base package plus the selected inference backend
   * - Run integer-programming inference
     - Pyomo plus ``gurobi``, ``highs``, or ``glpk``
   * - Run marginal MAP inference with ``method="minlp"``
     - Pyomo plus ``gurobipy`` 12 or later
   * - Enumerate several optimal solutions
     - ``or_topas`` plus a MIP solver
   * - Run Toulbar2/CFN inference
     - ``pytoulbar2``
   * - Load Toulbar2 CFN files
     - Base package
   * - Run the MVR algorithms
     - ``torch`` (``greenery`` for ``mvr_regex``)
