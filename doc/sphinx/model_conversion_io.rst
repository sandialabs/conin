Model Conversion and I/O
========================

``conin`` includes utilities for converting between model families and for
saving and loading models in UAI, BIF, Toulbar2 CFN and JSON files.

Core Conversions
----------------

Bayesian networks can be converted to Markov networks by transforming each CPD
into a factor.

.. testcode::

   from conin.graphical_models import create_mn_from_bn
   from conin.examples.bayesian_network import simple1_bn

   bn = simple1_bn()
   mn = create_mn_from_bn(bn)

   assert mn.nodes == ["A", "B"]
   assert mn.edges == [("A", "B")]

Hidden Markov models can be represented as dynamic Bayesian networks. Dynamic
Bayesian networks can then be unrolled into static Bayesian networks over a
specified inclusive time horizon. The HMM conversion creates dynamic variables
``H`` for hidden states and ``E`` for emitted observations.

.. testcode::

   from conin.graphical_models import create_bn_from_dbn
   from conin.graphical_models import create_dbn_from_hmm
   from conin.examples.hidden_markov_model import sticky_hmm

   hmm = sticky_hmm()
   dbn = create_dbn_from_hmm(hmm)
   bn = create_bn_from_dbn(dbn=dbn, start=0, stop=2)

   assert sorted(dbn.dynamic_states) == ["E", "H"]
   assert len(bn.nodes) == 6

``create_bn_from_dbn`` unrolls from ``start=0`` (the DBN's initial CPDs
describe time 0; another ``start`` raises ``InvalidInputError``) to ``stop``
inclusive; ``stop=0`` gives one time step. The ``start`` argument of
``map_query`` with ``integer_program``, ``toulbar2`` and
``variable_elimination`` on DBNs and HMMs follows the same rule.

UAI Files
---------

The ``conin.io`` namespace exposes a small unified I/O interface. For CONIN
models, ``save_model`` writes UAI files (and JSON files for hidden Markov
models, see :doc:`hidden_markov_models`) and BIF files (Bayesian networks),
and ``load_model`` reads ``.uai``, ``.bif``, ``.cfn`` and ``.json`` files,
optionally gzipped (``.uai.gz``, ...).

Errors follow one policy: a missing file raises ``FileNotFoundError``; a file
whose content is malformed, or does not describe a valid model, raises
``conin.exceptions.ModelFileError`` (an ``InvalidInputError`` and a
``ValueError``); an unknown file suffix or ``model_type`` raises
``InvalidInputError``; a model the format cannot hold raises ``TypeError``;
and a missing optional dependency raises ``ImportError``.

Both functions print nothing unless given ``progress=True``, which prints
the same timed lines as ``map_query`` (see :doc:`api_inference`), e.g.
``[    0.00 s] Loading simple.uai`` and
``[    0.01 s] Loaded a DiscreteBayesianNetwork``.

.. testcode::

   from conin.examples.bayesian_network import simple1_bn
   from conin import load_model, save_model

   pgm = simple1_bn()
   save_model(pgm, "simple.uai")
   loaded = load_model("simple.uai")

   assert loaded.nodes == ["var0", "var1"]

UAI files encode variables by integer position. When a model is loaded back into
CONIN, nodes are named ``var0``, ``var1``, and so on. ``save_model`` numbers the
variables in ``pgm.nodes`` order, except for a model whose nodes are ``var0`` ...
``var{n-1}`` (such as a loaded UAI file): there ``var{i}`` is variable ``i``,
so a UAI file that is loaded and saved again keeps its variable numbers.

BIF Files
---------

``load_model`` and ``save_model`` read and write Bayesian networks in the
Bayesian Interchange Format (``.bif`` and ``.bif.gz``), as used by the bnlearn
repository (see :mod:`conin.io.bif` for the dialect).
Unlike UAI files, BIF files keep the node and state names, as strings.

.. testcode::

   from conin.examples.bayesian_network import simple1_bn
   from conin import load_model, save_model

   pgm = simple1_bn()
   save_model(pgm, "simple.bif")
   loaded = load_model("simple.bif")

   assert loaded.nodes == ["A", "B"]
   assert loaded.states == {"A": ["0", "1"], "B": ["0", "1"]}

Toulbar2 CFN Files
------------------

``load_model`` also reads Toulbar2 cost function network files (``.cfn`` and
``.cfn.gz``) into a CONIN ``DiscreteMarkovNetwork``. This does not require
``pytoulbar2``. Variable names and value names are taken from the file.

Each cost function becomes a factor with values ``exp(-cost / cost_scale)``,
so the most probable assignment of the Markov network is an optimal solution
of the CFN. Entries that violate the CFN upper bound (``"mustbe": "<UB"``)
get zero factor values. CFN files that Toulbar2 writes from probabilistic
models store costs as negative log-probabilities multiplied by ``10**7``, so
load them with ``cost_scale=1e7``:

.. testsetup:: cfn

   import os
   import shutil
   import conin.io

   _cfn_dir = os.path.join(os.path.dirname(conin.io.__file__), "tests")
   shutil.copy(os.path.join(_cfn_dir, "cancer_mn.cfn"), "model.cfn")
   shutil.copy(os.path.join(_cfn_dir, "abc_constrained.cfn"), "constrained_model.cfn")

.. testcode:: cfn

   from conin import load_model

   pgm = load_model("model.cfn", cost_scale=1e7)

Hard linear constraints are also loaded. Toulbar2 stores these as ``knapsack``
and ``knapsackv`` global cost functions; they are written by pytoulbar2's
``AddLinearConstraint``, ``AddSumConstraint`` and
``AddGeneralizedLinearConstraint`` methods. When a file contains such
constraints, ``load_model`` returns a ``ConstrainedGraphicalModel``
whose constraints are Toulbar2 constraints, and the unconstrained model is
available as its ``model`` attribute:

.. testcode:: cfn
   :skipif: not toulbar2_available

   from conin import load_model, map_query

   cpgm = load_model("constrained_model.cfn")
   constrained = map_query(cpgm, method="toulbar2")
   unconstrained = map_query(cpgm.model, method="toulbar2")

Loaded constraints can only be used with ``method="toulbar2"``. Each one also
stores a description of its linear constraint (``terms``, ``operator`` and
``rhs``) so that it can be converted to other constraint types later.

Other global cost functions, such as all-different or regular-language
constraints, raise ``NotImplementedError``. Hard entries in cost tables are
loaded as zero-valued factor entries, not as CONIN constraints.

Model Utilities
---------------

``log_probability`` and ``log_potential`` evaluate a total assignment: every
variable has a value, so nothing is summed out.

- ``log_probability(model, assignment, *, observed=None)`` returns ``log P(x)``
  for a Bayesian network, a dynamic Bayesian network (``{(name, t): state}``
  over the times ``0..stop``) or an HMM (the hidden states, plus the
  ``observed`` states). It raises ``InvalidInputError`` for Markov networks and
  constrained models, whose probabilities need an inference query.
- ``log_potential`` takes the same arguments. It also accepts Markov networks,
  where it returns the sum of the log factors (``log P(x) + log Z``), and
  constrained models, where it returns ``-inf`` if a constraint is violated.
  Constraints of the ``"oracle"`` and ``"recursive"`` (HMMs), ``"factor_oracle"``,
  ``"smoek"`` and ``"mvr"`` (HMMs) families are checked with
  ``conin.algorithms.feasibility.is_feasible``;
  ``"pyomo"`` and ``"toulbar2"`` constraints raise ``NotImplementedError``.

pgmpy models are not accepted: convert them with
``conin.util.pgmpy.convert_pgmpy_to_conin`` first.

``log_probability_query(model, assignment, *, evidence=None,
method="variable_elimination", start=0, stop=None)`` computes a marginal or
conditional log-probability, ``log P(X = x | E = e)``, where the variables in
neither ``assignment`` nor ``evidence`` are summed out. For a constrained
model it is the probability under the constraints, ``log P(X = x | E = e, C)``
(``C``: every constraint holds), and Markov networks are normalised. It returns
a float (``-inf`` for probability zero) and raises ``InvalidInputError`` if the
evidence (with the constraints) has probability zero.

- ``assignment`` and ``evidence`` are dicts. The variables of a dynamic
  Bayesian network are ``(name, t)``; those of an HMM are ``("H", t)`` (hidden)
  and ``("E", t)`` (observed), so ``{("E", t): o, ...}`` with no evidence is
  the likelihood of the observations.
- Dynamic models are unrolled over ``start..stop``; ``stop`` defaults to the
  largest time in the query (at least ``start + 1``). With constraints, it sets
  the time steps the constraints see.
- ``method="variable_elimination"`` (the only method) runs on the
  ``"variable_elimination"`` representation: unconstrained models and the
  ``"factor_oracle"`` and ``"smoek"`` constraint families. Other families
  raise ``InvalidInputError``.

.. testcode::

   from conin.examples.bayesian_network import (
       cancer_bn,
       cancer_dyspnoea_xray_differ_bn,
   )
   from conin import log_probability_query

   pgm = cancer_bn()
   cpgm = cancer_dyspnoea_xray_differ_bn()
   log_probability_query(pgm, {"Cancer": 1}, evidence={"Xray": 1})
   log_probability_query(cpgm, {"Cancer": 1})  # log P(Cancer=1 | constraints)

.. doctest:: model_utilities

   >>> from conin.examples.bayesian_network import (
   ...     cancer_dyspnoea_xray_differ_bn,
   ...     simple1_bn,
   ... )
   >>> from conin.graphical_models import is_polytree
   >>> from conin import is_feasible, log_potential, log_probability
   >>> pgm = simple1_bn()
   >>> is_polytree(pgm)
   True
   >>> round(log_probability(pgm, {"A": 0, "B": 1}), 6)
   -0.328504
   >>> cpgm = cancer_dyspnoea_xray_differ_bn()
   >>> x = {"Cancer": 1, "Dyspnoea": 0, "Pollution": 0, "Smoker": 1, "Xray": 1}
   >>> is_feasible(cpgm, x), round(log_potential(cpgm, x), 6)
   (True, -1.890152)
   >>> is_feasible(cpgm, {**x, "Xray": 0}), log_potential(cpgm, {**x, "Xray": 0})
   (False, -inf)

``conin.graphical_models.is_polytree`` accepts CONIN ``DiscreteBayesianNetwork``
instances and checks whether the underlying undirected graph is singly
connected.

pgmpy Conversions
-----------------

``conin.util.pgmpy`` converts models between pgmpy and CONIN when pgmpy is
installed (see :doc:`backends`):

- ``convert_pgmpy_to_conin`` (Markov networks, Bayesian networks and dynamic
  Bayesian networks)
- ``convert_conin_to_pgmpy_bn``
- ``convert_conin_to_pgmpy_mn``

They import pgmpy when they are called, and raise ``ImportError`` if it is
not installed.

Reference
---------

The functions on this page are documented in :doc:`api_scoring_io`.
