Selected Examples
=================

The ``conin`` package includes small example factories for each model family.
Each factory returns a ``munch.Munch`` object with a ``pgm`` field containing the
model and, when available, a ``solutions`` field with expected MAP/MPE results
used by the test suite.

This page highlights representative examples that are useful starting points for
new models. It is not an exhaustive API listing; inspect the ``conin.examples``
modules (``conin/examples/markov_network.py``, ``bayesian_network.py``,
``dynamic_bayesian_network.py`` and ``hidden_markov_model.py``) for
every available factory.

Backend Requirements
--------------------

The examples construct native CONIN models. See :doc:`backends` for optional
package and solver requirements.

Markov Network Examples
-----------------------

Selected Markov network examples live in ``conin.examples.markov_network``.

.. list-table::
   :header-rows: 1

   * - Example
     - Description
   * - ``example6``
     - Two-node Markov network with unary and pairwise factors.
   * - ``ABC``
     - Three-variable Markov network with pairwise interactions.
   * - ``ABC2``
     - Variant of ``ABC`` with ordered expected solutions for all-optimal-solution testing.
   * - ``ABC_constrained_pyomo``
     - Adds an all-different Pyomo constraint to ``ABC``.
   * - ``ABC2_constrained_pyomo``
     - Adds the same all-different Pyomo constraint to ``ABC2``.
   * - ``ABC_constrained_toulbar2``
     - Adds an all-different Toulbar2 constraint to ``ABC``.
   * - ``ABC_constrained_oracle``
     - Adds an all-different oracle constraint to ``ABC``.
   * - ``ABC2_constrained_oracle``
     - Adds an all-different oracle constraint to ``ABC2``.
   * - ``random_markov_network``
     - A random Markov network (with a seed and options for the numbers of nodes, factors and states, and the factor sizes and density).

Example usage:

.. testcode::

   from conin.examples.markov_network import ABC

   example = ABC()
   pgm = example.pgm
   expected = example.solutions[0].states

Bayesian Network Examples
-------------------------

Selected Bayesian network examples live in ``conin.examples.bayesian_network``.

.. list-table::
   :header-rows: 1

   * - Example
     - Description
   * - ``simple1_BN``
     - Two-node Bayesian network with one conditional dependency.
   * - ``cancer1_BN``
     - Five-node cancer network with explicit CPDs.
   * - ``DBDA_5_1``
     - Three-node diagnostic example based on exercise 5.1 from *Doing Bayesian Data Analysis*.
   * - ``holmes``
     - Six-node alarm/call Bayesian network adapted from lecture notes.
   * - ``tb2_BN``
     - Three-node Bayesian network with non-binary state labels.
   * - ``cancer1_BN_constrained_pyomo``
     - Adds Pyomo constraints to the cancer network.
   * - ``cancer1_BN_constrained_oracle``
     - Adds an oracle constraint to the cancer network.
   * - ``cancer1_BN_constrained_toulbar2``
     - Adds Toulbar2 constraints to the cancer network.

Example usage:

.. testcode::

   from conin.examples.bayesian_network import simple1_BN

   example = simple1_BN()
   pgm = example.pgm
   expected = example.solutions[0].states

Dynamic Bayesian Network Examples
---------------------------------

Selected dynamic Bayesian network examples live in
``conin.examples.dynamic_bayesian_network``.

.. list-table::
   :header-rows: 1

   * - Example
     - Description
   * - ``simple0_DDBN``
     - One dynamic node with an initial CPD and transition CPD.
   * - ``simple1_DDBN``
     - Two dynamic nodes with intra-slice and transition dependencies.
   * - ``weather``
     - Larger weather, temperature, observation, and humidity model with named states.
   * - ``simple1_DDBN_constrained_pyomo``
     - Adds Pyomo constraints to ``simple1_DDBN``.
   * - ``simple1_DDBN_constrained_oracle``
     - Adds oracle constraints to ``simple1_DDBN``.
   * - ``simple1_DDBN_constrained_toulbar2``
     - Adds Toulbar2 constraints to ``simple1_DDBN``.
   * - ``weather_constrained_pyomo``
     - Adds a Pyomo constraint to the weather model.
   * - ``weather_constrained_oracle``
     - Adds an oracle constraint to the weather model.
   * - ``weather_constrained_toulbar2``
     - Adds a Toulbar2-style constraint to the weather model.

Example usage:

.. testcode::

   from conin.examples.dynamic_bayesian_network import simple0_DDBN

   example = simple0_DDBN()
   dbn = example.pgm
   expected = example.solutions[0].states

Hidden Markov Model Examples
----------------------------

Selected hidden Markov model examples live in
``conin.examples.hidden_markov_model``.

.. list-table::
   :header-rows: 1

   * - Example
     - Description
   * - ``create_hmm0``
     - Deterministic two-state HMM.
   * - ``create_hmm1``
     - Compact two-state HMM used by the introductory HMM and inference docs.
   * - ``create_hmm1_aos``
     - Two-state HMM configured for all-optimal-solution testing.
   * - ``create_hmm2``
     - Three-state HMM with an absorbing third state.
   * - ``create_hmm2_aos``
     - Three-state HMM configured for all-optimal-solution testing.
   * - ``create_chmm1_oracle``
     - Constrained HMM using oracle sequence constraints.
   * - ``create_chmm1_oracle_ve``
     - Constrained HMM using factor-oracle constraints for variable-elimination workflows.
   * - ``create_chmm1_recursive``
     - Constrained HMM using a recursive constraint (for ``recursive_a_star``).
   * - ``create_chmm1_pyomo``
     - Constrained HMM using Pyomo constraints.
   * - ``create_chmm1_smoek``
     - Constrained HMM using smoek constraints (Pyomo, Toulbar2 and variable elimination).
   * - ``create_chmm1_toulbar2``
     - Constrained HMM using Toulbar2 constraints.
   * - ``create_chmm1_pyomo_aos``
     - Pyomo-constrained HMM variant for all-optimal-solution testing.
   * - ``create_chmm2_pyomo_aos``
     - Three-state Pyomo-constrained HMM variant for all-optimal-solution testing.

Example usage:

.. testcode::

   from conin.examples.hidden_markov_model import create_hmm1
   from conin.algorithms.sampling.unconstrained import generate_hidden

   hmm = create_hmm1()
   observed = ["o0", "o0", "o1"]
   hidden = generate_hidden(hmm, len(observed))
