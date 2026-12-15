"""Example models.

The submodules ``markov_network``, ``bayesian_network``,
``dynamic_bayesian_network`` and ``hidden_markov_model`` mirror the model
modules in :mod:`conin.graphical_models`. Import them directly, e.g.
``from conin.examples.hidden_markov_model import sticky_hmm``.
"""

from ._families import families

__all__ = ["families"]
