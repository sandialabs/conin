"""Learning algorithms for hidden Markov models."""

from .query import LEARN_METHODS, learn
from .unconstrained import supervised_learning, add_unknowns, convert_to_simulations
