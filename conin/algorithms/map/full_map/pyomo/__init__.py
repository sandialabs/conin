"""MAP inference with Pyomo integer programs.

The models are built by the ``"pyomo"``, ``"pyomo_strictly_feasible"`` and
``"pyomo_network_flow"`` representations (:mod:`conin.representations.pyomo`).
"""

from .solve import CutStats, IntegerProgramResults
from .hmm_network_flow import NetworkFlowSolution
