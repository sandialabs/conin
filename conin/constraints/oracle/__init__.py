"""
Oracle constraints: predicates on (partial) assignments of states.

This package contains ``OracleConstraint`` and its decorator
``oracle_constraint_fn`` (a predicate over the whole assignment),
``FactorOracleConstraint`` (a predicate with an explicit node scope).
Ready-made constraints, in every family, are in :mod:`conin.constraints.library`.
"""

from .constraint import OracleConstraint, oracle_accepts, oracle_constraint_fn
from .factor import FactorOracleConstraint
