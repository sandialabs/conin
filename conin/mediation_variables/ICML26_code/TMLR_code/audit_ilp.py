"""Read-only CPU correctness checks for the Figure 5 ILP and MVR methods.

Run with python audit_ilp.py. Requires Pyomo, SciPy with milp, NumPy, Torch and
Munch. Small cases use HiGHS to solve the actual Pyomo formulation. Larger
cases check Viterbi only. These checks do not reproduce Gurobi or GPU timings.
"""
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from munch import Munch
from pyomo.environ import Constraint, Var, maximize
from pyomo.opt import SolverResults, SolverStatus, TerminationCondition
from pyomo.repn.standard_repn import generate_standard_repn
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ICML_comparisons import generate_random_hmm, sample_from_hmm
from ICML_MVRseq import (Viterbi_torch_list, create_cst_params,
                         create_seq_cst_params, create_seqconstraint)
from ILP_script import algorithms as ilp
from ILP_script.helper_functions import hmm_log_probability


class SmallMILP:
    """Translate the small binary Pyomo models to dense SciPy arrays."""

    def solve(self, model, tee=False):
        variables = list(model.component_data_objects(Var))
        index = {id(v): i for i, v in enumerate(variables)}
        assert all(v.is_binary() for v in variables)
        assert model.obj.sense == maximize

        def coefficients(expr):
            rep = generate_standard_repn(expr)
            assert rep.is_linear()
            row = np.zeros(len(variables))
            for v, c in zip(rep.linear_vars, rep.linear_coefs):
                row[index[id(v)]] = c
            return row, rep.constant

        cost, offset = coefficients(model.obj.expr)
        rows, lower, upper = [], [], []
        for c in model.component_data_objects(Constraint, active=True):
            row, constant = coefficients(c.body)
            rows.append(row)
            lower.append(-np.inf if c.lower is None else float(c.lower) - constant)
            upper.append(np.inf if c.upper is None else float(c.upper) - constant)
        result = milp(-cost, integrality=1, bounds=Bounds(0, 1),
                      constraints=LinearConstraint(rows, lower, upper),
                      options={'mip_rel_gap': 0, 'disp': tee})
        if not result.success:
            raise RuntimeError(result.message)
        for v, value in zip(variables, result.x):
            v.set_value(round(value))
        np.testing.assert_allclose(model.obj(), offset - result.fun, rtol=0, atol=1e-8)
        report = SolverResults()
        report.solver.status = SolverStatus.ok
        report.solver.termination_condition = TerminationCondition.optimal
        return report


def reference_score(obs, transition, emission, initial, length):
    """Maximize over every possible start of the required contiguous block."""
    log_a = np.log(transition)
    evidence = np.log(emission[:, obs].T)
    # Prefix includes its final emission. Suffix excludes its first emission.
    prefix, suffix = np.empty_like(evidence), np.zeros_like(evidence)
    prefix[0] = np.log(initial) + evidence[0]
    for t in range(1, len(obs)):
        prefix[t] = evidence[t] + (prefix[t - 1, :, None] + log_a).max(axis=0)
    for t in reversed(range(len(obs) - 1)):
        suffix[t] = (log_a + evidence[t + 1] + suffix[t + 1]).max(axis=1)
    scores = prefix[:len(obs) - length + 1, 0] + suffix[length - 1:, length - 1]
    for j in range(1, length):
        scores += log_a[j - 1, j] + evidence[j:j + len(scores), j]
    return scores.max()


def check_cases(k, symbols, length, seed, horizons, exhaustive=False):
    params = generate_random_hmm(k, symbols, seed)
    transition, emission, initial = [p.double().numpy() for p in params]
    hmm = Munch(states=list(range(k)), emits=list(range(symbols)),
                tprob=dict(np.ndenumerate(transition)), eprob=dict(np.ndenumerate(emission)),
                initprob=dict(enumerate(initial)))
    constraint = create_seqconstraint(k, length)
    # Compare the notebook's precomputed tensors to the current API's tensors.
    init, update, final = create_seq_cst_params(k, length)
    for x, y in zip((init, final, update), create_cst_params(constraint, hmm.states)):
        torch.testing.assert_close(x, y)

    required = tuple(range(length))

    def feasible(path):
        return any(tuple(path[i:i + length]) == required for i in range(len(path) - length + 1))

    errors = []
    for t in horizons:
        _, observations = sample_from_hmm(*params, t, length)
        obs = observations.tolist()
        path, _ = Viterbi_torch_list(hmm, [constraint], obs, device='cpu')
        assert len(path) == t and feasible(path)

        def score(x):
            return hmm_log_probability(x, obs, initial, transition, emission)

        best = reference_score(obs, transition, emission, initial, length)
        errors.append(abs(score(path) - best))
        if exhaustive:
            exact = max(score(x) for x in product(range(k), repeat=t) if feasible(x))
            with patch.object(ilp, 'SolverFactory', return_value=SmallMILP()):
                solution, _, success = ilp.hmm_constrained_inference(
                    obs, transition, emission, initial, length, solver_name='scipy')
            assert success and len(solution) == t and feasible(solution)
            errors.extend([abs(exact - best), abs(score(solution) - exact)])
    np.testing.assert_allclose(errors, 0, rtol=0, atol=1e-8)
    return max(errors)


def main():
    torch.set_num_threads(1)
    small = [check_cases(k, e, length, seed, [t], exhaustive=True)
             for k, e, t, length in [(3, 2, 5, 3), (4, 5, 7, 3), (3, 4, 3, 3), (4, 1, 5, 1)]
             for seed in (2, 23, 42)]
    print(f'{len(small)} small cases passed (ILP, MVR, DP, enumeration). '
          f'Maximum log score difference {max(small):.3g}')
    horizons = [t for t in range(50, 301, 50) for _ in range(25)]
    error = check_cases(20, 10, 10, 42, horizons)
    print(f'{len(horizons)} Figure 5 cases passed (MVR, DP). '
          f'Maximum log score difference {error:.3g}')


if __name__ == '__main__':
    main()
