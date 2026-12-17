"""Read-only CPU audit of TMLR Figure 3 and Table 3 (draft 22).

Run with python audit_dna.py. No fitting results or notebook files are written.
The reference calculation uses ordinary probability matrices on a small set of
states. It does not call the notebook's constraint functions or tensor routines.
"""
import copy
import csv
from collections import defaultdict
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from munch import Munch

import dna_algorithms as dna
from dna_learning import build_learning_model

HERE = Path(__file__).resolve().parent
PRO, EX1, EX2, INTRON, DIS, ENH, END = range(7)
SYMBOLS = "ATCGN"


class Reference:
    """Track state, capped duration, and progress through pro -> dis -> enh."""

    def __init__(self, params, *, unique=True):
        pi, transition, self.emission = params
        states = [(k, run, phase) for k in range(END) for run in (1, 2, 3)
                  for phase in range(4)] + [(END, 1, 3)]
        index = {s: i for i, s in enumerate(states)}
        self.k, _, self.phase = np.asarray(states).T
        self.indicator = np.eye(7)[self.k]
        self.start = np.zeros(len(states))
        self.matrix = np.zeros((len(states), len(states)))
        for k in (PRO, EX1, EX2, INTRON):
            self.start[index[k, 1, int(k == PRO)]] = pi[k]

        # The end row stays zero. Only first arrivals can contribute.
        for i, (k, run, phase) in enumerate(states[:-1]):
            for j in range(7):
                if j != k and run < 3:
                    continue
                if j == END:
                    if phase == 3:
                        self.matrix[i, -1] = transition[k, j]
                    continue
                if j == DIS and (phase == 0 or (unique and k != DIS and phase >= 2)):
                    continue
                if j == ENH and phase < 2:
                    continue
                next_phase = max(phase, {PRO: 1, DIS: 2, ENH: 3}.get(j, 0))
                next_run = min(run + 1, 3) if j == k else 1
                self.matrix[i, index[j, next_run, next_phase]] = transition[k, j]

    def forward(self, observations, length, deadline=10):
        evidence = np.ones((length, len(self.k)))
        for t, y in observations.items():
            evidence[t] = self.emission[self.k, SYMBOLS.index(y)]
        evidence[deadline - 1, self.phase == 0] = 0
        a = np.empty_like(evidence)
        a[0] = self.start * evidence[0]
        for t in range(1, length):
            a[t] = (a[t-1] @ self.matrix) * evidence[t]
        return a, evidence

    def moments(self, obs=None, length=60):
        """Return initial, transition and emission counts and log mass."""
        values = {} if obs is None else dict(enumerate(obs))
        a, evidence = self.forward(values, length)
        mass = a[-1, -1]
        b = np.zeros_like(a)
        b[-1, -1] = 1
        for t in range(length - 2, -1, -1):
            b[t] = self.matrix @ (b[t+1] * evidence[t+1])
        gamma = (a * b) @ self.indicator / mass
        edges = self.matrix * (a[:-1].T @ (evidence[1:] * b[1:])) / mass
        transitions = self.indicator.T @ edges @ self.indicator
        emissions = np.zeros_like(self.emission)
        if obs is not None:
            emissions = gamma.T @ np.eye(5)[[SYMBOLS.index(y) for y in obs]]
        # Under C4, the first dis is the transition from phase 1 to phase 2.
        before = a[:-1] * (self.phase == 1)
        after = b[1:] * evidence[1:] * (self.phase == 2)
        hits = np.r_[0., ((before @ self.matrix) * after).sum(axis=1) / mass]
        return (gamma[0], transitions, emissions), np.log(mass), hits


def check_path(x, y):
    assert len(x) == len(y) == 60
    assert x[-1] == 'end' and 'end' not in x[:-1]
    assert y[-1] == 'N' and 'N' not in y[:-1]
    assert 'pro' in x[:10] and x.index('pro') < x.index('dis') < x.index('enh')
    runs = [(k, len(list(g))) for k, g in itertools.groupby(x[:-1])]
    assert all(n >= 3 for k, n in runs)
    assert sum(k == 'dis' for k, _ in runs) == 1


def check_gem(initial, constraints, batch, settings, recorded):
    """Compare both calls inside one real GEM update, including inner iterates."""
    original = dna._ConstrainedChain.counts
    errors = {'with observations': [], 'constraints only': []}

    def checked(ctx, log_params, obs=None):
        counts, score = original(ctx, log_params, obs)
        ref = Reference([p.exp().numpy() for p in log_params])
        expected, log_mass, _ = ref.moments(obs)
        delta = max(np.max(np.abs(x.numpy() - y)) for x, y in zip(counts, expected))
        errors['constraints only' if obs is None else 'with observations'].append(delta)
        np.testing.assert_allclose(score.item(), log_mass, rtol=0, atol=1e-10)
        return counts, score

    options = {k: settings[k] for k in
               ('pro_before', 'tol', 'inner_max_iter', 'inner_tol', 'step_size', 'max_backtracks')}
    with patch.object(dna._ConstrainedChain, 'counts', checked):
        _, history = dna.generalized_em_constrained(
            initial, constraints, batch, max_iter=1, device='cpu', **options)
    np.testing.assert_allclose(history, recorded[:2], rtol=0, atol=1e-8)
    for name, values in errors.items():
        print(f'GEM {name}, {len(values)} calls, max absolute count error {max(values):.3g}')
        assert max(values) < 1e-10


def audit_learning(hmm, constraints):
    data = json.loads((HERE / 'learning_data_gem_v3.json').read_text())
    cfg = data['settings']
    assert (data['completed_trials'], cfg['num_trials'], cfg['num_samples'],
            cfg['time_horizon'], cfg['pro_before']) == (20, 20, 50, 60, 10)
    rng = np.random.default_rng(cfg['seed'])
    errors = []
    for trial in range(20):
        initial = dna.randomize_hmm_like(hmm, rng=rng)
        samples = dna.sample_constrained_fixed_length(
            hmm, constraints, 60, 50, pro_before=10, rng=rng, device='cpu')
        for x, y in samples:
            check_path(x, y)
        batch = [y for _, y in samples]
        pi, trans, emission = dna.hmm2numpy(initial)
        ref = Reference((pi, trans, emission))
        joint = marginal = 0.
        for y in batch:
            a, _ = ref.forward(dict(enumerate(y)), len(y))
            joint += np.log(a[-1, -1])
            f = pi * emission[:, SYMBOLS.index(y[0])]
            for letter in y[1:]:
                f = (f @ trans) * emission[:, SYMBOLS.index(letter)]
            marginal += np.log(f.sum())
        conditional = joint - len(batch) * ref.moments()[1]
        for method, value in zip(('constrained', 'joint', 'unconstrained'),
                                 (conditional, joint, marginal)):
            history = data[method + '_histories'][trial]
            errors.append(abs(history[0] - value))
            assert len(history) - 1 == data[method + '_steps'][trial]
            assert history[-1] == data[method + '_terminal_loglik'][trial]
        if trial == 0:
            check_gem(initial, constraints, batch, cfg, data['constrained_histories'][0])
    print(f'1,000 paths passed. Max initial objective error over 60 histories {max(errors):.3g}')
    assert max(errors) < 1e-8
    for method in ('constrained', 'joint', 'unconstrained'):
        print(method)
        for metric in ('steps', 'terminal_loglik', 'init_l2', 'trans_l2', 'emit_l2'):
            v = data[method + '_' + metric]
            print(f'  {metric} {np.mean(v):.3f} +/- {np.std(v):.3f}')


def mutation_probability(params, length, obs=None):
    """A separate forward sum for C1, C2, C6, C7 and first end at length."""
    pi, trans, emission = params
    # Key tracks hidden state, run length, and three first-visit flags.
    active = {(k, 1, k == PRO, k == ENH, k == DIS): p
              for k, p in enumerate(pi) if p > 0 and k != END}
    if obs is not None:
        for state in active:
            active[state] *= emission[state[0], SYMBOLS.index(obs[0])]
    for pos in range(2, length + 1):
        following = defaultdict(float)
        for (k, run, pro, enh, dis), mass in active.items():
            for j, weight in enumerate(trans[k]):
                if weight == 0 or (j == END) != (pos == length):
                    continue
                if j != k and run < 3:
                    continue
                if pos >= 10 and not (pro or j == PRO):
                    continue
                if j == ENH and not pro:
                    continue
                if j == DIS and k != DIS and dis:
                    continue
                state = (j, min(run + 1, 3) if k == j else 1,
                         pro or j == PRO, enh or j == ENH, dis or j == DIS)
                likelihood = 1. if obs is None else emission[j, SYMBOLS.index(obs[pos-1])]
                following[state] += mass * weight * likelihood
        active = following
    total = sum(p for (_, _, pro, enh, _), p in active.items() if pro and enh)
    hit = sum(p for (_, _, pro, enh, dis), p in active.items() if pro and enh and dis)
    return hit / total


def audit_pairs(params, genomes):
    with (HERE / 'results' / 'figure3b.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(genomes) == 500
    priors = {len(y): mutation_probability(params, len(y)) for _, y in genomes}
    errors = []
    for row, (x, y) in zip(rows, genomes):
        assert row['sequence'] == ''.join(y) and row['hidden_path'].split() == list(x)
        assert int(row['length']) == len(y)
        errors.append([abs(float(row['prior']) - priors[len(y)]),
                       abs(float(row['posterior']) - mutation_probability(params, len(y), y))])
    worst = np.max(errors, axis=0)
    assert max(worst) < 1e-12
    print(f'3b verified all 500 pairs. Max errors prior {worst[0]:.3g}, posterior {worst[1]:.3g}')


def audit_figures(hmm):
    nb = json.loads((HERE / 'dna_clean.ipynb').read_text())
    ns = dict(np=np, Munch=Munch, copy=copy, itertools=itertools, torch=torch,
              variable_length_sampling=dna.variable_length_sampling)
    for i in (3, 6, 10, 13, 15, 18, 20, 22, 30, 32, 42, 43, 45):
        exec(''.join(nb['cells'][i]['source']), ns)
    assert ns['end_hmm'] == hmm
    y = ns['emit_list']
    print('Seeded input', ''.join(y))
    params = dna.hmm2numpy(hmm)
    ref = Reference(params)
    audit_pairs(params, ns['positive_genomes'])

    # Compare scores rather than tie-breaking. Two paths are optimal in 3a.
    path = dna.Viterbi_torch_list(hmm, ns['cst_list'], y, pro_before=10)[0]
    evidence = ref.forward(dict(enumerate(y)), len(y))[1]
    best = ref.start * evidence[0]
    for e in evidence[1:]:
        best = (best[:, None] * ref.matrix).max(axis=0) * e
    score = hmm.initprob[path[0]] * np.prod([hmm.tprob[i,j] for i,j in zip(path,path[1:])])
    score *= np.prod([hmm.eprob[k,b] for k,b in zip(path,y)])
    np.testing.assert_allclose(score, best[-1], atol=0, rtol=1e-10)
    print('3a Viterbi joint probability', score)

    c = [ns[k] for k in ('promoter_cst', 'stay_cst', 'pde_cst', 'hitdis_cst')]
    def check_hits(sequence):
        actual = dna.satTime_torch_list(hmm, c, sequence, pro_before=10)[0].numpy()
        exact = Reference(params, unique=False).moments(sequence, len(sequence))[2]
        np.testing.assert_allclose(actual, exact, atol=1e-6, rtol=0)
        print('3c mode and maximum probability error', exact.argmax()+1, abs(actual-exact).max())

    def check_stopping(obs, limit):
        actual = dna.satTime_torch_list(hmm, ns['timecst_list'], (limit, obs),
                                       pro_before=10, min_time=10)[0].numpy()
        stop = ref.forward(obs, limit)[0][:, -1].copy()
        stop[:max(obs)+1] = 0
        exact = stop[10:] / stop[10:].sum()
        np.testing.assert_allclose(actual, exact, atol=1e-6, rtol=0)
        print('3d mean length and maximum probability error',
              exact @ np.arange(11, limit+1), abs(actual-exact).max())

    check_hits(y)
    check_stopping(ns['emit_dict'], ns['max_length'])
    for x in ns['sample_list']:
        assert x[-1] == 'end' and x.count('end') == 1
        assert x.index('pro') < 10 and x.index('pro') < x.index('dis') < x.index('enh')
        runs = [(k, len(list(g))) for k, g in itertools.groupby(x[:-1])]
        assert all(n >= 3 for k, n in runs) and sum(k == 'dis' for k, n in runs) == 1
        assert all(hmm.tprob[i,j] > 0 for i,j in zip(x, x[1:]))
        assert all(hmm.eprob[x[i], b] > 0 for i, b in ns['emit_dict'].items())
    print('3d sample lengths', list(map(len, ns['sample_list'])))

    # Keep draft 22 as a second check on the corrected first-hit routine.
    check_hits(list('CCGCGTATTTAATACCCAAATAATGAGN'))
    check_stopping({0:'C', 2:'G', 7:'T', 9:'T', 12:'T', 16:'C', 22:'A', 25:'A'}, 56)


if __name__ == '__main__':
    torch.set_num_threads(1)
    model, constraints = build_learning_model()
    assert model.states == ['pro', 'ex1', 'ex2', 'int', 'dis', 'enh', 'end']
    assert model.emits == list(SYMBOLS)
    audit_figures(model)
    audit_learning(model, constraints)
