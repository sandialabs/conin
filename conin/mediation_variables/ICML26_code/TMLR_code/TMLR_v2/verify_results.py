"""Check the saved summaries against trial-level data without rerunning simulations."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DNA = ROOT / 'dna'
ENERGY = ROOT / 'energy' / 'energy_results'


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def column(records, key):
    return np.array([float(row[key]) for row in records])


def check_dna():
    data = rows(DNA / 'results/figure3b.csv')
    assert len(data) == 500
    lengths = np.array([len(row['sequence']) for row in data])
    np.testing.assert_array_equal(lengths, column(data, 'length'))
    assert all(r['sequence'].endswith('N') and r['sequence'].count('N') == 1 for r in data)
    print('Original 500 genomes                     mean       median     above 0.5')
    for key in ('prior', 'posterior', 'unconstrained_prior', 'unconstrained_posterior'):
        x = column(data, key)
        assert np.all((x >= 0) & (x <= 1))
        print(f'{key:<36} {x.mean():.8f}   {np.median(x):.8f}   {(x > 0.5).sum():3d}/500')
    q = column(data, 'prior')
    np.testing.assert_allclose(column(data, 'bf_threshold'), (1 - q) / q)
    np.testing.assert_allclose(column(data, 'posterior_bf10'), 10 * q / (1 + 9*q))
    by_t = {int(row['length']): row for row in rows(DNA / 'results/length_sweep.csv')}
    assert sorted(by_t) == list(range(2, 101))
    for t, row in by_t.items():
        group = lengths == t
        assert group.sum() == int(row['original_n'])
        if group.any():
            np.testing.assert_allclose(column(data, 'unconstrained_prior')[group],
                                       float(row['unconstrained_prior']))
            np.testing.assert_allclose(column(data, 'unconstrained_posterior')[group].mean(),
                                       float(row['original_mean']))
    with np.load(DNA / 'results/fixed_length.npz') as archive:
        np.testing.assert_array_equal(archive['lengths'], np.arange(19, 101))
        assert archive['posterior'].shape == (82, 500)
        for t, p in zip(archive['lengths'], archive['posterior']):
            row = by_t[t]
            assert len(p) == int(row['fixed_n'])
            np.testing.assert_allclose([p.mean(), p.std(), np.median(p)],
                                       [float(row['fixed_' + k]) for k in ('mean', 'sd', 'median')])
    print('Length sweep verified for 99 exact priors and 41,000 new observations.')


def check_learning():
    histories = json.loads((DNA / 'learning_data_gem_v3.json').read_text())
    assert histories['completed_trials'] == 20 and histories['settings']['time_horizon'] == 60
    table = rows(DNA / 'table3.csv')
    metrics = ('steps', 'terminal_loglik', 'init_l2', 'trans_l2', 'emit_l2')
    assert len(table) == len(metrics)
    for method in ('constrained', 'joint', 'unconstrained'):
        for row, key in zip(table, metrics):
            values = np.array(histories[method + '_' + key])
            assert len(values) == 20
            np.testing.assert_allclose([values.mean(), values.std()],
                                       [float(row[method + '_' + k]) for k in ('mean', 'sd')])
    print('Table 3 verified against 20 saved trials for each of the three methods.')


def check_energy():
    all_rows = rows(ENERGY / 'trials.csv')
    for hours, folder in [(12, ENERGY / '12h'), (6, ENERGY)]:
        label = f'Corrected, {hours}h'
        data = [row for row in all_rows if row['case'] == label]
        summary = next(row for row in rows(ENERGY / 'comparison.csv') if row['case'] == label)
        assert len(data) == 100
        if hours == 12:
            assert summary == rows(folder / 'summary.csv')[0]
            assert rows(folder / 'trials.csv') == [
                {k: v for k, v in row.items() if k != 'case'} for row in data]
        with np.load(folder / 'table4_paths.npz') as paths:
            np.testing.assert_array_equal(paths['observed'], np.arange(0, 72, hours))
            if hours == 12:
                shared = {key: paths[key] for key in ('x', 'y', 'low', 'high', 'edges')}
            else:
                for key, ref in shared.items():
                    np.testing.assert_array_equal(paths[key], ref)
            for suffix in ('u', 'c'):
                b = np.cumsum(np.trunc(paths['x_' + suffix]).clip(-3, 3), axis=1)
                np.testing.assert_array_equal(b, paths['budget_' + suffix])
                outside = np.maximum(0, paths['low'] - b) + np.maximum(0, b - paths['high'])
                np.testing.assert_allclose(outside.mean(axis=1), column(data, 'excess_' + suffix))
                assert (outside.sum(axis=1) > 0).sum() == int(summary['infeasible_' + suffix])
        np.testing.assert_allclose(column(data, 'gap'), column(data, 'score_c') - column(data, 'score_u'))
        for key in ('gap', 'score_c', 'score_u', 'excess_c', 'excess_u'):
            values = column(data, key)
            np.testing.assert_allclose([values.mean(), values.std()],
                                       [float(summary[key]), float(summary[key + '_sd'])])
        gap = column(data, 'gap')
        print(f'{hours}-hour spacing, paired score gap {gap.mean():.3f} ± {gap.std():.3f}')


if __name__ == '__main__':
    check_dna()
    check_learning()
    check_energy()
