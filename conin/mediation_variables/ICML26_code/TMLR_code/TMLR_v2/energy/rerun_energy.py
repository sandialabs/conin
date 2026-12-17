"""Reproduce Figure 4, Table 4 and the energy schedule comparisons.

Run 'python rerun_energy.py' or execute continuous_rerun.ipynb. The primary
12-hour results go in energy_results/12h/. The alternate 6-hour results and
the comparisons across all settings go in energy_results/.
"""
import csv
from pathlib import Path

import numpy as np
import torch

import audit_energy as legacy
from energy_sampler import A, LOW, HIGH, HOURS, SIGMA, ConditionalAR, units

OUTPUT = Path(__file__).resolve().parent / 'energy_results'
PRIMARY = OUTPUT / '12h'
SEED, N = 67, 100


def local_batch(low, high, stationary=False):
    """Replay one-step truncation with an advancing RNG, for diagnostics only."""
    rng = np.random.default_rng(SEED)
    x = np.empty((N, len(HOURS)))
    y = np.empty_like(x)
    for i in range(N):
        budget = 0
        for t in HOURS:
            x[i, t], _, budget = legacy.model.sample_latent_given_budget(
                A * x[i, t-1] if t else 0., SIGMA if stationary and t == 0 else 1.,
                budget, low[t], high[t], 3, rng)
            y[i, t] = x[i, t] + rng.normal()
    if not stationary and np.array_equal(low, legacy.LOW):
        old_x, old_y, _, _ = legacy.simulate(seed=SEED)
        np.testing.assert_array_equal(x[0], old_x)
        np.testing.assert_array_equal(y[0], old_y)
    return x, y


def run_case(label, batch, grid, spacing, check_torch=False):
    """Use a common path score for both decoders. Check budgets from scratch."""
    x, y = batch
    low, high = grid.low, grid.high
    true_budget = units(x).cumsum(axis=1)
    assert not legacy.excess(true_budget, low, high).any()
    projected = grid.project_resources(x)
    changed = np.any(projected != units(x), axis=1)
    invalid = np.any(legacy.excess(projected.cumsum(axis=1), low, high) > 0, axis=1)

    decoded = [grid.trial(obs, spacing, check_torch=check_torch and i == 0,
                          return_paths=True) for i, obs in enumerate(y)]
    u, c, score_u, score_c = map(np.array, zip(*decoded))
    budget_u = units(grid.x[u]).cumsum(axis=1)
    budget_c = units(grid.x[c]).cumsum(axis=1)
    excess_u = legacy.excess(budget_u, low, high).mean(axis=1)
    excess_c = legacy.excess(budget_c, low, high).mean(axis=1)
    assert np.all(excess_c == 0)
    gap = score_c - score_u
    trials = dict(score_u=score_u, score_c=score_c, gap=gap,
                  excess_u=excess_u, excess_c=excess_c)
    summary = dict(case=label, hours=spacing, cells=len(grid.x), n=len(x))
    for key, values in trials.items():
        summary[key] = values.mean()
        summary[key + '_sd'] = values.std(ddof=0)
    summary.update(infeasible_u=(excess_u > 0).sum(), infeasible_c=(excess_c > 0).sum(),
                   changed_by_grid=changed.sum(), infeasible_after_grid=invalid.sum())
    paths = dict(x=x, y=y, x_u=grid.x[u], x_c=grid.x[c], budget=true_budget,
                 budget_u=budget_u, budget_c=budget_c, low=low, high=high,
                 observed=HOURS[::spacing], centers=grid.x, edges=grid.edges)
    print(f"{label:<32} {score_u.mean():9.3f} {score_c.mean():9.3f}"
          f" {gap.mean():8.3f} {excess_u.mean():8.3f} {(excess_u>0).sum():6d}"
          f" {invalid.sum():7d}", flush=True)
    return summary, trials, paths


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run_study(output=OUTPUT):
    """Run both schedules on the same draws within each pair of experiments."""
    torch.set_num_threads(1)
    out12 = output / '12h'
    out12.mkdir(parents=True, exist_ok=True)
    grid = legacy.Grid(LOW, HIGH, bins_per_unit=15)
    model = ConditionalAR()
    global_batch = model.sample(N, seed=SEED)
    assert np.unique(global_batch[0], axis=0).shape[0] == N
    print('Case                             U score   C score      C−U   Excess  U bad  Mapped bad')
    rows = []
    records = []

    def record(label, batch, decoder, spacing, check=False):
        row, trials, paths = run_case(label, batch, decoder, spacing, check)
        rows.append(row)
        paired = [dict(trial=i+1, **{k: v[i] for k, v in trials.items()})
                  for i in range(len(batch[0]))]
        records.extend(dict(case=label, **trial) for trial in paired)
        return row, paired, paths

    # Keep the comparison CSV in its historical order. Each case runs once.
    row6, _, paths6 = record('Corrected, 6h', global_batch, grid, 6, True)
    row12, trials12, paths12 = record('Corrected, 12h', global_batch, grid, 12, True)
    assert row6['changed_by_grid'] == row12['changed_by_grid'] == 0
    np.testing.assert_array_equal(paths12['observed'], paths6['observed'][::2])
    np.savez_compressed(output / 'table4_paths.npz', **paths6)
    np.savez_compressed(out12 / 'table4_paths.npz', **paths12)
    save_csv(out12 / 'summary.csv', [row12])
    save_csv(out12 / 'trials.csv', trials12)
    old = legacy.Grid()
    original = local_batch(legacy.LOW, legacy.HIGH)
    record('Archived with advancing RNG, 12h', original, old, 12, True)
    record('Archived with advancing RNG, 6h', original, old, 6)
    periodic = legacy.Grid(LOW, HIGH)
    record('Periodic bounds, 6h', local_batch(LOW, HIGH), periodic, 6)
    record('Stationary start, local, 6h', local_batch(LOW, HIGH, True), periodic, 6)
    record('Global, archived grid, 6h', global_batch, periodic, 6)
    record('Global, archived grid, 12h', global_batch, periodic, 12)
    save_csv(output / 'comparison.csv', rows)
    save_csv(output / 'trials.csv', records)
    return rows, paths12, paths6


def plot_example(paths, output):
    """Plot the first trial, including all observations and the full budget range."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    figures = []
    with plt.rc_context({'font.size': 12, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42}):
        for name, prefix, label in [('latent_paths', 'x', 'Change in demand'),
                                    ('resource_paths', 'budget', 'Active generator units')]:
            fig, ax = plt.subplots(figsize=(10, 3.45))
            fig.subplots_adjust(top=.825, bottom=.19, left=.090, right=.971)
            is_budget = prefix == 'budget'
            style = 'steps-mid' if is_budget else 'default'
            ax.plot(HOURS, paths[prefix][0], color='#3566A0', lw=1.8,
                    drawstyle=style, label='True path')
            ax.plot(HOURS, paths[prefix+'_c'][0], color='#CA510C', lw=2.1,
                    linestyle=(0, (5, 2)), drawstyle=style, label='Constrained')
            ax.plot(HOURS, paths[prefix+'_u'][0], color='#097653', lw=2.1,
                    linestyle=(0, (2, 1.5)), drawstyle=style, label='Unconstrained')
            if is_budget:
                ax.fill_between(HOURS, paths['low'], paths['high'], color='#D6E4F1',
                                step='mid', label='Allowed range', zorder=0)
                ax.axhline(0, color='#768292', lw=.8, zorder=1)
                low = min(0, paths['budget_u'][0].min())
                high = max(paths['high'].max(), paths['budget_u'][0].max())
                ax.set_yticks(np.arange(4 * np.ceil(low / 4), high + 1, 4))
            else:
                h = paths['observed']
                ax.scatter(h, paths['y'][0, h], s=42, color='#111827',
                           edgecolors='white', lw=.7, zorder=4, label='Observations')
                ax.yaxis.set_major_locator(MaxNLocator(6, integer=True))
            ax.set(xlabel='Time (hours)', ylabel=label, xticks=np.arange(0, 73, 6),
                   xlim=(-.7, 72.3))
            ax.margins(y=.08)
            ax.set_axisbelow(True)
            ax.grid(color='#DDE2E9', linewidth=.65)
            ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.015), ncol=4,
                      frameon=False, fontsize=11.5, borderaxespad=0, columnspacing=1.7)
            fig.savefig(output / (name + '.pdf'), metadata={'CreationDate': None})
            figures.append(fig)
    return figures


if __name__ == '__main__':
    summaries, paths12, paths6 = run_study()
    plot_example(paths12, PRIMARY)
    plot_example(paths6, OUTPUT)
