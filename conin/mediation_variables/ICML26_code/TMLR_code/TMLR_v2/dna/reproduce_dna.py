"""Execute the Figure 3 notebook cells on CPU and export their numerical data."""
import csv
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np


def save_data(out, genomes, prior, posterior, truth, constrained, unconstrained,
              first_hit, observed, samples, horizon, base_prior, base_posterior):
    """Use one-based positions in the saved examples, including the terminal N."""
    assert len(genomes) == len(prior) == len(posterior) == len(base_prior) == len(base_posterior)
    with (out / 'figure3b.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['genome', 'length', 'sequence', 'hidden_path', 'prior',
                         'posterior', 'prior_odds', 'bf_threshold', 'posterior_bf10',
                         'unconstrained_prior', 'unconstrained_posterior'])
        for i, ((x, y), q, p) in enumerate(zip(genomes, prior, posterior), start=1):
            assert len(x) == len(y) and y[-1] == 'N' and x[-1] == 'end'
            writer.writerow([i, len(y), ''.join(y), ' '.join(x), q, p, q / (1 - q),
                             (1 - q) / q, 10 * q / (10 * q + 1 - q),
                             base_prior[i-1], base_posterior[i-1]])

    example = {
        'genome': 1, 'sequence': ''.join(genomes[0][1]), 'truth': truth,
        'constrained_path': constrained, 'unconstrained_path': unconstrained,
        'first_mutation_probabilities': first_hit.tolist(),
        'observed_positions': {int(i) + 1: b for i, b in observed.items()},
        'sampling_horizon': int(horizon), 'stopped_samples': samples,
    }
    (out / 'figure3_examples.json').write_text(
        json.dumps(example, indent=2, allow_nan=False) + '\n')


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.chdir(Path(__file__).resolve().parent)
    notebook = json.loads(Path('dna_clean.ipynb').read_text())
    ns = {'__name__': '__main__'}
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code' or 'diagnostic-print' in cell['metadata'].get('tags', []):
            continue
        src = ''.join(cell['source'])
        # The notebook saves each figure before requesting an interactive display.
        with patch.object(plt, 'show', return_value=None):
            exec(compile(src, 'dna_clean.ipynb#' + cell['id'], 'exec'), ns)
        plt.close('all')
        if 'figure3-end' in cell['metadata'].get('tags', []):
            break
    else:
        raise RuntimeError('Missing marker at the end of the Figure 3 experiment')

    # Compare numerical results to the stored reference when available.
    path = Path('results/figure3b.csv')
    if path.exists():
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        assert [r['sequence'] for r in rows] == [''.join(y) for _, y in ns['positive_genomes']]
        for key, name in [('prior', 'q'), ('posterior', 'prob_dis'),
                          ('unconstrained_prior', 'q_base'),
                          ('unconstrained_posterior', 'prob_dis_base')]:
            expected = [float(r[key]) for r in rows]
            np.testing.assert_allclose(ns[name], expected, rtol=1e-11, atol=1e-14)
        print(f"Verified constrained and unconstrained estimates for all {len(rows)} genomes.")
        with np.load('results/fixed_length.npz') as sweep:
            np.testing.assert_array_equal(ns['sweep_lengths'], sweep['lengths'])
            np.testing.assert_allclose(ns['sweep_posteriors'], sweep['posterior'], atol=1e-12, rtol=0)
        print("Verified the fixed-length posterior sweep.")
    print('Figure 3 exports saved in', ns['figure_output'].resolve())


if __name__ == '__main__':
    main()
