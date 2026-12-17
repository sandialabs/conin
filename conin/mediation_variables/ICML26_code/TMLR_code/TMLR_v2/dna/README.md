# DNA replication guide

Run `python reproduce_dna.py` from this directory or execute [dna_clean.ipynb](dna_clean.ipynb) with a Python 3 kernel. Both routes write to `reproduced/` and leave the archived [results](results/) intact. The saved results include the simulated sequences. No external data are required.

## Figure 3 and paired inference

The original 500 positive genomes are generated with seed 23 from the Table 5 HMM under C1–C4. Each trajectory stops at its first `end`, including the terminal `N`. The generator proposes whole runs and corrects their weights for the mandatory self-transitions. The illustration uses genome 1. The observation mask and stopped samples use seeds 24 and 25.

[Per-genome file](results/figure3b.csv) contains the nucleotides, true hidden path, length and both inference comparisons. Each row contributes once. The 500 lengths range from 19 to 45 and average 24.724.

| Inference on the same genomes | Mean | Population SD | Median | Above 0.5 |
|---|---:|---:|---:|---:|
| Constrained prior given length | 0.02520435 | 0.02401704 | 0.01749834 | 0/500 |
| Constrained posterior given sequence | 0.21922915 | 0.19755071 | 0.16374060 | 62/500 |
| Original HMM prior given length | 0.83514776 | 0.06313718 | 0.83634061 | 500/500 |
| Original HMM posterior given sequence | 0.84867707 | 0.09792161 | 0.86954327 | 496/500 |

* `prior` and `posterior` query C5 under C1, C2, C6 and C7. Both retain the first terminal position. Only the latter uses the bases. The odds, Bayes factor threshold and hypothetical posterior at BF = 10 are derived per genome from this constrained prior.
* `unconstrained_prior` and `unconstrained_posterior` omit all biological constraints. The latter computes the probability of ever visiting `dis` given the observed sequence alone. Only `end` emits `N`, so the sequence reveals the stopping time. Before observing either length or bases, the original HMM probability of reaching `dis` before `end` is 6/11. Each length-conditioned average above reflects the selected positive sample.
* [Illustrated paths](results/figure3_examples.json) contain the two decoded paths, truth, probability of first mutation at each position, partial observations and five stopped samples. Positions in the observation dictionary are one-based. The first entry of the first-hit array corresponds to position 1.

## Length sweep

The [sweep plot](../figures/dna_length_sweep.pdf) separates the original genomes from the additional simulations. The [CSV](results/length_sweep.csv) contains one row for each length 2 through 100, inclusive. The prior uses exact first-hit masses. Its complement decays asymptotically with factor 0.8905718454 per extra position. Columns beginning with `original_` summarize the 500 genomes grouped by their realized lengths.

Columns beginning with `fixed_` use 500 additional positive genomes for every length from 19 through 100. Six runs of at least three positions followed by `end` give the minimum length of 19. [fixed_length.py](fixed_length.py) draws by forward filtering and backward sampling under C1–C4 with first end at the specified length. The seed for each length is `[23, T]`. Inference omits all biological constraints and uses the full observed sequence. Blank fields in the CSV indicate that no genomes were available in that group.

The [raw sweep](results/fixed_length.npz) holds the 41,000 paths, observations and posterior probabilities. Index the first two axes by length row and replicate. `lengths` gives the horizon at each row. Codes index `states` and `alphabet` from zero, with −1 padding after the last position. Use `numpy.load` without pickle.

## Table 3 and audit

Run [dna_learning_results.ipynb](dna_learning_results.ipynb) to regenerate [table3.csv](table3.csv) and the [three learning plots](learning_figures/) from [the saved histories](learning_data_gem_v3.json). The original experiment used 20 trials of 50 sequences each, length 60 including the terminal position. The three methods shared their initialization and observations within a trial. Run `python dna_learning.py` only for a full new fit. Its default output is `learning_data_gem_v3_rerun.json`. The separate 30-position demonstration in the figure notebook is disabled by default.

Run `python audit_dna.py` for independent checks of the constrained Figure 3 calculations, the 1,000 training paths, all initial objectives and the two forward–backward computations in the first GEM update. See the [saved output](results/audit_output.txt). Rerunning these checks does not re-fit all 20 trials to convergence.
