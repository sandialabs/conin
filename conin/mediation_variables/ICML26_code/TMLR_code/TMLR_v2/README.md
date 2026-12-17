# TMLR replication files

Start with [the figure PDFs](figures/), [DNA results](dna/README.md), [energy results](energy/energy_results/README.md) or [the ILP–MVR checks](ilp/README.md). The notebooks contain executed outputs. All paths and helper modules are local to this folder.

## Files for the manuscript

| Item | Main files |
|---|---|
| Figure 3 | [a · decoding](figures/dna_inference.pdf) · [b · posterior histogram](figures/dna_satprob.pdf) · [c · first mutation position](figures/dna_satTime.pdf) · [d · stopped samples](figures/dna_sampling.pdf) |
| DNA comparisons | [Prior and posterior](figures/dna_prior_posterior.pdf) · [Unconstrained length sweep](figures/dna_length_sweep.pdf) · [Density version of 3b](figures/dna_satprob_density.pdf) |
| Table 3 | [Learning results](dna/table3.csv) · [reporting notebook](dna/dna_learning_results.ipynb) · [learning plots](dna/learning_figures/) |
| Figure 4, every 12 hours | [a · demand](figures/latent_paths.pdf) · [b · generators](figures/resource_paths.pdf) |
| Table 4, every 12 hours | [Summary](energy/energy_results/12h/summary.csv) · [100 paired trials](energy/energy_results/12h/trials.csv) · [both schedules](energy/energy_results/comparison.csv) |

The 12-hour schedule matches the observation spacing in the draft figure. The alternate six-hour schedule matches the draft text. The corresponding mean constrained-minus-unconstrained score gaps are −1.960 ± 0.687 and −1.686 ± 1.164. Both schedules yielded 100 infeasible unconstrained estimates and zero infeasible constrained estimates. The original reported hourly excess of 5.192 was not reproduced.

## Quick check using saved data

From this folder, run `python verify_results.py` with NumPy installed. This reads the stored records, checks the aggregate results and prints the DNA probabilities and energy gaps. The check requires no new simulation or training.

## Reproduce the experiments

Use a Python 3.11 environment. The [requirements](requirements.txt) pin the tested package versions. The scripts use CPU by default for the figure and audit runs. Either open the notebooks from their respective directories or run the following commands from this folder.

```sh
python -m pip install -r requirements.txt
python dna/reproduce_dna.py
python dna/audit_dna.py
python energy/rerun_energy.py
python energy/audit_energy.py
python ilp/audit_ilp.py
python verify_results.py
```

* [DNA notebook](dna/dna_clean.ipynb) and [DNA script](dna/reproduce_dna.py) write to `dna/reproduced/`. The script checks the new probabilities against the saved reference. Table 3 uses the separate 60-position experiment. Its full historical fit is included as saved histories. The audit replays the data, initialization and first update.
* [Energy notebook](energy/continuous_rerun.ipynb) and [energy script](energy/rerun_energy.py) regenerate both observation schedules in `energy/energy_results/`. The PDFs in `figures/` remain a snapshot.
* The ILP check uses the actual Pyomo model and SciPy's HiGHS solver for small problems. The archive contains the original Figure 5 image for reference. Raw Gurobi and GPU timing data were unavailable, so the checks establish numerical agreement only.
