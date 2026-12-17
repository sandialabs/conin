# Energy grid · Figure 4 and Table 4

The **12-hour schedule** is the primary analysis. It uses six observations, at hours 0, 12, 24, 36, 48 and 60. [Figure 4a](energy_results/12h/latent_paths.pdf), [Figure 4b](energy_results/12h/resource_paths.pdf), [Table 4 summary](energy_results/12h/summary.csv), [trial scores](energy_results/12h/trials.csv) and [paths](energy_results/12h/table4_paths.npz) are included.

The six-hour schedule follows the text of §6.2 in draft 22. It is an alternate analysis of the same trajectories and observation noise. Its plots and path archive sit in `energy_results/` alongside the [comparison of all settings](energy_results/comparison.csv). The [results notes](energy_results/README.md) explain the metrics and both schedules.

## Reproduce the results

From this directory, run the following command with NumPy, SciPy, PyTorch and Matplotlib installed.

```sh
python rerun_energy.py
```

The script uses the CPU and seed 67. It recomputes 100 paired trials for both schedules and the diagnostic comparisons, replacing the generated CSV, NPZ and PDF files in `energy_results/` and `energy_results/12h/`. Each schedule uses the first trial for Figure 4.

The [executed notebook](continuous_rerun.ipynb) runs the same study and checks the sampler against numerical integration. It requires Jupyter with a Python kernel. Run `python audit_energy.py` for separate checks of the archived simulator, decoder scores and budget constraints. The audit prints diagnostics without changing saved results.
