# Section 6.2 rerun

The [executed notebook](../continuous_rerun.ipynb) and [command-line script](../rerun_energy.py) reproduce these outputs. The original [experiment notebook](../continuous_statespace.ipynb) is unchanged. Run `python rerun_energy.py` in the project environment to regenerate the CSVs, paths and plots.

## Table 4 with observations every six hours as described in §6.2

| Metric over 100 paired trials | Unconstrained | Constrained |
|---|---:|---:|
| Discretized joint log score | −277.279 ± 1.441 | −278.966 ± 1.907 |
| Paths breaching at least one bound | 100% | 0% |
| Time-averaged budget excess | 7.240 ± 5.685 | 0 |

The mean within-trial difference in score (constrained minus unconstrained) was −1.686 ± 1.164. All deviations are population standard deviations across 100 trials. We compute the difference before rounding. The score includes the grid initial and transition log masses and all twelve observed Gaussian log densities. Both decoders use the same score. The constraint restricts the search without adding a conditional normalizing constant.

The first trial supplies [Figure 4a](latent_paths.pdf) and [Figure 4b](resource_paths.pdf). The unconstrained cumulative count first becomes negative at hour 16 and reaches −9. The constrained estimate stays within bounds for all 72 hours.

## Table 4 with observations every 12 hours as plotted in Figure 4

[Section 6 of the executed notebook](../continuous_rerun.ipynb#L236) uses the same 100 trajectories, emission noise, grid and budget bounds. Only hours 0, 12, 24, 36, 48 and 60 are observed. Use this section to regenerate the separate 12-hour files.

| Metric over 100 paired trials | Unconstrained | Constrained |
|---|---:|---:|
| Discretized joint log score | −268.724 ± 0.737 | −270.684 ± 1.248 |
| Paths breaching at least one bound | 100% | 0% |
| Time-averaged budget excess | 8.616 ± 6.899 | 0 |

The mean paired score difference was −1.960 ± 0.687. The joint scores include six observed emission densities, so compare the within-trial gap and feasibility across schedules. The 12-hour [Figure 4a](12h/latent_paths.pdf) and [Figure 4b](12h/resource_paths.pdf) use the first trial. The unconstrained count becomes negative at hour 8 and reaches −12. The [summary](12h/summary.csv), [individual records](12h/trials.csv) and [paths](12h/table4_paths.npz) are saved separately. The twelve-hour calculation reproduced all 100 records from the earlier sensitivity check.

## What explains the discrepancy?

* **Schedule.** Figure 4 in draft 22 matches seed 67 with six observations at hours 0, 12, 24, 36, 48 and 60. Section 6.2 calls for twelve observations spaced six hours apart. On the archived grid the best possible 72-step path without observations scores −259.691664. Each unit Gaussian log density is at most −0.918939. The six-hour setup therefore cannot score above −270.718926 under the archived scoring convention. The reported means of −266.576 and −268.706 exceed that bound. Using the same 100 legacy simulations with an advancing generator, changing just the spacing from 12 to 6 hours moved the mean scores from −266.714 and −268.930 to −276.122 and −277.944.
* **Replicates and reporting.** The archived loop omits a seed, which resets the simulator to seed zero each trial. It requests an unsupported score keyword. Fixing that keyword alone would repeat one data set, with zero dispersion. The excess helper sums the distances outside the allowed interval. The reported hourly metric requires dividing this sum by 72. For the default trial, 481 becomes 6.681. The 12-hour rerun with distinct draws gave 8.643 ± 6.953. The original 5.192 ± 4.420 could not be traced to a saved set of trials. The schedule explains the scale of the original log scores, but the historic calculation of excess remains unresolved.
* **Simulation.** The original code starts at zero with first-step variance one and conditions each transition only on immediate feasibility. We start with the stationary Gaussian and condition on all 72 bounds. A positive first increment has probability 0.18857 under the former and approximately 0.55622 under the latter. The revised bounds repeat exactly every 24 hours. Rounding at integer crossings avoids the 15 off-by-one lower or upper limits seen with the archived formula.
* **Discretization.** The 200 original cells straddle resource thresholds. On the same 100 globally conditioned trajectories, mapping to the old grid made 58 feasible trajectories infeasible. The revised grid preserved every resource increment. Keeping the same data and changing only the decoder grid changed the mean gap from −1.746 to −1.686 and the mean hourly excess from 7.087 to 7.240. Absolute path log masses depend on grid width. Compare score gaps on a common grid.

## Choices and checks

The paper specifies the model, horizon, observation spacing and sample count. The following numerical choices make the rerun reproducible.

* Seed 67 initializes separate NumPy streams for latent proposals and independent observation noise. [The sampler](../energy_sampler.py) proposes a path through intervals using upper bounds on Gaussian transition mass. It draws the continuous values within those intervals and rejects the whole path with the appropriate probability correction. The stationary conditional law is preserved. The sampler and decoder use separate partitions.
* The decoder has 750 cells with representatives at the midpoints of intervals of width 1/15 from −25 to 25. The two outer intervals extend to infinity. This places boundaries at ±1, ±2 and ±3 and keeps the tail representatives far from typical paths. Threshold ties go away from zero. The grid approximates the latent dynamics, while preserving feasibility for every trajectory. The original grid width was approximately 0.06882.
* Independent backward quadrature gave a probability of satisfying all 72 bounds of approximately 4.57049 × 10⁻¹⁰. A separate rejection check with 98,304 proposals accepted 30,098 and estimated 4.59370 × 10⁻¹⁰. The observed fraction of positive first increments was 0.55216.
* The [NumPy dynamic program](../audit_energy.py) uses absolute budget values. We independently checked both paths, the recovered budget and the two joint scores in all 100 primary trials with the [repository Torch routines](../../continuous_states.py#L189). All agreed. The other six-hour generator variants are diagnostic runs on fresh draws. Comparisons between generators include sampling variation.

## Saved data

[comparison.csv](comparison.csv) summarizes eight settings. [trials.csv](trials.csv) retains each paired score and hourly excess. In [table4_paths.npz](table4_paths.npz), `x` and `y` are the 100 × 72 simulated arrays. Only columns `observed` of `y` entered inference. Suffixes `_u` and `_c` denote the two estimates. The archive also contains cumulative budgets, limits, decoder centers and cell edges. All time indices are zero-based.
