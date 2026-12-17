# Energy grid and ILP comparison audit

Scope covers Sections 6.2 and 6.3 of CONIN_TMLR (22), with the experiment code at revision `43972fc`. The checks run on CPU. Neither experiment imports the DNA promoter or duration code.

**Update.** The [completed energy rerun](energy_results/README.md) supersedes the diagnostic results below for Figure 4 and Table 4. The ILP and MVR implementations passed the numerical checks below. For Figure 5, recover the original instances, timing records and solver statuses or repeat the benchmark with paired inputs before citing the timings.

## Figure 4 and Table 4

1. **The observation schedule changes the scores.** Section 6.2 specifies observations every six hours. The [notebook](continuous_statespace.ipynb#L115) and the six markers in Figure 4a use hours 0, 12, 24, 36, 48 and 60. All three paths and the six observation values from the seed 67 example match the PDF coordinates to within $10^{-6}$ in data units. On the notebook's 200-state grid the maximum 72-step log path mass with no observations is −259.691664. Each [unit Gaussian emission](../continuous_states.py#L101) contributes at most −0.918939. With 12 observations the joint log score therefore cannot exceed **−270.718926**. Both Table 4 means (−266.576 and −268.706) exceed that bound. Six observations give a compatible bound of −265.205295. This check assumes the repository's grid and normalized Gaussian log densities. Historical scoring code and trial records are missing.

2. **The grid violates the condition for Appendix H.** [Uniform bins](continuous_statespace.ipynb#L67) straddle the jumps at ±1, ±2 and ±3. At hour 12, the illustrated true value 1.028385 adds one generator. Its bin center 0.997958 adds zero. Projecting this feasible trajectory onto the grid changes four resource increments and violates bounds at hours 12, 18, 25, 26, 45, 46 and 48. In 100 fresh feasible simulations the projection changed 77 resource histories and made 72 infeasible. The constrained decoder itself produced feasible grid paths. To meet the theorem's hypothesis, place boundaries at each jump, assign ties consistently with the resource function, and define the tail bins. Also round near-integer values before applying [floor and ceiling](continuous_statespace.ipynb#L83). Floating-point error changed 11 lower and four upper bounds relative to the intended repeating 24-hour pattern in this environment.

3. **The simulation law differs from the stationary Gaussian model conditioned on feasibility.** The [simulator](../continuous_states.py#L486) starts at a fixed zero and uses unit variance for the first draw before truncation. Section 6.2 and the decoder use stationary variance $1/(1-0.9^2)$. At each step the simulator truncates to immediate feasibility. Under whole-path conditioning, each candidate must also be weighted by its probability of meeting all future bounds. With the notebook's bounds the probability of a positive first resource increment is 0.18857 under the simulator and approximately 0.55127 under the stated model conditioned on all 72 bounds. Backward Gaussian integration with 32 and 48 Gauss–Legendre points per interval agreed to the displayed precision. If local truncation is intentional, describe this generator and the difference from the inference model. Otherwise simulate from the globally conditioned model and specify any discretization used.

4. **The archived loop cannot reproduce the table.** The [batch](continuous_statespace.ipynb#L205) omits the seed, and the [simulator](../continuous_states.py#L436) creates a fresh generator with seed zero on every call. After fixing only the function calls, every path would repeat and the standard deviations would be zero. [Budget excess](continuous_statespace.ipynb#L180) is summed over 72 hours without division by 72. The helper module is in the parent directory, and neither decoder accepts the requested `return_logprob=True` keyword. Use an advancing random generator, compute per-path mean excess, and retain each trial's scores, paths and seed. Keep the seed 67 example separate from the batch, which overwrites the plotting variables. [Figure 4b's lower limit](continuous_statespace.ipynb#L426) clips the unconstrained path at −5 although it reaches −22.

### Sensitivity to observation spacing

These are diagnostic runs with a single advancing NumPy generator seeded at 67. Each row uses the same 100 underlying trajectories, the original simulator and the original grid. The statistics are means and population standard deviations. The [revised experiment](continuous_rerun.ipynb) addresses the issues above.

| Spacing | Unconstrained score | Constrained score | Constrained minus unconstrained | Unconstrained mean hourly excess |
|---|---:|---:|---:|---:|
| 12 hours | −266.714 ± 0.929 | −268.930 ± 1.579 | −2.216 ± 0.812 | 8.643 ± 6.953 |
| 6 hours | −276.122 ± 2.096 | −277.944 ± 2.558 | −1.822 ± 1.289 | 6.721 ± 5.015 |

All 100 unconstrained paths breached the budget under both schedules. All constrained paths respected it. Independent dynamic programming indexed by the absolute budget reproduced both Torch paths and scores on the default and illustrated examples. The qualitative feasibility comparison survived this check.

## Figure 5

**Numerical correctness.** On 12 small problems, exhaustive enumeration, MVR Viterbi, independent maximization over all permissible start positions and the [Pyomo ILP](ILP_script/algorithms.py#L135) agreed to within $2\times10^{-15}$ in joint log score. The ILP check passed the actual Pyomo objective and binary constraints to SciPy's HiGHS solver. On 150 fresh instances with the Figure 5 dimensions (25 per horizon, 50 through 300), CPU MVR returned feasible paths with scores within $2.8\times10^{-12}$ of the independent optimum. The full-size check covers MVR only. The ILP and GPU timing results remain unverified because Gurobi, an A100 and the raw timing arrays were unavailable.

**Workloads.** The [MVR notebook](TMLR_comparisons.ipynb#L1257) generates a Torch HMM using seed 42. The [ILP driver](ILP_script/run_this.py#L21) generates a separate unseeded NumPy HMM. Each draws its own observations. The [Torch](../ICML_comparisons.py#L125) and [NumPy](ILP_script/helper_functions.py#L113) generators plant states 1 through 9 after the first zero and retry if the block does not fit. This is a valid synthetic workload if disclosed. It differs from ordinary HMM simulation and from conditioning on a hit anywhere. For a paired comparison, save one HMM and all input sequences, pass the same instances to both methods and verify feasibility and objective agreement before aggregating times.

**Reproducibility.** The driver calls `torch.from_numpy` without importing Torch and writes `data.json`. The [notebook](TMLR_comparisons.ipynb#L1401) reads `data_ilp.json`. Neither that file nor `data_mvr.json` is present. The notebook also needs the parent directory on its import path. Its [two-argument call](TMLR_comparisons.ipynb#L1348) matches revision `f03e8cb`, while the [current function](../ICML_MVRseq.py#L209) accepts the HMM, constraints and observations and runs preprocessing internally.

**Timing and failure handling.** The [ILP timer](ILP_script/algorithms.py#L221) covers the solver call, excluding model construction and path extraction. The original MVR timer excludes preprocessing. A failed ILP solve returns −1, which the [driver](ILP_script/run_this.py#L53) records before checking success. The [plot](TMLR_comparisons.ipynb#L1447) includes all recorded times. The missing data preclude determining whether failures affected Figure 5. Retain per-run statuses, report failures separately, define timing boundaries, synchronize GPU timing and save the raw records. The error bars represent empirical 2.5th and 97.5th percentiles of individual runs. Appendix I should use a consistent state indexing convention, length $L$, start indicator $a_s$, and $L+1$ memory states including the completed state.

## Related observations outside the requested comparison

* Both [beam decoders](../ICML_beam_search.py#L47) initialize a hidden state before consuming any observations and then append one state per observation. Both returned 101 states for 100 observations. [Figure 6b](TMLR_comparisons.ipynb#L1123) evaluates the entire path, so repeat that comparison with the first emission attached to the initial state and exactly 99 subsequent transitions.
* The [scaling notebook](multi_constraint_scaling_updated.ipynb#L465) logs runs at nine constraints through completion with no printed error. Check the hardware and archived records before asserting that more than eight could not fit on the GPU.

## Reproduction

Run `python audit_energy.py` and `python audit_ilp.py` in the project environment. Both checks are read-only. They use NumPy, SciPy, Torch, Munch and Pyomo. Neither script edits notebooks or writes experiment results.
