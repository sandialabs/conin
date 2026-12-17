# Figure 5 correctness audit

Run this CPU check from the `ilp` directory. All experiment modules are included. SciPy supplies HiGHS, so the check runs without Gurobi or a GPU.

```sh
python -B audit_ilp.py
```

The [saved terminal output](audit_output.txt) was produced with Python 3.11.15, NumPy 2.4.3, SciPy 1.17.1, PyTorch 2.11.0, Pyomo 6.10.1 and Munch 4.0.0.

## Results

- On 12 small instances, HiGHS solved the Pyomo integer program. Its feasible solutions, Viterbi with mediation variables, an independent dynamic program and exhaustive enumeration agreed in optimal joint log score to within 1.78 × 10⁻¹⁵.
- On 150 fresh instances at Figure 5 dimensions, Viterbi returned feasible paths and matched the independent optimum to within 2.73 × 10⁻¹². This check used 20 hidden states, 10 emission symbols and 25 trials per horizon from 50 to 300 in steps of 50. The generator planted the contiguous block 0 through 9 after drawing the first zero. Only the small cases included ILP solves.

## Archived timing reference

The [original timing plot](figure5_archived_timing_reference.png) is the unchanged PNG embedded in the ILP comparison cell of `TMLR_comparisons.ipynb`. The raw trial timings and solver statuses were unavailable. The archived drivers generated separate HMMs and observations. The correctness checks above cannot verify the plotted Gurobi and GPU timings. A fresh runtime comparison should use paired inputs and retain the individual runtimes and solver statuses.
