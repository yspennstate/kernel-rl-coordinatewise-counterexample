# Linear minimax regret under coordinatewise RKHS transition bounds

Yitzchak Shmalo

A uniform reproducing kernel Hilbert space (RKHS) norm bound on each next-state probability mass function does not, by itself, guarantee sublinear regret. We give a fixed countable-state, two-action family with known rewards, a strictly positive definite kernel with diagonal at most 3/4, and transition-coordinate norms at most 2. Its maximum information gain is O(log^2 T), yet its minimax expected regret on fresh initial contexts is exactly (H-1)T/2. More generally, a prescribed context schedule has minimax expected regret (H-1)D_T/2, where D_T is its number of distinct contexts. A fixed bounded continuation function, itself in the RKHS, has a Bellman expectation outside the RKHS. Finite restrictions exclude uniform information-gain-only guarantees even on finite domains. The infinite example is not compact in kernel distance and uses counting measure of infinite mass; it does not settle compact Sobolev or finite-reference-measure versions of the problem.

## Files

- `kernel_rl_coordinatewise_counterexample.pdf`, `.tex`: the paper and its source.
- `fig1_*.pdf`, `fig2_*.pdf`, `fig3_*.pdf`: the three figures.
- `make_figures.py`: recomputes the exact figure data (written to `figure_data/`) and the figures, and writes
  `figure_checks.json`.
- `verify_construction.py`: exact rational checks of the construction (kernel, column norms, information-gain
  constants, finite minimax values); writes `construction_checks.json`.
- `verify_independent.py`: a second check written separately from the first.
- `requirements.txt`: pinned Python packages.

## Reproducing the checks

    python -m pip install -r requirements.txt
    python verify_construction.py
    python verify_independent.py
    python make_figures.py

The checks are finite and exact. The proofs in the paper, not the computations, establish the infinite statements.

## Citation

Y. Shmalo, Linear minimax regret under coordinatewise RKHS transition bounds, 2026.
