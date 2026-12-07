# Computations

Five independent, runnable Python verification scripts (Python 3 + SymPy/NumPy/SciPy only). Each exits with code 0 and prints the key numbers used in the manuscript.

- `01_symbolic_amplitudes.py` — symbolic tensor contractions, canonical partial-wave normalization, N_eff^SM = 283/3, tree-level bounds, crossing-symmetric scan.
- `02_theorem1_nogo_audit.py` — Theorem 1 pole/winding-number audit and 900-point three-phase scan.
- `03_algebraic_msti_vertex.py` — Section 4 sunset integral and algebraic mSTI vertex model. Note: weights (0.65, 0.28, 0.07) are phenomenological truncation-weight inputs, not a Wetterich-flow solution; Lambda_V^eff depends on the crossover ansatz.
- `04_theorem2_hankel_eikonal.py` — Theorem 2 Hankel-transform thresholds and m_IR scan.
- `05_shockwave_absorptive_scan.py` — Section 6 shockwave trapped-surface and absorptive-model scan (Tier-3 phenomenological ansatz; numbers quoted to ~2 significant figures).

Verified by running all five scripts on 2026-12-08; all exit 0.
