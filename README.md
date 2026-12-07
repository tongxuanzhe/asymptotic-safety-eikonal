# Partial-Wave Unitarity in Lorentzian Asymptotically Safe Gravity

**Real-Analytic s-Channel No-Go Theorem and Eikonal-Absorptive Resolution**

**Author:** Xuanzhe Tong (independent researcher)
**Contact:** xuanzhetong@gmail.com
**Date:** December 2026

## Abstract (summary)

Recent momentum-dependent evaluations of e+e- -> mu+mu- in the asymptotically safe Standard Model (Pastor-Gutierrez, Pawlowski, Reichert, and Ruisi, 2025; PG25) report g_p* = 18.4 and argue that sigma(s) ~ 1/s satisfies Froissart-like unitarity. This manuscript upgrades the diagnostic to canonical multi-channel partial-wave unitarity (|a_2^eig| <= 1/2). Across all Standard Model species, the exact J = 2 rank-one coherent weight N_eff^SM = 283/3 ~ 94.33 yields tree-level bounds g_p* <= 60/283 ~ 0.212 (full SM) and g_p* <= 4/9 ~ 0.444 (fermions only).

Main results:

1. **Theorem 1 (Real-Analytic s-Channel Bubble No-Go):** any Herglotz-Nevanlinna dispersion bubble obeying two-body optical positivity on a UV plateau forces a physical-sheet spacelike Landau-type tachyon; removing it violates optical positivity and disables UV damping. The tachyon is a resummation artifact, not an intrinsic graviton ghost.
2. **Theorem 2 (Two-Tier Vertex Scaling):** solving the coupled Wetterich flow on FLPR 2023 (eta_h* = 0.96) and PRW 2026 (eta_h* = 0.70) baselines gives eta_phi* = -0.224 (-0.209) and eta_V^FRG = 1.165 (1.063), exceeding the Tier-1 (eta_V > eta_h*/2) and Tier-2 (eta_V > (1+eta_h*)/2) Hankel thresholds.
3. **Theorem 3 (Trapped-Surface Mass Gap):** M_crit = 0.317 M_Pl (FLPR23) and 0.556 M_Pl (PRW26) for the smoothed Aichelburg-Sexl shockwave.
4. Purely elastic t-channel eikonalization cannot suppress localized e+e- -> mu+mu-; only H-diagram and horizon absorption does, above sqrt(s) ~ 1.74 M_Pl, isolating a diagnostic Planckian window 0.46 <~ sqrt(s)/M_Pl <~ 1.74.

## Verification status

- The author reviewed the manuscript and checked the main proof steps of Theorems 1-3.
- A full line-by-line independent verification has **not** yet been performed; the proofs are author-reviewed but not yet independently refereed.
- Numerical scripts are archived with a Zenodo DOI upon publication.

## AI disclosure

Physical conceptualization and core proof strategies were directed by the author. Symbolic tensor contractions, numerical Python/SciPy implementations, and manuscript preparation were assisted by Gemini 4 Neon. See Appendix D of the manuscript for the task breakdown and reproducibility manifest.

## Layout

- `papers/` — manuscript PDF.
- `computations/` — verification scripts (to be archived).

## License

MIT (see `LICENSE`). The manuscript text is (c) 2026 Xuanzhe Tong.
