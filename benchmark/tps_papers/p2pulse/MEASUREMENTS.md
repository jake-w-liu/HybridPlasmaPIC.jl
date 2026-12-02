# Measured P2 pulse experiment

Native Julia 1.13.1, ComplexF64, one Julia thread and one BLAS thread. Each trajectory was initialized separately from physical inputs; the analytic magnetic pulse is the only perturbation. No random seed, saved time path, precomputed operator, mode or previous trajectory entered generation. The same generic pulse contains both reflection sectors; extracting each by an orthonormal fold is equivalent to evolving its separately projected pulse on the tested linear system. Those two linear projections are **not** statistically independent experiments.

## Extraction versus independently computed open modes

Principal DMD: final 300 time units ending at 600, requested rank 40, mapped midpoint exponent. Open fields/roots came from the separate native `p2modes` coarse electromagnetic open calculation **after** the highest-amplitude positive-frequency candidates were fixed. Projection for the overlap is to the common degree-five source basis on 24 cells; phase-aligned pulse profiles for plotting retain all their coefficients.

| parity | open γ+iω | measured γ+iω | folded six-field overlap | final-amplitude rank (of 8) |
|---:|---:|---:|---:|---:|
| -1 | 0.02552391852 + 0.89415416457i | 0.02552340008 + 0.89415349957i | 0.9999999995 | 1 |
| 1 | 0.02603083827 + 0.87212031302i | 0.02603056464 + 0.87211886147i | 0.9999999908 | 3 |

Principal pulse growth gap = `0.000507164556`, vs open `0.000506919741`, difference `2.44815486e-07`. All 20/20 rank/window combinations preserve the positive-minus-negative-sector ordering. The nine fits at ranks 40/60/80 and final windows 200/250/300 span 504.794–507.315 × 10⁻⁶. The `+` principal mode has only 17.40% of the leading fitted final amplitude: picking the strongest oscillation would identify the wrong branch.

## Population removal on identical pulses

The numbers below are normalized target-band electric amplitudes from a 128-unit Hann window, using both frequency signs; ratios and slopes are on **identical** window centers in both controls. The sign of a finite-band slope is not a proof that no modes at another frequency grow. The localized-cold coefficient and the two parity-projected initial magnetic norms were identical in each pair.

| grid | parity | on/off at t=423.5 | on slope | removal slope (centers 203.5–423.5) |
|---|---:|---:|---:|---:|
| paper | -1 | 64436.88 | 0.0228491 | -0.0086208 |
| paper | 1 | 137743.5 | 0.0220766 | -0.0090664 |
| lean | -1 | 657480.4 | 0.0301557 | -0.0089247 |
| lean | 1 | 168207.5 | 0.0282595 | -0.0072367 |
| pilot | -1 | 1.081581 | -0.0152653 | -0.0154559 |
| pilot | 1 | 1.215408 | -0.0181501 | -0.0185222 |

The reduced `pilot` misses the target-band instability altogether; both driven slopes are negative. The multi-parameter `lean` grid grows, but its absolute mode frequencies, weighted shapes and relative amplification do not converge to manuscript accuracy. Those runs are retained, not promoted to reference results.

## Resolution and independent constraints

Each row below is *newly evolved* through t=600 with the component present. `field5` reduces only Maxwell degree 7→5; `phase1` reduces only stored phase subdivisions 4→1. The last column bounds the absolute `+` growth error, versus the independent open root, over **all 20** post-hoc rank/window matches.

| setting | principal γ− | principal γ+ | principal gap | overlaps (−, +) | max abs + growth error |
|---|---:|---:|---:|---:|---:|
| paper | 0.025523400 | 0.026030565 | 0.000507165 | 0.9999999995, 0.9999999908 | 1.393798e-05 |
| field5 | 0.025463141 | 0.025915164 | 0.000452023 | 0.9999553456, 0.9999575760 | 0.0001240148 |
| phase1 | 0.024761693 | 0.025332830 | 0.000571137 | 0.9998510785, 0.9998803401 | 0.0007089877 |
| lean | 0.020699636 | 0.030807209 | 0.010107573 | 0.8676561151, 0.8749372253 | 0.004777751 |

| trajectory | max six-equation Maxwell defect | max relative field-energy defect | max weak continuity | max electric Gauss |
|---|---:|---:|---:|---:|
| paper_on | 4.68e-15 | 1.65e-12 | 0.010935 | 0.011527 |
| paper_off | 3.46e-15 | 1.87e-12 | 0.013823 | 0.039991 |
| field5_on | 4.32e-15 | 1.65e-13 | 0.010485 | 0.042558 |
| phase1_on | 4.24e-15 | 3.73e-12 | 0.011182 | 0.012879 |
| lean_on | 4.58e-15 | 2.3e-13 | 0.20077 | 0.20066 |
| pilot_on | 1.64e-15 | 1.74e-14 | 0.49988 | 0.94999 |

Sampled at the first two steps, every 10 time units, and the endpoint. The last two columns use independently observed charge/current and 64 continuous sine tests: these maxima are **not** roundoff-level Maxwell residuals. Here weak diagnostics use the whole off-center pulse, not separately maximized sector defects. The final removal sample has absolute continuity and electric Gauss defects 2.82e-15, 6.26e-15, respectively.

## Independent checks, cost and evidence

- The direct array check built the published Python/C++ physical IVP afresh from the pinned source closure on the pilot grid (x86 extended-precision geometry). The `on`/`off` source fields at **81 times** through t=80 (160 implicit steps each) differ from native by at most 9.97e−13 and 9.26e−13, respectively, in full six-field relative norm. All component-relative discrepancies were <2.1e−12. Independent production 64-test continuity, electric/magnetic Gauss diagnostics agree to <1.0e−12 relative on these audits. A Linux-only `/proc` RSS display prevented the initial verifier from running on macOS; only that informational hook was disabled, never a numerical method.
- NumPy independently repeated the whole band calculation on the *new* raw histories and verified beam-pair identity. SciPy independently re-fit all eight positive-frequency candidates in each parity of the principal driven window. On the paper grid the maximum mapped-exponent discrepancy was 2.15e−13; all sixteen folded profile overlaps were unity at the displayed precision. No pole was supplied to either fit.
- Scoped Julia tests: **421/421** including 62 pulse assertions and the neighboring kinetic/mode checks. The initial analytic whole-line norm test at degree seven exposed a finite projection loss (relative squared-norm difference 2.89e−9); the corrected test checks convergence, the analytic norm in the enriched space and equality of shared coefficients. Post-format t=0:10 pilot source snapshots were byte-identical. Corrupt/incomplete time histories were rejected. Full package MPI/device/JET tests were not run for this worker.

Single-thread wall costs (seconds, loaded host, including each process's compilation where applicable; peak RSS is the process high-water mark, not solver-only storage):

| run | orbit states | cold states | t final | build s | evolution s | total s | peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| paper_on | 4,516,992 | 27,648 | 600 | 140.6 | 1720.6 | 1862.0 | 2.03 |
| paper_off | 4,516,992 | 27,648 | 500 | 143.0 | 1041.0 | 1184.1 | 2.10 |
| field5_on | 4,516,992 | 27,648 | 600 | 129.2 | 1238.8 | 1368.8 | 1.97 |
| phase1_on | 1,129,248 | 27,648 | 600 | 125.6 | 591.8 | 717.6 | 2.12 |
| lean_on | 776,448 | 9,216 | 600 | 63.1 | 570.8 | 635.3 | 1.01 |
| lean_off | 776,448 | 9,216 | 500 | 64.0 | 354.8 | 419.1 | 1.10 |
| pilot_on | 13,392 | 576 | 500 | 3.7 | 24.7 | 29.5 | 1.07 |
| pilot_off | 13,392 | 576 | 500 | 2.1 | 6.4 | 8.7 | 1.07 |

Local evidence: `/private/tmp/tps-development.tSdZTQ/p2pulse/`. `RUN_RESULT.json`, `SHA256SUMS`, `actual-commands.txt`, `reproduce.sh`, the `.log` files, every table and raw `fields.c128`, all folded DMD profiles, post-hoc comparison tables and `figure4-paper.pdf`/`figure4-lean.pdf` are outside Git. `evolution-build-src/` matches exactly the primitive generator committed in `50f112d`; early jobs were launched with that code present before that commit, so their `run.toml` records preceding HEAD `d16dee4`. `reproduce.sh` is a linear replay of the component commands, not evidence of a second full identical paper-grid campaign. No saved paper pulse/operator or frequency mode was used to initialize a trajectory or select DMD multipliers. Results test the represented 24-cell kinetic problem; they do not certify the continuum pole census or all-time stability.
