# Checked fresh forecasts

These are [native retained-history experiments](FRESH.md), not forecasts from the archived compact marginals. All have 200,000 reference markers. Seeds 744/746 use preparation step 0.04; independent seed 747 uses the manuscript half step, 0.02. The retained fall step is 0.0025 for all three. Only the prescribed drive and the τ=160.1125 observation enter each advance.

**34 in-bracket predictions in 36 fixed reconstructions.** 2 predictions lie outside a measured bracket. Models without an observed bracket: 0; without a forecast crossing: 0. The 12 reconstructions for a seed use the same particles. These are not 36 independent event forecasts.

### Primary model: electron width 0.35, measured Gaussian ions

| Seed | Predicted τ (τ−160) | Observed τ bracket | Endpoint P | In bracket / 12 | No bracket | No crossing |
|---|---|---|---|---:|---:|---:|
| 744 | 160.12845000 (0.12845000) | [160.1250, 160.1350] | -0.0121583, +0.0196949 | 12/12 | 0 | 0 |
| 746 | 160.12833739 (0.12833739) | [160.1250, 160.1350] | -0.0148745, +0.0139703 | 10/12 | 0 | 0 |
| 747 | 160.12043018 (0.12043018) | [160.1125, 160.1250] | -0.0243364, +0.0152369 | 12/12 | 0 | 0 |

Signed primary margins from contemporaneous histograms, not predictions. Column times are **τ−160**.

| Seed | 0.1125 | 0.125 | 0.135 | 0.150 | 0.165 | 0.175 |
|---|---:|---:|---:|---:|---:|---:|
| 744 | -0.0531401 | -0.0121583 | +0.0196949 | +0.0718965 | +0.0664012 | +0.0599182 |
| 746 | -0.0520820 | -0.0148745 | +0.0139703 | +0.0574737 | +0.0487119 | +0.0504120 |
| 747 | -0.0243364 | +0.0152369 | +0.0275939 | +0.0651454 | +0.0651039 | +0.0651274 |

### Predictions outside brackets and unavailable comparisons

| Seed | Electron width | Ions | Predicted τ−160 | Observed τ−160 | Outcome | Distance (µs) |
|---|---:|---|---:|---|---|---:|
| 746 | 0.25 | KDE_0.25 | 0.13058426 | [0.1350, 0.1500] | early | 76.191 |
| 746 | 0.25 | KDE_0.35 | 0.13029437 | [0.1350, 0.1500] | early | 81.193 |

The independent SciPy calculation checked all 216 reconstructed margins from 18 distinct particle observations, including sign and missing-minimum agreement. Maximum absolute differences: 1.12e-12 in P and 2.23e-14 in phase. Maximum source-current increment error: 6.25e-17. A measured bracket is between adjacent particle estimates, not a sampling confidence interval. No bootstrap/onset-time uncertainty is inferred here.

At τ=160.15 and velocity 0.04, the signed primary electron-slope errors (forecast / particle − 1) are -4.158%, +0.413%, +7.246% for seeds 744, 746 and 747, respectively.

**Separate spectral result:** at τ=160.15, the bound retained-state `K=0.14` growth rates γ/ωpe for seeds 744, 746 and 747 are +8.256345e-05, +5.958814e-05, +7.203808e-05. These poles were read after scoring; they neither determine nor replace the `P=0` brackets.

**Conditional archive regression:** using the original pinned compact inputs instead, 33/36 predictions remain inside their own brackets; three miss, by at most 10.877 µs. The rerun produced byte-identical prediction, shape, observation and skewness CSVs and the same comparison JSON as the conditional benchmark.

### Provenance of the checked runs

Julia 1.13.1, arm64 macOS; one Julia/BLAS/OpenMP thread. Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0 for the independent check. Seed 747 was prepared in 8,002 steps and continued from its own v2 cutoff `ff952b9cb735bbaad0538d0bc93d334829a94fbadbecdbc017950a9db09250b0` for 161 retained steps. No extra seed was used. The checked branch completion SHA-256 values below identify the actual scored branches, not universal hashes of stochastic outputs.

- Seed 744: `48d68aad1a557205d26334248c4263cd52bdd5f2119f355237abcfec76e5633d`
- Seed 746: `4924d6d01f3f489297efef66206f508dd8a5ed9b34cd7ff6fe3128b7f1fdff29`
- Seed 747: `918ab1e7c439414df1381c2f53db6de3004cd6920c46340b831afe1d873aadd0`
