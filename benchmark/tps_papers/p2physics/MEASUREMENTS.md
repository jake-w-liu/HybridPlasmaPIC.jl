# Measured open-kinetics checks (nominal source, A = 0.1)

Run on the reference and coarse **physical discretizations**, not by reading
mode checkpoints. Commands, grid definitions and ABI are in [README.md](README.md).
Julia 1.13.1, one Julia and one BLAS thread; Python 3.12.14, NumPy 2.3.5 and
SciPy 1.17.0. The independent compensated-geometry comparator used x86_64
NumPy (63 explicit long-double mantissa bits); native initialization used
Julia BigFloat before converting positive transit measures to Float64.

| Check | Observed result |
|---|---:|
| Closed/passing orbit count, coarse → reference | 520/24 → 924/24 |
| Reference minimum Poisson-compatible ion density | 0.0013798734526285382 at x = −11.370083576874759 (mirror-equivalent minimum at +x) |
| Matching face Φ; localized core tail relative to ambient density at infinity | 1.39179179384545e−12; 8.191310954921111e−46 |
| Maximum cold-current relative Frobenius error vs sparse production solves, both sectors and controls | 5.38e−14 |
| Maximum absolute cold storage/flux/absorber work residual | 7.35e−14 |
| Change in prescribed reference-minus J, Hx=64 vs 48; no absorber vs strength 2 | 0.3882%; 1.1169% |
| Full 768×1280 native trapped matrix vs independent original dense matrix, relative Frobenius error | 2.98e−12 |
| Full 768×1280 native passing matrix, same comparison | 3.42e−13 |
| Worst relative error of a nonzero individual dense component block: trapped; passing | 5.67e−12; 1.09e−12 (all six passing magnetic drive blocks exactly zero) |
| Dense vs independently swept native action, reference trapped; passing | 6.85e−15; 1.48e−15 |
| Worst relative discrepancy across two off-mode frequencies in population currents, ports and trapped density vs production, coarse; reference | 7.80e−12; 1.06e−11 |
| Worst exterior scattering relative error by block (`ff`, `fk`, `kf`, `kk`) | 1.13e−11, 2.40e−9, 1.29e−12, 2.89e−10 |

The cold minus probe used λ=0.031+0.807i; the plus probe 0.047+0.936i.
Reference current norms for two prescribed DG columns were 12.1931563528 and
15.4021848603. The first column of the minus probe had `Re(EᴴJ)=68.1715246983`,
partitioned into storage 12.4314271934, open-face-plus-jump 54.5584281652 and
Hermite absorption 1.18166933975. These **unhalved** field pairings are not modal
work rates. Each exterior block was compared on both faces, both frequencies,
Maxwell and Poisson exteriors, N_ext=24 and 32. The comparison is in common
characteristic coordinates, not individual eigenvector phases.

## Refinement and adverse results

For identical smooth lab-frame fields projected separately on the two grids,
`||J_coarse−J_reference||/||J_reference||` on the common spatial quadrature:

| Sector | beam | trapped plateau | passing | localized cold |
|---|---:|---:|---:|---:|
| minus | 8.3360e−4 | 2.5765e−4 | 4.2912e−5 | 4.5551e−4 |
| plus | 2.2841e−3 | 4.7132e−4 | 7.0609e−5 | 4.9004e−4 |

The independently projected continuum density is not identical to the finite
orbit measure. Relative coefficient errors (coarse → reference) were:

- beam: 1.75e−10 → 2.67e−12;
- trapped plateau: **5.21e−5 → 2.85e−4** (worse on the reference grid);
- passing: **2.481e−3 → 2.481e−3**, essentially unchanged (both use 24 half-range nodes);
- total trapped: 4.15e−5 → 2.27e−4.

The largest change of the continuum projection itself, increasing quadrature
from 48 to 80 spatial points per cell, was 7.16e−10. Agreement between the two
implementations does not remove these finite-resolution effects, prove monotonic
convergence of a global eigenvalue, or verify outer photon-feedback elimination.

## Scope of validation

- 525 assertions across the six `test_tps*.jl` files on this branch, of which
  265 cover the new kinetics module. This was not a run of the entire package
  MPI/device/JET suite.
- Reject a noncausal λ, malformed/nonfinite fields, bad parity/order, an
  ion-negative source (A=50), a corrupt digest or nonunit incident measure, a
  broken output symlink, and nonfinite represented density. The degree-zero
  orbit-time regression exercises the smallest within-leg basis against
  independent nested time integrals.
- Complete complex comparison data were generated outside the repository by the
  commands in the README. No archived frequency-dependent input, pole, field,
  frequency table, or reference-preconditioner matrix is used by this module.
