# Longitudinal derivatives on transverse slices

On an odd grid of m unit-spaced points, the largest magnitude in a
column of the spectral differentiation matrix is π/(m sin(π/m)).
A component differing from a constant by δ at one point therefore
has peak derivative |δ| π/(m sin(π/m)). The constant may vary between
parallel lines. This property applies separately to Gauss's law,
magnetic divergence and current continuity. Curl terms generally
differentiate on other axes and cannot discard these levels.

The [physical comparison](probe.jl) uses a three-dimensional grid
with two transverse counts of three and a derivative axis of length
7, 9, 11, 13, 15, 17, 25 or 31. The probe introduces one pulse on
a nonzero slice next to other slices with zero field. It compares
the measured derivative to the analytic limit, then checks every
disagreement through the public zero-duration call. All three axes,
both field families, both precisions and both signs are covered.

[The earlier CUDA code](r484base6.txt) produced 232 false admissions
and 54 false refusals in 9,984 comparisons. All 286 disagreements
were binary64. For example, the seven-point line at level 91 with
an increment of four spacings produced 3.988 × 10⁻¹⁴. The peak was
5.880 × 10⁻¹⁴, above the 5.684 × 10⁻¹⁴ limit.

## Change and verification

The [Maxwell packer](../../../../../../ext/cuda_implicit_em/maxwell.jl)
now references the first point of the corresponding derivative line.
A component can use that shift when every difference on its lines
is exact under the proximity tests. The original raw transform and
the checks of the curl equations are retained. No solver tolerance
changed. This addresses near-constant lines, without claiming
well-conditioned transforms for all dynamic ranges.

Both [6.4.1](r484check641.txt) and [6.6.0](r484check6.txt) agreed on
all 9,984 admissions and refusals. This compares decisions. It does
not require an exact FFT derivative for an arbitrarily large rejected
pulse. The [registered tests](../../../../../../test/device/cuda_implicit_em_lines.jl)
include the positive-interval certificate, failure before file
replacement and reuse. Each runtime passed 560 focused checks
([6.4.1](r484lines641.txt), [6.6.0](r484lines6.txt)) and the
3,659-assertion selection including these checks
([6.4.1](r484em641.txt), [6.6.0](r484em6.txt)).

Use Julia 1.13.5, the NVIDIA test projects and a single Julia and
BLAS thread on the physical card outside MPI. From the tested checkout
use `--startup-file=no --threads=1,0 --compiled-modules=existing
-O1 --check-bounds=yes` with probe.jl by absolute path. The baseline
uses the implicit CUDA sources of `53536e68`. Pass `check` after
the correction. Select `test/runtests.jl device/cuda_implicit_em`
for the registered combination. The logs normalize checkout paths.
