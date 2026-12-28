# Cartesian electron heat on NVIDIA

Two CUDA defects were reproduced on a private export of `26fcd4cc`.
Tests used Julia 1.13.5, one Julia thread, one OpenBLAS thread, 1300M
heap hint, no MPI and scalar indexing disabled on one shared RTX PRO 4000
Blackwell, driver 596.36. The minimum CUDA.jl 6.4.1 installation used
runtime 13.4.0. CUDA.jl 6.6.0 used 13.5.0.

## Cold active conduction

For n = 1, p = 0, u = (1,0,0) and B = 2⁻³² (0,cos x + sin x,0)
on a periodic 4 × 2 grid with lengths (2π,2), the x force is at most
2⁻⁶⁴. The frozen ion velocity rounds to one along x. For the transverse
field, the induction law reduces to ∂t By = −∂x By. The first RK4 trial
at h = 2 therefore equals 2⁻³¹ sin x and reaches exact nulls at x = 0
and π. The endpoint is proportional to (−1,1/3,1,−1/3), so checking
the endpoint alone misses the null.

Both baseline runs accepted this trial in constant and Spitzer harmonic
laws with unequal conductivities at both precisions. The all-cold fast
path skipped the only magnetic-direction check on the trial. The new
test rejects and verifies rollback, then advances the original state
at h = 1/8. Equal coefficients permit the same null. The scratch
experiments also rejected raw and archived baseline histories with
the inadmissible trial, verified both guide polarities, and resumed
the shorter interval in changed-count destinations.

## Transverse projection

For B = (1,1,1), κ∥ = 0 and κ⊥ = 3 the conductivity maps
(s,t,−t) to (2s,3t−s,−3t−s). The original double cross product
lost s when rounding (s−t) and (s+t) before addition for t/s = 2⁶⁰.
Both precisions returned zero instead of two for s = 1. If the
weighted determinant sum is below one eighth of its larger contribution
in magnitude, the new kernel expands both products before the final
sum. The original range gates apply to every word.

With γ = 2, T = p = 4+cos X+sin Y−sin Z, X = 2πx/L₁ etc., a 4³
NGP grid of spacings (2⁶⁰,1,1), and unit density, the mixed differences
and transverse curvatures vanish at the origin. Kxx = 2 gives the
paired-face rate −4·2⁻¹²⁰. The previous rate was half that. Every
tested axis permutation now gives the exact rate. The active coupled
case has initial ion flow (1/4,1/4,1/4). The stationary Float32
control still rejects the conservative per-particle Euler certificate
at row 22. The control remains in verify2.jl with exact rollback.
The actual first-stage heat check applies to both stationary precisions.

Direct capped and uncapped probes compared 8,748 components per runtime
against BigFloat for both precisions, multiple field components and
permutations and amplitude ratios up to 2¹⁰⁹. Worst relative error
was 30.074 eps, below the existing 96 eps gate. This does not prove
accuracy under every possible cancellation.

New D2/D3 states with κ⊥ > κ∥ select policy 3. A historical policy
1 or 2 record replays its own arithmetic, including after zero time,
refusal and a second save. A positive step or reinitialization selects
the new policy. A separate 4³ case in verify4.jl distinguishes the
two endpoint rules at a single node of each of By and Bz. Relabelling
the corrected file with policy 2 fails replay. The initial dyadic
search found no differing endpoints. Sample 20 of the non-dyadic
search was repeated on each version.

## Controls and costs

The two-stream test uses velocities ±2⁶¹ and two equally weighted
markers in each cell of a 4³ periodic unit-spacing grid. CGL and
paired conduction retain positions, velocities, unit density and zero
bulk current over two different intervals and changed-count restart.
Editing a single velocity fails the unprimed signed-flux check.

A warm paired 4³ step transferred 78 status records of 24 bytes and
29 scalar reductions of four or eight bytes to the host, and one
eight-byte record to the device. The other eight copies stayed on
device. The first 6.4.1 script searched trace names for "host" and
therefore missed "pageable memory" labels in its assertion. The raw
trace was retained. Both supplemental runs require nonempty
non-device-to-device transfers with a maximum of 24 bytes.

On CUDA.jl 6.6.0, the comoving paired Float32 median rose from 15.13
to 16.72 ms, while Float64 changed from 13.13 to 13.12 ms. These are
seven-step synchronized samples on shared hardware. The logs include
initialization, snapshot, raw save and restore costs, Julia allocation
estimates, and process peak RSS. No general speedup or full G9
qualification is claimed.

## Reproduction

Run from a writable scratch directory with the scripts here, a
`tmp` directory, and projects containing CUDA, MPI and the relevant
source. Use the same checkout in the project and its manifest. Set
OPENBLAS_NUM_THREADS=1 and run Julia with `--startup-file=no
--threads=1,0 --gcthreads=1 --heap-size-hint=1300M`. The data used no
random plasma loading.

1. On the old checkout, use `measure6.jl base641` in 6.4.1 and
   `measure6.jl base6` in 6.6.0. These write the historical fixtures.
   The original 6.4.1 run used the same inputs except for the additional
   comoving load, which was run only with the 6.6.0 writer.
2. In each corrected project run `verifyb.jl` then `verify4.jl`.
   The latter repeats several checks, including the explicit historical
   rate tests. Read the logs separately. Their counts overlap.
   `tests641b.txt` was collected before adding the final eight
   historical arithmetic checks and the separate counterstream test.
   `tests6.txt` includes the counterstream test. The `extra` logs
   include the historical arithmetic cases. The first experimental
   recursive expansion failed CUDA lowering with an InvalidIRError.
   The tested code instead uses a bounded tuple and an explicit count.

## Repetition after formatting

Both [6.4.1](fluxextraverifyb641.txt) and [6.6.0](fluxextraverifyb6.txt)
passed the 778 checks in `verifyb.jl`. The archived inputs were created
on the earlier implementation. [The second 6.4.1 run](fluxextraverify4641.txt)
and [its 6.6.0 counterpart](fluxextraverify46.txt) also passed the
separate policy comparison and measured the copies again.
The [6.4.1](flux81run641.txt) and [6.6.0](flux81run6.txt) Cartesian
suites passed 8,059 checks each before the last eight historical checks
were added. Their production code matches the supplemental runs.
