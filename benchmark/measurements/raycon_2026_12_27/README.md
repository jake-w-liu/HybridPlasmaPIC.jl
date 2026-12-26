# Raycon electron feedback through deuterium resonance

These measurements use the Windows workstation, Julia 1.13.5, one Julia
thread and one OpenBLAS thread on an Intel Core Ultra 7 265K
(`arrowlake-s`). The local project developed this checkout and resolved
FFTW 1.10.0, SpectralOperators 0.1.10 and MPI 0.20.29. The run used
one CPU process. Other jobs shared the workstation. Timings are individual
observations. Allocations are in bytes and include temporary objects.
The peak is the process high-water mark including compilation.

Run from the repository root with the package dependencies installed.

```sh
julia --startup-file=no --threads=1 --project=. benchmark/raycon_feedback.jl
julia --startup-file=no --threads=1 --project=. benchmark/raycon_feedback.jl --short-span
julia --startup-file=no --threads=1 --project=. --check-bounds=yes -O0 test/runtests.jl raycon
```

## Failure and crossing

The [parent run](parent.txt) at `a757fbd5` passed the 124 mesh and
26 absorption checks. Its first coupled call exhausted the amplitude
budget and rejected the incomplete history. The failing test group took
94.2 s including compilation. The benchmark could not report a completed
step or an allocation total for that call. The log omits machine-specific
path prefixes.

The [trace excerpt](parent_trace.txt) uses the first opening sample
of that call, 8.857154873092955 × 10¹⁹ m⁻³ and 2.4818443749673045 keV,
with a diagnostic limit of 1,200 attempts. The last four accepted points
show the sign of the radial Hessian alternating at relative detuning
near 2.76 × 10⁻⁶. A 256-bit [independent dispersion test](../../../test/raycon/raycon.jl)
checks the eigenvalue, six first derivatives and all 16 entries of the
phase-space Hessian on both sides of the resonance. The reference uses
the unreduced Stix expression and direct cylindrical field components.

The [switch trials](detuning.txt) compare relative cutoffs `2^(-i)`.
Each row contains the normalized and SI trajectory discrepancy per
branch (`max` is the relative Euclidean norm of the coordinate history),
the maximum absolute difference between saved ray parameters and the
number of amplitude samples in the first live trace. A trial at 1/256
missed the existing 10⁻⁹ normalized-coordinate criterion. At 1/128
the roundoff scale `eps()/d³` at the switch is below 10⁻⁹ and the measured
trajectory discrepancy was 4.83 × 10⁻¹⁰ or smaller. The final implementation
also checks that the circular splitting dominates the off-diagonal
magnitude. Opposite charges can cancel that splitting.

All [717 bounds-checked Raycon assertions](raycon.txt) passed, as did
[29 checks of the paper figures and conversion identities](paper.txt)
from [Case 33](../../../validation/33_raycon_paper_validation/README.md).
At the first point used by the derivative test, three separate changes
to a temporary copy reversed the detuning, discarded the derivatives
of the inverse splitting and omitted the toroidal term from the parallel
projection. Each changed the [gradient and Hessian](mutants.txt) by at
least 4.7% in relative Euclidean norm against the corrected implementation.

## Convergence and cost

The [full measurement](full.txt) used the working-tree repair with
the same 200,000-attempt budget and tolerances as the parent.
The writer included the benchmark entry point before saving the
two-step histories below. The [short control](short.txt) changes only
the coupled interval from 0.008 to 0.004. Both runs check the full
interval against the same two independent absorption values. The
[benchmark guide](../../../docs/RAYCON_ANNULUS_HEATING.md#refining-electron-feedback)
describes the three separate error tests, thresholds and earlier
short control.

At 0.008 the 16-step evolution allocated 1,376.33 MB. The pre-edit
short-control allocation was 981.23 MB at `963b324c`. The ratio 1.40
passes the 1.5× allocation screen even for the longer trace.
The full run took 2.157 s for stepping. No full-span speedup can be
measured against a parent that failed before completing one step.
These tests cover one electron launch. Ion receiver convergence, coupled
mesh and ray refinement and comparison of the damping law with an
independent absorption solver remain open.

The [paired short control](pair.txt) used the same candidate binary for
both paths. After one warmup each it alternated the earlier and current
derivatives in order A, B, B, A. All 28 checks passed, including exact
equality of the final pressure arrays and absorbed energy. In 16 steps
the earlier arithmetic took 1.540 and 1.513 s, the current arithmetic
1.461 and 1.392 s. Allocations ranged from 985.85 to 985.96 MB.
This control ends before the pole, so the timings measure the ordinary
path. Two pairs on a shared workstation cannot establish a speedup.

## Fresh-process continuation

Each writer saved both forms after steps one and two with step 1/512.
In the [parent writer](parent_writer.txt) (`old`) the deuterium temperature
was zero and the ray tolerances were 10⁻⁶ and 10⁻⁷. Electron damping
then remained active beyond the resonance. The [candidate writer](writer.txt)
ran the default full benchmark setup twice (`main`) and an additional
cold-ion control at 0.0079 using the earlier arithmetic (`stored`).
`t`, `o`, `s` and `a` record the step, diagnostics, raw save and archive
save respectively. The first call of each kind includes compilation.

The [reader](reader.txt) ran in a separate process. For each format it
compared every restored checkpoint field with the saved first step,
advanced one step and required zero energy accounting defect. For
`main` it compared both continuations with the uninterrupted candidate
writer. The reader skipped the earlier arithmetic for `main`, so its
`old` comparison is false. Both earlier records needed exact replay
of the earlier map and power. Their updated raw and archive trajectories
agreed after one step with the corrected arithmetic. The earlier
second-step values are kept for comparison. They can differ because
the corrected ray follows different adaptive intervals.

All 27 reader checks passed. Here `t` measures load and replay and `u`
measures continuation. The second `main` read took 129 ms and 77.92 MB
for the raw checkpoint and 143 ms and 77.98 MB for the archive.
The [feedback tests](../../../test/raycon/annulus_feedback.jl) also
reject a current map paired with an earlier power partition.
