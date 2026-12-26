# Live Raycon heating with a separate SI ray calculation

The study covers M063 on a serial CPU. It exercises the transverse
two-species model over σ = 0.008 with one launch, no conversion and
one live receiver. P38 also covers RF antennas, radiation and other
feedback policies. M064 covers distributed and device source ownership.
Neither follows from this study.

The [predeclared checks](contract.md) use the same 60 MHz C-Mod input as
the [earlier electron benchmark](../raycon_2026_12_27/README.md).
The Julia process ran on a Windows workstation with an Intel Core Ultra 7
265K, Julia 1.13.5, one Julia thread and one BLAS thread. The checkout was
developed in a separate project with FFTW 1.10.0, MPI 0.20.29 and
SpectralOperators 0.1.10. Other processes shared the workstation.

## Independent reference

Run from the repository with its package dependencies installed.

```sh
julia --startup-file=no --threads=1 --project=. benchmark/raycon_coupled.jl
```

The [reference](../../raycon_absorption_reference.jl) takes SI inputs
directly and calls no production code. It uses a local transverse axis
along the perpendicular component of the wavevector. In that frame set
`a = N∥² − 1 − sₑ`, `b = N² − 1 − sₑ` where `sₑ` and `dₑ` are the
electron contributions to the cold Stix S and D. For the deuteron write
`w = ωₚᵢ²`, `H = Ωᵢ² − ω²`. The transverse matrix M then gives

```text
H det(M) = H (ab − dₑ²) − w (a + b + 2dₑ Ωᵢ/ω + w/ω²)
H tr(M)  = H (a + b) − 2w
```

The apparent double pole disappears because
`(1 − Ωᵢ²/ω²)/H = −1/ω²`. At the zero of one simple eigenvalue the
gradient of the quotient equals that eigenvalue's gradient. Bisection
places the launch on this zero. Complex steps differentiate the
quotient in R, Z, kR, kZ and ω. Fixed RK4 steps integrate Hamilton's
equations, optical depth and the absorption of each species. The
first transverse row sets the relative polarization. The electrostatic
component follows from the third row. This route does not use the
production eigenvectors, analytic derivatives, adaptive solver,
focusing tensor or deposition accumulator.

The reference independently implements the stipulated fundamental,
second harmonic and Landau/transit-time terms. Agreement checks their
implementation. Experimental validation of the damping model remains
open. The [initial 690 checks](coupled.txt) include the three cases
below.

| Surface temperatures relative to baseline (electron, ion) | Compared share | SI reference | Adaptive calculation |
| --- | --- | ---: | ---: |
| 1, 1 | Electron | 0.666184602724 | 0.666184602653 |
| 2, 1 | Electron | 0.922823759462 | 0.922823759493 |
| 1, 2 | Deuteron | 0.348689706823 | 0.348689706880 |

[Three deliberate changes](discriminators.txt) to isolated copies of
the SI reference each failed the original 2 × 10⁻⁷ comparison at the
base setting. Reversing the circular polarization sign changed the
electron share by 0.157. Dropping the Landau square changed it by
0.138. Halving the absorption rate changed it by 0.235. To repeat
the check, apply each logged replacement separately to the reference
and evaluate `RayconReference.integrate(RayconReference.gains(), 16384)`.
The logged nominal value is the measured base case above. Loading
each variant in a separate Julia module with `--depwarn=error`
reproduced all four values without the world-age warnings from the
initial temporary driver.

The volume integral uses `R κ r dr dθ dφ` with half radial end weights.
In the first interval the largest measured relative error in the
pressure increment compared with `h(γ−1)Q` was 6.77 × 10⁻⁸. The
integrated electron heat agreed with the mapped launch work to
6.65 × 10⁻¹² relative. All runs advanced the coupled plasma.

| Observable | Levels | Order |
| --- | --- | ---: |
| Opening electron share against the SI continuum profile | 4, 8, 16 radial cells | 1.843 |
| Same share at fixed mesh, successive differences | 1, 2, 4, 8 radial loading points | 2.000 |
| Ion absorption including the outside share | 2, 4, 8, 16 steps | 0.930 |
| Complete ion velocity array | 2, 4, 8, 16 steps | 0.997 |

This isolates the smooth opening projection from changes in the
heated sheet as its support narrows. The loading test uses deterministic
quadrature. With 16 steps the
ion channel absorbed 0.659886655 in total, released 0.008205579 as
kinetic energy and held 0.003915400 on the mesh. Most absorption
occurred outside the positive-inner-radius annulus.

### What the wall changes

The [repeat with 847 checks](mapped.txt) locates the inward and
outward crossings of the inner wall independently. Both species'
mapped fractions agreed within 2 × 10⁻⁸ when doubling the SI grid.
Below, each row uses the same opening plasma on the coarsest coupled
mesh. The total error is absolute. The mapped error is the signed
difference from the reference. All columns are fractions of the launch.

| Ray tolerance | Total error | Mapped error | Power on the two crossing segments |
| ---: | ---: | ---: | ---: |
| 10⁻⁶ | 4.79 × 10⁻⁸ | −0.00570727 | 0.01591534 |
| 10⁻⁷ | 5.23 × 10⁻⁹ | +0.00030463 | 0.01202192 |
| 10⁻⁸ | 8.79 × 10⁻¹⁰ | −0.00308225 | 0.00780240 |
| 10⁻⁹ | 6.47 × 10⁻¹¹ | +0.00135153 | 0.00494207 |

The production map assigns a segment's entire increment to one side
of the wall by its midpoint. All four steps at each tolerance agreed
with the independent integral within the crossing allowance. The
allowance shrinks even though the realized error can change sign.
Total absorption accuracy alone cannot certify the mapped work.

### Noise at fixed cell charge

```sh
julia --startup-file=no --threads=1 --project=. benchmark/raycon_noise.jl
```

The [radial loading experiment](noise.txt) passed 595 checks. Each
of the 30 initial cell charges is split into P equal markers at the
angular midpoints. Let U be uniform on [−1, 1] and shift the radius
by U/8 cells. For each quiet marker define b as the difference between
the outer and inner ring coefficients, times the marker weight divided
by eight. Each coefficient averages the two adjacent poloidal weights
divided by the local node volumes and by the toroidal sector count.
The [driver](../../raycon_noise.jl) integrates those volumes separately
using the prescribed projection. Linear CIC gives the change in
normalized density as the sum of bU/P over all markers. The standard
deviation is therefore ‖b‖₂/√(3P), with b containing one entry per
cell. Every measured opening density agreed within 10⁻¹² relative.

At fixed pressure the SI derivative of total electron share with
respect to this density was 0.397985. Multiplying the predicted
density deviation by that slope gives the first-order share estimate.
The table gives RMS deviations from the quiet control and approximate
standard errors based on the scatter of the 24 squared deviations.

| P | Normalized density | Prediction | Electron share | Prediction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.02357 ± 0.00422 | 0.02214 | 0.00933 ± 0.00174 | 0.00881 |
| 4 | 0.01101 ± 0.00118 | 0.01107 | 0.00438 ± 0.00047 | 0.00441 |
| 16 | 0.00619 ± 0.00079 | 0.00554 | 0.00248 ± 0.00032 | 0.00220 |

The endpoint orders were 0.482 and 0.477. This evidence covers
one coupled interval and independent radial jitter. Correlated loads,
angle noise, thermal draws and growth over many steps remain open.

## Restart and surface binding

At the [parent](parent_read.txt) the raw and archive readers both
rejected a valid earlier map before attempting the earlier arithmetic.
Use the same electron benchmark, set `problem.t0[2] = 0`, σ = 0.0079,
`rtol = 1e-6`, `atol = 1e-7`, and `deposition_scale = 1.0496468482561767`.
Write after one step of 1/512 under the earlier determinant derivatives.
The earlier and current fractions before calibration were
0.9527013791932972 and 0.952701379194141. The old map had a positive
residual of 4.43 × 10⁻¹³. The newer one exceeded capacity. The reader
now checks the whole historical map and every share in that situation.
New steps keep the budget check. The historical writer used the
parent's scoped `_legacy_stix_replay` switch for the step and both
writes. This isolates the arithmetic used by the earlier reader.

[Changing one surface node](projection.txt) without changing any weight
moved the sampled density from 1.0601 × 10²⁰ to 2.5895 × 10²⁰ m⁻³.
All nodes were in bounds and the weights still summed to one. The
simulation now rebuilds the geometry at bind time and compares each
entry exactly. The [tests](../../../test/raycon/annulus_feedback.jl)
also cover an inactive launch, zero-duration calls, a late ion refusal
after both material halves, independent retry and rejected file writes.

After one accepted step, increasing the recorded surface temperature
by 1% [allowed both writers to publish](reader_before_guard.txt).
Neither reader could reproduce the mapped power. A separate in-memory
copy of the accepted receipt now protects every entry when checking
the state for another step, diagnostics or publication. The checkpoint
schema remains 86017. The [focused suite](newtests.txt) passed 1,277
checks including raw and archive restart with and without material walls.

At `53e9e133` the warm ion case exposed a separate fault. After one
step of 1/512, [exchanging the largest and smallest pending balances](pending.txt)
moved 0.001930925 between sectors of a single ring. The next step
released 0.010136463 of cumulative kinetic energy instead of 0.008205538.
The Euclidean velocity difference was 6.95 × 10⁻⁵. The energy ledger
still closed exactly and a subsequent save succeeded. The initial
write would have rejected the damaged state.

At `fc046108` a separate accepted copy records each receiver's whole
history. The [same probe](pending_after.txt) failed at every attempt
to use the changed grid, including the zero-duration call. The [repeat
suite](ionsuite.txt) passed 1,297 checks including a spent launch,
an edit to a live moment and a change in the second receiver alone.

```sh
julia --startup-file=no --threads=1 --project=. --check-bounds=yes -O0 test/runtests.jl raycon electrons/annulus_rf_heating models/toroidal_annulus_ion_rf models/toroidal_annulus_hybrid_restart models/toroidal_annulus_hybrid_wall_restart
```

## Longer trajectories

The [history driver](../../raycon_history.jl) uses the original full
electron launch with 30 ions on a 3 × 5 × 3 grid. It takes 128 steps
of 1/8192, ending at 1/64 after eight units of supplied energy. Warmup,
control runs, and four 32-step blocks are recorded separately. Setup
constructs the mesh, profile, ions and initialized model. Each block
has a diagnostic, two file writes and a restore of each format onto a
separately initialized model. The reader in a fresh process continues
both formats from step 96.

```sh
julia --startup-file=no --threads=1 --project=. benchmark/raycon_history.jl write results
julia --startup-file=no --threads=1 --project=. benchmark/raycon_history.jl read results
```

Repeat the writer for each trial in a separate empty directory. Use
the reader's optional trailing arguments to compare every block against
other writers. The parent A is `55fac640`. Candidate B adds the
projection and old-receipt repairs in `src/raycon/annulus_feedback.jl`.
B1 ran from the working checkout. B2 and B3 used only that file over an
isolated parent snapshot with the same package versions. The subsequent
change to the captured pole index and any additional receipt checks are
outside these pairs. Julia compilation and the other users of this
workstation limit timing conclusions.

| Trial | Earlier run | Later run |
| --- | --- | --- |
| 1 | [A](a1-full.txt) | [B](b1-full.txt) |
| 2 | [B](b2-full.txt) | [A](a2-full.txt) |
| 3 | [A](a3-full.txt) | [B](b3-full.txt) |

The [comparison](comparison.txt) gives time in seconds followed by
bytes allocated for each operation. For each row take the median over
the 12 corresponding blocks, or three setup calls. Pair equal trial
and block indices. Both the ratio of medians and median of paired
ratios stayed below 1.5. The second four-step control took 0.95 times
the first, and eight steps took 1.93 times the first by ratio of
medians. The doubled control allocated 2.02 times as much. These
observations screen for regressions on this small workload.

| Warm operation | A (ms) | B (ms) | A (MB) | B (MB) |
| --- | ---: | ---: | ---: | ---: |
| Setup | 7.71 | 9.27 | 6.58 | 9.04 |
| 32 steps | 4167 | 4285 | 2816.48 | 2816.48 |
| Diagnostic | 6.97 | 7.04 | 4.85 | 4.85 |
| Save raw | 27.06 | 26.74 | 8.09 | 8.09 |
| Save archive | 84.82 | 84.53 | 8.21 | 8.21 |
| Restore raw | 144.43 | 143.18 | 85.88 | 85.88 |
| Restore archive | 117.85 | 115.70 | 85.94 | 85.94 |

Median summed operations took 18.03 s and 18.61 s. Median process peaks
including compilation were 1.43 GB and 1.36 GB. The extra setup allocation
is 37.5%. All six runs recorded in-mesh heat 5.0997204364, outside
absorption 0.3650693848 and unallocated energy 2.5352101787. The final
raw file was 46,139 bytes.

The [seventh writer](b4-full.txt) added the accepted electron receipt
and the corrected pole-index binding. Four 32-step blocks each took
3.84 to 4.29 s and allocated 2.73 to 2.83 GB. All seven final raw
files had the same size. The B1 and B4 working-copy archives were
46,729 bytes, versus 46,695 in the isolated runs. The reader compares
the restored fields. A [fresh process](finalreader.txt) compared all 24
earlier states field by field, then continued both forms from step 96.
It also verified exact full restoration of the old launch at the
calibration limit, refusal of a new over-budget launch and rejection
of a hand-edited live receipt by both writers.

The long-history tests encountered three driver issues during preparation.
Including the earlier benchmark had to skip its command-line entry
point. Comparing Julia type objects recursively could overflow the
stack. The new failure fixtures initially used higher-precision
temperatures than their Float64 setup. The drivers and fixtures were
corrected before the recorded checks. The numerical limits stayed
unchanged.

## Live ion costs after both repairs

This run repeats the original history protocol with 120 deuterons in
opposed beams. The only changed source files between the isolated A
and B checkouts came from the pole-index repair at `fba120bc`, the
electron and migration repairs at `53e9e133` and the ion guard at
`fc046108`. The base is `55fac640`. The manifests matched apart from
the paths of the checkouts. Both ran the same driver from `8d90bc5c`.

```sh
julia --startup-file=no --threads=1 --gcthreads=1 --project=. benchmark/raycon_history.jl ion-write results
julia --startup-file=no --threads=1 --gcthreads=1 --project=. benchmark/raycon_history.jl ion-read results
```

Use a separate directory for each writer. Append each earlier writer's
directory to the read command to compare all recorded steps.

| Trial | Earlier run | Later run |
| --- | --- | --- |
| 1 | [A](ion-a1-full.txt) | [B](ion-b1-full.txt) |
| 2 | [B](ion-b2-full.txt) | [A](ion-a2-full.txt) |
| 3 | [A](ion-a3-full.txt) | [B](ion-b3-full.txt) |

Each writer passed 49 checks. With the full launch of 8 units, the
stored kinetic work was 0.032823526 and 0.015662155 remained on the
grid. Outside absorption was 2.591067665 and the unallocated balance
was 5.360446654. The exact launch total uses ideal work. Signed
rounding residuals account for its difference from stored work.
The last raw file occupied 59,164 bytes and the archive 59,720 bytes.
File sizes stayed within 1% of their first measured value.

The [paired comparison](ion-comparison.txt) uses the same statistics
as the electron case. Time columns use milliseconds and allocations
use decimal MB. The last columns compare time, first by dividing the
medians and then by taking the median of the matched ratios. In both
studies, restore timings start with an initialized destination. Sums
include the timed setup once. They exclude the extra setup of each
test destination, compilation warmup, controls and comparisons.

| Operation | A ms | B ms | A MB | B MB | Ratio | Paired |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Setup | 17.26 | 16.41 | 15.36 | 15.40 | 0.951 | 1.039 |
| 32 steps | 4250.64 | 4211.52 | 2774.67 | 2742.40 | 0.991 | 1.029 |
| Diagnostic | 8.47 | 8.65 | 6.25 | 6.25 | 1.022 | 0.933 |
| Save raw | 147.81 | 131.53 | 84.58 | 84.38 | 0.890 | 1.070 |
| Save archive | 204.09 | 202.49 | 84.82 | 84.62 | 0.992 | 0.952 |
| Restore raw | 137.36 | 137.26 | 85.46 | 84.51 | 0.999 | 1.009 |
| Restore archive | 140.03 | 153.43 | 85.51 | 84.62 | 1.096 | 1.121 |

Median summed times were 20.401 s and 19.531 s. The corresponding
allocations were 12.495 GB and 12.357 GB. Median peak memory including
compilation was 1.478 GB and 1.425 GB. All time and allocation ratios
stayed below the 1.5 screen on both statistics. No 32-step block
allocated over 0.3% more than the first in its run. In calibration
the repeated four-step control took 0.974 times the first by ratio of
medians. Doubling the work took 1.934 times as long and allocated
1.996 times as much. The repeated runs on this shared workstation
cannot establish a speedup.

The [fresh process](final-replay.txt) compared all four saved blocks
against the five earlier ion writers, then continued the raw and
archive states from step 96 through step 128. It repeated the electron
comparison against the previous six writers and exercised the shared
electron writer. Both continuations in each channel matched the
uninterrupted trajectory, including every saved phase and ledger field.

The same log gives a separate estimate of receipt storage. After
restoring each block, compare the live and private records, time one
`deepcopy` of the live record and check every copied field. Repeat
the first measurement before continuing. Julia's `Base.summarysize`
reported 2,360 to 2,376 bytes per electron receipt and 15,424 to
15,480 per ion receipt. The copies allocated 9,392 to 11,527 and
68,029 to 68,101 bytes respectively. These are object and allocation
estimates at 45 nodes. The ion receipt includes the last pre-kick
velocities and grows with the receiver population.

## Scope of the evidence

The [acceptance gates](../../../docs/OPENCODE_IMPLEMENTATION_HANDOFF.md)
apply separately to M063 and its larger package.

| Gate | Evidence and limits |
| --- | --- |
| G1 | The [heating guide](../../../docs/RAYCON_ANNULUS_HEATING.md) specifies opening samples, interval work, endpoint kicks, units, midpoint assignment and pending energy. The source supplies heat with no wave torque model. |
| G2 | The same receipt checks run for step, diagnostic and both transports. The changes in `53e9e133` and `fc046108` preserve the public API and payload. Standalone tracing retains the amplitude checks above. |
| G3 | The input, original numerical parent, package versions, seeds, limits and three changes to the damping law are recorded here. |
| G4 | The independent SI model and time, mesh, loading and noise studies cover one live receiver. Experimental comparison, multi-ion convergence and the spatial limit of a narrowing heated sheet remain open. |
| G5 | Regression tests cover altered maps, receivers, zero exposure, zero time, an over-budget source after material interaction and retry. |
| G6 | Both forms restart onto separately initialized models. Continuations and whole saved states are compared across processes. The existing configuration determines compatibility. |
| G7 | Local focused tests use Julia 1.13.5. Whole-package analysis, CI and other workflow outcomes depend on the exact revision. |
| G8 | These are serial CPU measurements. This study makes no claim for ranks, accelerators or migration. |
| G9 | The timings screen the stated workloads on a shared host. Exclusive-window measurements, production-size workloads and independent review of the final revision remain separate. |
| G10 | The guide and retained logs describe the measured scope. Release and package status are tracked separately. |
