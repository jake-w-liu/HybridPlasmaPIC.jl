# Two balanced streams at the one-spacing limit

## Which histories have a nearby candidate?

On a three-node line the electric row for opening value x is

    |E + h J − x| ≤ S τ.

It must hold for both the raw and projected fields. The
[earlier bound](../README.md) ruled out accurate fields for 24 of
the 54 Float32 refusals in the [original history sweep](../../opening/r383bscan.txt).
At the stored opening each of these 24 requires at least 39.52%
relative field error against the 256-bit midpoint solution.

[The new search](atlas.jl) uses that same solution and bound. For the
remaining 30 histories it includes every binary32 axial velocity within
two absolute Float32 epsilons of each of the six reference endpoints.
It includes both small and large weights. At a fixed represented
velocity mean the endpoint charge, raw current and corrected current
are fixed. The implementation computes those deposits and the inverse
derivative. All trials use the strong-current binary64 projection.
The search checks that the workspace is refreshed for every combination.

For each current, exact rational bounds enclose every raw component
in an interval of binary32 values. The projected field is the sum of
the rounded raw mean and the fixed inverse derivative, rounded again
to binary32. Each component is monotone in each raw value. The two
opposite corners therefore bound all projections. The search checks
both corners against the implementation and intersects their ranges
with the electric row. It allows every combination of projected
components inside the intersections, relaxing the shared mean.

For each such field the native gather and Boris prediction are fixed.
The search chooses the closest endpoint in each velocity group and
computes the largest normalized velocity defect. This is a lower bound
at the specified means and field. It tests a necessary condition for
the one-epsilon alternate correction. The public nonlinear tolerance
remains 128 epsilons.

| First obstruction | Histories |
|---|---:|
| Global field error bound | 24 |
| No represented raw field at the deposited currents in the velocity box | 10 |
| Raw and projected intervals disjoint | 4 |
| Normalized velocity defect at least 1.49999 epsilons | 14 |
| No obstruction from these bounds | 2 |

The [per-history records](atlas.txt) cover 2,621,440 velocity vectors,
120,740 distinct mean vectors and 1,108,858 relaxed field trials.
The last 28 exclusions are conditional on the stored opening, zero
transverse motion, the two-epsilon velocity box, the implemented
projection and the correction's one-epsilon bound. They leave open
other representations, algorithms and the wider public tolerance.

## Two more histories

A population with equal peak weights w and opposite native axial
predictions ±u can change both predictions by a common d. Relative
to the native pair, the kinetic change is

    (m w / 2) [(u + d)² + (−u + d)² − 2u²] = m w d².

The leading terms cancel. This permits a distinct paired proposal at
the two-spacing boundary, where independent shifts are excluded.
Only a pair of opposite opening velocities and opposite predictions
qualifies. The solver verifies that the scaled update actually moves
both by the same spacing. It keeps the 16-proposal cap, the existing
linear budget, the one-epsilon velocity bound, the raw and projected
Maxwell checks and the endpoint constraints. The kinetic ledger still
uses the actual stored endpoints.

Both forcing policies now reach histories 374 and 384 through the
third interval. The [history and restart test](histories.jl) reached
444/496, including every prior completion. All 54 original refusal
inputs pass raw and archive replay, including an unchanged state
after refusal and a successful retry at one sixteenth the duration.
On the two gains both new intervals have the correct signs for
kinetic change, particle work and total energy change against local
and uninterrupted 256-bit references. The first step remains poorly
conditioned. In history 374, ΔK is −32,770 against −84.05 and particle
work is −6.00. Both histories use the same physical data. Starting
the 54 cases in Float64 at 128 Float64 epsilons completed only 12 of
the second and third intervals. That comparison tightens the absolute
tolerance with precision.

## Wider controls

The [fresh control](before.txt) and [paired run](after.txt) used the
four earlier [stress designs](../recovery/cases.jl). All 27,206
previously successful step records matched, including the report and
state digest. Eleven additional second steps passed.

| Design | First steps in both | Second steps before | Second steps after |
|---|---:|---:|---:|
| Main | 5,352 | 4,476 | 4,484 |
| One | 4,080 | 3,484 | 3,485 |
| Two | 3,937 | 3,459 | 3,460 |
| Three | 1,310 | 1,108 | 1,109 |

The [older experimental archive](../recovery/README.md) has a different
baseline. Comparing its original 27,171 successful intervals with the
fresh control gives 69 missing and 104 additional intervals. Those
69 remain missing in the paired run. [The comparison](archive.txt)
includes skipped continuations after opening failure. A separate
attempt to switch current rounding when a raw field cannot fit lost
12 previous successes in the main design. It was discarded.

[Both 256-bit comparisons](review.jl) agree with all eleven new signs
for kinetic change, particle work and total energy change. No resolved
impulse reversed or disappeared. Against the local reference the
largest velocity discrepancy was 1.317 epsilons. The largest relative
errors were 2.28 × 10⁻⁷ for the field and 1.33 × 10⁻⁷ for particle
work. Kinetic change still differs by up to 12.75% and total energy
change by 96.31%. In group two, row 3034, the minimum kinetic
discrepancy at fixed represented means is 12.74%. The
[work records](energy.txt) include the eleven unchanged openings.
One had reversed kinetic change, five had zero kinetic change and
seven had reversed total energy change. The later signs do not
qualify those earlier weak responses.

One warm pass on the shared host measured 376,359 → 376,467
residual evaluations, 18.162 → 18.166 GB of cumulative allocations
and 46.16 → 48.33 seconds in the timed step calls. Digests, setup
and reference computations are outside the timings. An earlier pass
before excluding predictions near zero took 52.59 seconds. All
four result tables, the velocity search and the signed work records
repeated byte for byte. Timing variation precludes a speedup claim.

## Transverse storage on the device

[The earlier device study](../../../../implicit_clouds_2026_12_29/gauss/device/lines/curl/README.md)
reported 42 storage refusals per interval policy on the same 432
Float32 inputs. The archives retain counts without the failing field
or node. Storage rejects a nonzero unpacked sample that becomes zero
or subnormal, before checking the Maxwell residual. Category 8 covers
other range checks as well.

[The CPU reference](storage.jl) uses the mean and nonzero-frequency
projectors on each three-point axis. For each resulting mode the
vacuum midpoint field is E₀ divided by 1 + h² c² |k|² / 4. A direct
three-point derivative then gives B₁. The calculation uses 384-bit
arithmetic with both analytic and represented wave numbers. The
fully coupled solution has a small magnetic response on the line
carrying the strong field. With represented wave numbers its magnitude
ranges from 2.31 × 10⁻⁵⁴ to 4.84 × 10⁻⁴⁸, rounding to zero in every
Float32 case.

A different trial already meets both absolute bounds. Take E₁ = E₀
and compute B₁ = −h curl E₀ directly before rounding. Every nonzero
endpoint and midpoint of this trial is normal. Across both orientations,
both signs, three translations, six strengths and six durations,
the largest direct Maxwell and magnetic divergence errors were
0.000373 and 2.08 × 10⁻¹⁴ Float32 epsilons or less. Electric
divergence and continuity vanish. The same construction also passed
in Float64. Thus the inputs allow residual-feasible stored trials.
The device may correctly reject a particular proposal outside its
storage domain. These calculations cannot identify which operation
triggered any of the 84 historical refusals. No device solver or
admission test was changed.

## Reproduction and scope

Use Windows with Julia 1.13.5, one BLAS and FFTW thread, a project
pointing to each source tree, and
`--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --heap-size-hint=1500M`.
The sources are `3ddb71b4` with the single-axis polarization correction
in both trees. The candidate adds the paired change in
`src/integrators/implicit_pic_nonlinear.jl`. Run from the package root
with a fresh output directory DIR.

1. Run [study.jl](../recovery/study.jl) with `DIR base` on the
   control and `DIR new` on the candidate. Run [archived.py](archived.py)
   with DIR using Python 3. The script checks every old success
   against the new record.
2. Run [combined.jl](combined.jl) with DIR on the candidate.
   This executes [storage.jl](storage.jl), [review.jl](review.jl),
   [histories.jl](histories.jl) and [atlas.jl](atlas.jl) in separate
   modules. The [checks](checks.txt)
   include the hashes of all eight generated tables. The retained
   atlas.txt and energy.txt are atlas.csv and energyall.csv.
3. Run [the registered tests](serial.txt) with
   `test/runtests.jl utils/krylov_solvers models/implicit_em models/implicit_hybrid models/implicit_yee_em`.
   They passed 5,587 assertions. No MPI process or device is needed.

The integrated serial selection `test/runtests.jl models/implicit_em`
passed 2,966 assertions on [Julia 1.13.5](r618implicit.txt) and
[Julia 1.13.6](r621implicit.txt). These were separate runs with a
1,750 or 1,650 MB heap hint respectively. The latter used the
formatted source. The earlier run used the same change before formatting.

The [independent cold sheets](../../../../implicit_clouds_2026_12_29/sheets/README.md)
separate time, grid and sampling errors for a different Float64
problem. A [fresh CPU run](sheets.txt) of
`benchmark/implicit_spectral_sheet.jl cpu` passed 5,103 assertions
with time orders of 1.950–2.090 and mesh orders of 1.898–2.013.
Their results do not extend these conditioning bounds to
other geometries or precision policies. P18 and M034 still need wider
boundary, distributed, device and cost evidence.
