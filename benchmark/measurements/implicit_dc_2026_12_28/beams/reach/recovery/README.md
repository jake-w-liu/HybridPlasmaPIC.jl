# Stress test for a damped axial Newton correction

This study evaluates an experimental fallback after a failed linear
residual check. It also records kinetic changes and particle work on
steps that become reachable. The baseline is `b89dbc31`. The fallback
is limited to the serial Float32 periodic line with zero opening fields,
pure axial motion and a stalled particle update. It keeps all public
budgets and tolerances. It has measurable cost on refusal-heavy inputs
and can admit seriously inaccurate kinetic changes.

## How to reproduce

Use the [beam setup](../../README.md) with Julia 1.13.5. Start in the
root of each package checkout. Use the same compiler flags, local
environment and output directory on both sides. Keep one Julia
compute thread, zero interactive threads and one BLAS and FFTW thread.
For example, with an environment that points to the appropriate
package checkout in each shell, the PowerShell commands are

    $env:OPENBLAS_NUM_THREADS = 1
    $script = 'benchmark/measurements/implicit_dc_2026_12_28/beams/reach/recovery/study.jl'
    $out = 'C:/work/beam-results'
    $options = @('--startup-file=no','--threads=1,0','--heap-size-hint=1200M','--check-bounds=yes','-O1')
    julia @options $script $out base

Use a separate disposable copy of the same revision for the
experiment. Apply [newton.patch](newton.patch) in that copy with
`git apply`. Keep the study files and parent measurement directories
in both checkouts. Run the following two phases in the experimental
copy with its own Julia project and the same absolute output path.

    julia @options $script $out new
    julia @options $script $out review

The study requires the [representation diagnostics](../README.md) in
both checkouts. Only the new and review phases need the experimental
solver. The review includes a positive recovery control. No study
script replaces a package method or loads another solver at runtime.

The main design uses the 5,400 rows from the representation diagnostics.
Each trial has an opening and one attempted continuation if the opening succeeds. The randomized groups
one and two are 4,800 rows each, using MersenneTwister seeds 0x7f1 and
0x1c7. Group three is a fresh set of 1,600 rows with Xoshiro seed
0xa2040591. [cases.jl](cases.jl) defines every distribution. All four
designs use the same 128 epsilon absolute nonlinear tolerance, zero
relative tolerance and zero allowed Jacobian probe shrinks.

## What the checks establish

* [cases.jl](cases.jl) checks the nonlinear and physical endpoint
  gates, raw and projected exact electric rows, reported work and
  residual evaluation counts on every accepted step. Its state digest
  covers positions, velocities, weights, identifiers, tags, fields,
  raw and corrected current, charges, clock and last report.
  The base and new files contain case index, step, status, digest,
  Newton and linear counts, residual evaluations, backtracks, native
  velocity defect in epsilons, kinetic change and particle work.
* [study.jl](study.jl) rejects a lost or changed prior success and
  replays each newly accepted step against its saved digest. The
  gains files contain case index, step, reference and stored kinetic
  changes, particle work, local velocity error in epsilons, relative
  field error and reversed and missed marker counts.
* [checks.jl](checks.jl) tests rollback under restricted budgets,
  checks the signs for a known successful recovery and replays all
  496 histories from the earlier three-step study. The native linear
  allowance applies separately to each Newton update. A recovery may
  spend unused iterations from that update and start another update
  within the original Newton budget.
* [bounds.jl](bounds.jl) records energyall.csv for every newly
  successful opening and its continuation, including refusals.
  The local reference restarts at the actual stored opening of each
  interval. The second reference advances continuously from the
  initial inputs using a [real Fourier matrix](../continuation.jl)
  with direct periodic triangular weights. It uses no intermediate
  binary32 rounding. The two references agree on the first interval.
  Both use 256-bit arithmetic.
* [signs.jl](signs.jl) reports signs separately from the assertions
  on the numerical equations. A reversal requires nonzero quantities
  of opposite sign. Zeros have separate counts. It compares stored
  kinetic change ΔK and particle work Wp separately with reference
  kinetic change ΔK*. On this purely electric midpoint orbit the
  reference impulse implies Wp* = ΔK*. The stored energy change is
  ΔH = ΔK + ΔU, with ΔU the change in half the squared electric norm.
  Its reference is ΔH* = ΔK* + ΔU*. The diagnostic also compares
  Wp + ΔU with ΔH* and records cumulative sign counts across both
  intervals against the uninterrupted reference. The package ledger
  always uses the actual stored kinetic change.

## Endpoint bounds

For each of the six axial velocities, the first search includes
every binary32 value within two absolute Float32 epsilons of the
local reference. It relaxes all other coupling requirements. The
second search includes every represented endpoint with the observed
rounded midpoint velocity inside the actual Boris defect bound.
These fixed averages retain the original orbit, deposition, force
and field when the other state is held fixed. The two searches
impose different constraints. Neither certifies full solver acceptance.

The exact weighted kinetic increments are rational dyadics. Common
denominators reduce the six-marker sum to bounded Int128 additions.
A sorted search over two halves finds the nearest change, followed
by the nearest with the reference sign, with exhaustive checks on
96 smaller randomized cases. The first search reports states, low,
high, best and signed. These are the number of candidate combinations,
the extreme kinetic changes and the minimum relative errors without
and with the sign constraint. The same_ columns report the second
search. An infinite signed error means the sign is unattainable
within that search. The comparison uses the specified numerical
reference as a fixed value.

## Repeated measurement

The [baseline](r406base.txt), [experiment](r406new.txt) and
[reference calculations](r406review.txt) were repeated in separate
processes. The [14 raw CSV files](trials.zip) reproduced every byte
of the independent review on `c56fec97` with the same diagnostics
and experimental correction. [SHA-256 values](SHA256SUMS.txt) cover
all of them. Run `python -B compare.py` to verify the retained records
and reproduce the [sign and cost counts](comparison.txt).
The experimental solver also [passed 2,618 tests](r401cpu.txt)
on the matching implementation over `037db446`. They cover implicit
EM, moments, shapes and Krylov solvers. The trial correction remains
outside the package because of the energy discrepancies below.

## Results

These are single-process Windows measurements. The timings sum warmed
step calls and exclude state construction, hashes and scientific checks.
Different numbers of second steps are attempted. A single pass does
not quantify timing variability.

| Design | First accepted, before → after | Second accepted, before → after | Residual calls | Allocated GB | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Main | 5,352 → 5,400 | 4,476 → 4,524 | 121,457 → 122,810 | 6.10 → 6.16 | 15.76 → 16.70 |
| One | 4,077 → 4,361 | 3,480 → 3,763 | 109,140 → 138,322 | 5.24 → 6.22 | 13.64 → 15.62 |
| Two | 3,923 → 4,200 | 3,444 → 3,721 | 109,460 → 137,923 | 5.11 → 6.04 | 13.34 → 14.68 |
| Three | 1,310 → 1,400 | 1,109 → 1,198 | 36,646 → 46,235 | 1.72 → 2.04 | 4.55 → 4.90 |

The experimental solver preserved all 27,171 successful step records
and recovered 699 first and 697 second steps. All new openings had
failed the linear residual test. Two new continuations stopped at
unresolved_line_search, row 1677 in one and row 173 in three.
The fallback spent 26% to 27% more residual evaluations on the
randomized designs. The preexisting 876 main continuation failures
remain. The 496 original histories still complete 496, 442 and 442
steps respectively. The initial response of the 128 weak but accepted
main openings is unchanged.

Of the newly accepted steps, the following counts have the opposite
sign to the corresponding reference. Local and uninterrupted signs
give the same counts. The last column gives the number of reversed
kinetic changes with no correct sign at fixed represented means.

| Group and step | Accepted | ΔK reversed | ΔK zero | Wp reversed | ΔH reversed | Both ΔK and ΔH reversed | Impossible at fixed means |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main, first | 48 | 0 | 0 | 0 | 0 | 0 | 0 |
| One, first | 284 | 2 | 0 | 0 | 0 | 0 | 0 |
| Two, first | 277 | 2 | 0 | 0 | 0 | 0 | 2 |
| Three, first | 90 | 0 | 0 | 0 | 0 | 0 | 0 |
| Main, second | 48 | 9 | 0 | 0 | 18 | 9 | 3 |
| One, second | 283 | 51 | 0 | 0 | 53 | 37 | 16 |
| Two, second | 277 | 48 | 8 | 0 | 50 | 34 | 14 |
| Three, second | 89 | 11 | 0 | 0 | 11 | 8 | 2 |
| All second steps | 697 | 119 | 8 | 0 | 132 | 88 | 35 |

Every kinetic reversal also disagrees with Wp. The signs of Wp + ΔU
agree with both references on all new steps. The cumulative changes
over complete trajectories reverse sign in 14 cases for ΔK and 15 for
ΔH. All cumulative Wp signs agree with the uninterrupted reference.

The unanimous Wp signs do not resolve the kinetic errors. All four
first reversals have a possible correct sign in the relaxed velocity
box. The minimum relative errors for these openings are 10.68% and
0.91% for rows 2453 and 3745 in one, and 100.96% and 7.27% for rows
1369 and 3469 in two. Row 1369 costs at least 102.30% for the correct
sign. For the 119 reversed continuations, 59 have a minimum error
above 50%. Nine require over 100% error for a correct sign in the box.
The nine main continuation reversals all have at least 80.0% error.
A correct sign is possible in the relaxed box for every reversal.

No new opening exceeds two epsilons of component error. Four of the
new second steps exceed that limit against the local reference, and
eight against the uninterrupted reference. Group two row 2725 reaches
103.22 epsilons locally on the second interval, despite meeting the
nonlinear tolerance. Its stored kinetic change is 123,367.31 against
4,007.96 locally, with particle work 4,401.17. A small absolute velocity
defect near cancelling beams can dominate the signed work. These
observations keep the fallback experimental.
