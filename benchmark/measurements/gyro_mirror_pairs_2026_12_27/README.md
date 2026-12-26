# Conditional sampling for narrow gyrocentre mirror shells

The baseline is `4ac99c127a23141e177cd2631c12c73fdb3d648f`, after the separate rare
event correction. Here the event probability is one. This comparison
concerns the distribution of the accepted pairs.

## Criteria set before changing the proposal

At fixed parallel momentum and energy the relative parallel coordinate
has density proportional to `(1-x²) J₁(x) J₂(x)` on the admitted shell.
Test the first two moments within five standard errors on a central
interval and on one next to an endpoint, and check all draws against
both field sign tests. Retain the old rejection criterion for an
uncertifiable shell and the existing stream on a full interval.

Use a 3³ grid of period 2π, two identical ions with μ = 1/1024, a guide
field and both tilt amplitudes equal to one, and the same starting
parallel speed. With unit mass and charge, parallel torsion 1/2 and
field magnitude √2, set that speed to
`δ sqrt(2√2/1024) - 2√2`. This puts the admitted interval near
`(-δ,δ)`. An interval of 2⁻¹⁰⁵ at rate 2¹¹⁵ keeps the stored positions
fixed while sampling each half. Check the saved and next state with
both archive and raw restart in separate processes including the old
reader. Require old and new continuations to agree on the full shell.
After migration, different draws are expected on a restricted shell.
All new restarts from the same state must agree there.

For seven warmed draws and complete CPU calls at Float64, report
medians, allocated bytes and process peaks. Screen the new δ = 10⁻⁵
single draw at 1 ms and 1 MiB, and its complete step at 1 s and
100 MiB. Require less time and allocation than the old method at
δ = 1/32. Compare the full shell step to the old median at factors
1.5 in wall time and 1.05 in allocation. Do not run the old sampler
at 10⁻⁵. Its expected proposal count is approximately 10¹⁵.

## Geometry and the acceptance probability

Write `Jᵢ = Bᵢ + cᵢ(x)` for the two affine Jacobian factors. Admission
requires both `Jᵢ > 0` and `cᵢ > -sqrt(squared_Bᵢ)`. For the symmetric
example with half-width δ these factors are proportional to `δ ± x`.
Under the old proposal with density `3(1-x²)/4`, the bound on their
product is proportional to `(1+δ)²`. Integrating on `(-δ,δ)` gives
`δ³ (1-δ²/5) / (1+δ)²` per proposal, neglecting any extra restriction
from the squared-field comparison. This explains the estimated count
at 10⁻⁵.

A certified inner width w below one switches to uniform proposals on
an outer interval. An integer square root bounds each actual endpoint
from outside to within w/8. If W is the true admissible width, the
proposal width is at most 5W/4. The middle half of the true interval
thus has at least 2/5 of the continuous proposal mass. On that part,
concavity and nonnegativity on the proposal interval give each factor
`1-x²`, `J₁` and `J₂` at least 1/5 of its own maximum. The resulting
lower bound on continuous acceptance is 2/625, independent of W.
The implementation uses a midpoint grid in the local interval and
resolves the rejection threshold with successive uniform digits in
exact rational units. It retains both sign tests and rechecks the
stored velocities after rounding.

The pair tests integrate the target after rescaling the coordinate
to a central interval or either edge of the domain. For each of
Float32 and Float64, 4,000 draws on each interval satisfied both
sign tests. The first two moments of the relative coordinate, the
first two moments of the independent perpendicular share and their
mixed first moment each met the five-standard-error criterion. A
separate rounded-up √2 field with a tiny slope admitted points
outside the conservative inner interval, all inside the true shell.
The bounds-checked pair suite also verifies the exact energy and
parallel momentum receipts on the public δ = 10⁻⁵ case. Its 458 checks
passed with `-O0 --check-bounds=yes test/runtests.jl models/slab_gyrokinetic_pairs`
as recorded in [shellsuite2.txt](shellsuite2.txt).

## Execution

Use Julia 1.13.5 with one CPU thread, `--startup-file=no --threads=1`
and two package projects at the baseline and revised source. Run
`run.jl` with `-O0 --check-bounds=yes` for restart checks and
`-O1` for cost measurements, each in a new process. Use an empty
scratch directory for `DIR`. Logs include LF-normalized SHA-256
source hashes. The measurements used Windows x86-64 and an Intel
Core Ultra 7 265K.

| Project | Arguments | Log |
| --- | --- | --- |
| old | `write DIR/legacy2` | shellold.txt |
| old | `cost DIR` | shellcostold.txt |
| old | `read DIR/legacy2` | shellreadold.txt |
| new | `write DIR/revised2` | shellnew.txt |
| new | `cost DIR` | shellcostnew.txt |
| new | `read DIR/legacy2` | shellmigrate.txt |
| new | `read DIR/revised2` | shellreadnew.txt |
| old | `reject DIR/revised2` | shellreject.txt |

## Measured costs

Single-draw medians include initialization of one Xoshiro stream.
The old code was never run at δ = 10⁻⁵.

| δ | Old μs | New μs | Old bytes | New bytes |
| --- | ---: | ---: | ---: | ---: |
| 1.0 | 88.3 | 91.1 | 76392 | 76488 |
| 0.25 | 246.1 | 88.8 | 250744 | 73304 |
| 0.0625 | 22469.0 | 86.1 | 11383776 | 73352 |
| 0.03125 | 92080.5 | 100.3 | 77296648 | 73272 |
| 1.0e-5 | — | 99.2 | — | 72888 |

Full-call medians include checking positions, pair counts and
positive effective fields on the measured step.

| δ and version | Setup ms | Step ms | Step bytes | Diagnostics ms | Save ms | Archive ms | Load ms | Reopen ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 old | 0.450 | 2.019 | 2423726 | 0.261 | 13.661 | 62.734 | 2.042 | 1.787 |
| 1.0 new | 0.545 | 2.307 | 2423902 | 0.299 | 15.353 | 74.296 | 2.339 | 2.412 |
| 0.03125 old | 0.494 | 98.287 | 92105598 | 0.362 | 15.615 | 67.752 | 2.381 | 2.505 |
| 0.03125 new | 0.468 | 2.171 | 2454030 | 0.307 | 12.910 | 67.499 | 2.057 | 2.028 |
| 1.0e-5 new | 0.451 | 1.943 | 2431102 | 0.282 | 14.267 | 72.369 | 2.474 | 2.297 |

All predeclared step and draw screens were met. At δ = 1/32, the
median complete step took 98.287 ms before and 2.171 ms after the
change. The full-shell step took 1.14 times the old median with
176 additional allocated bytes. Process peak resident size including
compilation was 1,484 MiB before and 1,112 MiB after. Seven observations
on one shared CPU host cover this two-particle case only. All timing
and allocation samples are retained.

## Restarts

The old writer generated four schema 19 cases at the parent revision.
The new writer included two further cases with δ = 1/1024 at Float32
and δ = 10⁻⁵ at Float64. Both readers reproduced their own saved values,
diagnostics and continuations in raw and archive runs. The new reader
also matched every old completed state and diagnostic. Continuations
matched the old reader at δ = 1. At δ = 1/32 the new proposal changed
the continuation in both precisions as expected. Both restored paths
and their immediate resaves agreed on that new continuation, including
the RNG. The old reader rejected all six newly tagged cases in both
formats without changing the destination.

The logs use `legacy_next` to indicate equality with the writer's next
state. It is always false in rejection mode, which never advances.
The comparison excludes the new configuration key
`next_pair_proposal`. The old reader refuses this key and current
files set it to `:bounded_shell_v1`.

## Replay dispatch

The [hosted static analysis](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51999467269/job/160776508415)
at `4ac99c12` considered pitch diffusion at the electromagnetic
pair-only entry point. The replay method now requires the same pair
model and precision as the owning slab. The [Julia 1.13.5 JET run](jet.txt)
on `dbd33219` with this correction reported zero package errors
and 82 external reports. All [458 pair checks](pairs.txt) passed
with bounds checking. A broader [5,062-assertion run](slab.txt)
at `6db66502` preceded the signature change.
