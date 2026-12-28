# Launch direction, polarization and resonant absorption

These controls cover a serial Raycon change over `b7234019`.
The sign requirement is on the radial component of the wave
vector. Group velocity depends on the selected branch.

## Launch checks

On a three-component C-Mod launch the eigenvalue routine returned
zero at a radial wave number near −7.59 × 10⁹. The wave operator
applied to the selected polarization had norm about 2,607. The
[expanded polynomial](quartic.py) and [independent roots](quartic.txt)
separate it from the finite branch near −19.93. A second problem
was a search crossing zero from an inward initial guess. A launch
at negative major radius also reached the damping calculation.

The revised search still uses the original eigenvalue for its
initial proposal. Acceptance additionally checks direction and the
determinant after analytical cancellation of the leading vacuum
powers. A narrow polish preserves a genuine root near −4,390.18.
The signed bracket between the input and zero is tried on search
exhaustion. Multiple roots or tangencies outside it may remain.

[admissions.jl](admissions.jl) rechecks 3,504 proposals using the
full complex matrix at 256-bit precision. The [7,628 checks](ray120admission.txt)
include the mode, polarization and sign on each accepted launch.
Among 1,405 accepted cases the largest absolute eigenvalue was
1.211 × 10⁻⁸ or less and the largest independent polarization
residual was below 9.86 × 10⁻⁹. The [per-case results](admissions.tsv)
use NA for unavailable values. The determinant column divides by
the fourth power of the index and can be poorly scaled at low index.

| Earlier result | Identical | Refined or recovered | Rejected now |
| --- | ---: | ---: | ---: |
| Inward finite root | 1,148 | 1 | 0 |
| Large spurious root | 0 | 46 | 169 |
| Outward wave vector | 0 | 18 | 63 |
| Search failure | 0 | 192 | 1,867 |

Three comparisons still exit 1. The [older launch study](../ray_launch_2026_12_28/trajectory.jl)
[stops on a newly bracketed root](ray120live.txt). Its [historical replay](ray120historic.txt)
recovers the original 342 and 348 unchanged launches. The
[paired comparison](ray120paired.txt) fails exactly 192 times on
the hypothesis that the earlier failures must still be refused.
Repeated stack traces are omitted. The [direction check](ray120direction.txt)
fails five times on the hypothesis that only outward roots change.
Those five have negative radial wave number with enormous magnitude
and a rounded eigenvalue of zero. The 256-bit checks above test
the physical equations independently. They leave the historical
differences visible.

## Damping, power and restarts

A finite three-component eigenvalue can cross an isolated cyclotron
pole. Taking mixed derivatives of the regular determinant preserves
the finite branch. The two embedded Runge–Kutta estimates can also
miss the same narrow layer. The solver now checks detuning and field
turns before accepting an interval. It retries a gain in log power.
The [weak second harmonic](ray120second.txt) changed from zero
absorption with spurious gain to 0.037892985389 at relative tolerance
10⁻⁸, compared with 0.037892984609 at 10⁻¹². No gain was observed
in the [608-case sweep](ray120extra.txt). The [phase calculation](phase.py)
checks the complex conversion coefficient independently of the
transport method. Computing its magnitude and log-gamma phase
separately preserves [vanishing-transmission cases](ray120traced.txt).

For a grazing tritium resonance the [first fixed-step check](harmonic/fixed-rk4.raw.txt)
missed its 2 × 10⁻⁹ spread criterion on 256, 512 and 1,024 intervals.
The [refinement](harmonic/fixed.jl) retains the raw numbers, adds
2,048 intervals and tests both the three finer values and the
Richardson estimates. The finest loss was 0.9932033787693.
The [combined controls](ray120test.txt) passed 102 checks and all
29 Case 33 metrics. In a separate 1,650-proposal scan 14 earlier
misses now permit propagation, including two conversions. A later
review identified transmitted points on the incident side of the
saddle in other examples. Full conversion qualification remains open.

The [13-file regression](ray120reg.txt) passed 7,008 assertions. It
covers nonfinite supplied samples, mutation of exact RF exposure,
the two wall paths, antenna work and radiation, plus both receiver
types. The [old files](base-prior.txt) written at `fcfa3d5e` passed
[32 reader checks](ray120prior.txt) for two launches and both deposit
rules. The [writer](ray120histwrite.txt) and [fresh process](ray120histread.txt)
also checked electron and ion continuations from 96 to 128 steps
and historical branch arithmetic. Historical maps must match as
a whole.

On a shared CPU the two median times for the earlier short trace
were 8.97 and 8.59 ms with 4,711,216 allocated bytes. The new trace
took 9.30 and 8.66 ms with 4,824,864 bytes. These figures establish
no speed improvement.

## Reproduction

Use an isolated checkout, Julia 1.13.5, one Julia and BLAS thread,
`--startup-file=no --check-bounds=yes -O1`, and the project with
the checkout developed. Work at the repository root and prefix these
scripts with `benchmark/measurements/ray_branch_2026_12_28/`.
The Python reference scripts use mpmath.

* Run `admissions.jl OUTPUT.tsv`, `paired.jl`, `direction.jl`,
  `historic.jl` and the earlier trajectory file separately. The
  original TSV leaves unaccepted fields blank. The archived table
  uses NA to avoid trailing tabs.
* Run `second.jl`, `cold.jl`, `traced.jl` and `extra2.jl` separately,
  then `harmonic/test.jl`. Use `harmonic/fixed-rk4.raw.jl` to repeat
  the failed three-grid experiment. For the history tests use
  `harmonic/histwrite.jl` followed by `harmonic/histread.jl` in
  another process.
* Copy `prior.jl` into the earlier tree and run it there with
  `write`. Copy its generated `history` folder beside the current
  script and invoke it with `read`.
* Run `test/runtests.jl particles/radiation_reaction fields/antenna electrons/annulus_rf_heating models/antenna_hybrid models/radiating_empic models/toroidal_annulus_ion_rf raycon/ diagnostics/ray_tracing models/toroidal_annulus_hybrid_restart models/toroidal_annulus_hybrid_wall_restart`.
