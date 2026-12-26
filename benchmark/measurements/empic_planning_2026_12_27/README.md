# Charge visits in the dividing EMPIC planner

The planner predicted two charge deposits for every field interval. Since
`05f142ac`, [the opening charge](../../../src/models/empic_collection.jl#L507)
is computed only on the first interval. Both `EMPIC1D` and `EMPIC` deposit
each closing charge and reuse it at the next opening. For `M` intervals
and `N` markers, including stationary charge, this costs `(M + 1) * N`
marker visits. The [planner](../../../src/models/empic_schedule_planning.jl#L207)
uses this count for pruning, final selection and validation of the chosen
plan. The stepper and checkpoint formats are unchanged by the cost correction.

## A different optimum

The [driver](compare.jl) counts markers arriving at the production charge
routine in a separate untimed process. The three populations have 2, 5 and
3 markers. The first two move. Their interval ceilings are 0.34 and 0.51
times the macro duration. Compare 3 and 6 field intervals, with weights
1 for fields, charge and transport and 13 for kicks. The first macro
also primes the magnetic field and all seven moving markers.

| Field intervals | Strides | Field and prime | Charge visits, old → observed | Transport | Kicks and primes | Old cost | Corrected cost |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1, 1, 0 | 4 | 60 → 40 | 21 | 28 | 449 | 429 |
| 6 | 2, 3, 0 | 7 | 120 → 70 | 42 | 23 | 468 | 418 |

For six intervals the first species receives three kicks and the second
receives two. The 16 marker kicks and seven primes cost 299. The event
count is six field intervals, one magnetic prime, five population kicks
and two population primes. On both owners and in both precisions the
[old planner](count-before.txt) chose three and refused a budget of 418.
The [corrected planner](count-after.txt) chooses six and uses the budget
exactly. The [test](../../../test/models/empic_schedule_planning.jl)
also rejects 417 and checks exhaustive alternatives, changed intervals,
fixed rows and stale plans. The [new tests against the old source](tests-before.txt)
had five failures and two errors. After the change,
[102 planner checks](tests-after.txt) and
[7,125 species, restart and full PIC checks](neighbors.txt) passed.

## Costs at the same physical trajectory

The timed run multiplies the three counts by 256 and divides each marker
weight by 256. Each owner uses 64 cells of length 1/16, `c = 1`, CIC and
`dt = 1/64`. A small transverse harmonic evolves with the particles.
The selection calls compare both candidate counts on a carried phase.
For the physical comparison both versions always take six field intervals.
Every case first runs the full sequence once to warm up. The table gives
median times in microseconds and median allocated bytes over 31 planning
calls and nine consecutive macro steps.

| Owner | Planning µs | Planning bytes | Macro µs | Macro bytes |
| --- | ---: | ---: | ---: | ---: |
| Planar | 47.8 → 35.3 | 42,312 → 43,808 | 1,737.3 → 603.1 | 55,655 → 55,639 |
| Generic D1 | 47.5 → 46.1 | 42,312 → 43,808 | 1,496.9 → 971.4 | 111,006 → 110,974 |

The [before](before.txt) and [after](after.txt) logs also give one setup,
diagnostic, raw save, archive save, raw load and archive load per case.
Pairs are (microseconds, allocated bytes). Cumulative process peak including
compilation was 585,428,992 then 602,259,456 bytes. These sequential runs
on a shared workstation do not establish a speedup. The corrected searches
allocated 1,496 more bytes on these two cases and selected a different
cadence. [Fresh-process replay](replay.txt) reproduced both writers'
diagnostics, saved state and next step from both raw files and archives.
All compared leaves agreed across versions, including signed zeros.

## Reproduction

The baseline planner has Git blob `98843f31b931792feec2c001b1e41b0e04926f01`
at `4ba3de7c`. The measured correction is blob
`53a3d2f100fcd3e2b44bb48b8c7c0237280144c2`. Both runs used the collection
owner `8e86485777e0dda3f22f6b1b6c7dcf7a8aa43d3f`. The Windows workstation
used an Intel Core Ultra 7 265K, Julia 1.13.5, FFTW.jl 1.10.0,
SpectralOperators 0.1.10 and one Julia, FFTW and OpenBLAS thread. The
local project included MPI 0.20.29 and PencilFFTs 0.15.4 for the test
harness. The measurements are serial CPU only.

Select each project in turn and run the same driver from this revision.
Use a new directory for each writer. Run the reader once against both.
The failing baseline log substitutes `ROOT` and `HOME` for local paths.

```sh
julia +1.13.5 --startup-file=no --threads=1 --project=ENV -O0 --check-bounds=yes DRIVER count
julia +1.13.5 --startup-file=no --threads=1 --project=ENV DRIVER measure DIR
julia +1.13.5 --startup-file=no --threads=1 --project=ENV DRIVER replay OLD_DIR NEW_DIR
julia +1.13.5 --startup-file=no --threads=1 --project=ENV -O0 --check-bounds=yes test/runtests.jl models/empic_schedule_planning
julia +1.13.5 --startup-file=no --threads=1 --project=ENV -O0 --check-bounds=yes test/runtests.jl models/empic_species models/empic_restart models/full_pic
```

## Reaching a saved clock

A second experiment uses the corrected planner throughout. The earlier
reader checked that repeated additions from zero fit under the saved
clock. That still allowed a pair of equal intervals too small to reach
the clock from any earlier opening. The [witness](history.jl) changes
only the previous interval records after a step to 1/4. The fast interval
is one sixteenth of the spacing above 1/4. Even its immediate predecessor
rounds back to itself when advanced by this amount.

Both owners in both precisions [accepted the file](clock-witness-before.txt).
The next transverse ion velocity differed by about 0.02930832 from an
unchanged trajectory. The [regression controls](clock-tests-before.txt)
had four failures. After requiring a reachable opening, the reader
[rejects all four files](clock-witness-after.txt). The same check runs
on live phases. Neither the initial clock nor a previous schedule is
inferred from the next schedule.

For each precision direct enumeration near one agreed on 6,953 reachable
and 2,455 impossible cases. The same driver also checked 8,275 valid
Float32 and 9,178 valid Float64 histories with variable starting times.
The cases with `2^24` and `2^53` fast intervals both took less than
3 µs with no allocation in a single warmed sample. These cases check
that the reader need not loop over every old interval. The expanded
[model run](clock-tests-after.txt) passed 7,239 checks.

For this comparison the collection source changed from
`8e86485777e0dda3f22f6b1b6c7dcf7a8aa43d3f` to
`bf923cc51e01af191f00384f52186f74cced7f8f`. Using the same machine,
sample counts and units as above, the [before](clock-before.txt) and
[after](clock-after.txt) measurements give the following medians.

| Owner | Planning µs | Planning bytes | Macro µs | Macro bytes |
| --- | ---: | ---: | ---: | ---: |
| Planar | 37.0 → 35.7 | 43,808 → 43,808 | 618.6 → 593.9 | 55,655 → 55,623 |
| Generic D1 | 48.4 → 41.9 | 43,808 → 43,808 | 851.0 → 917.5 | 110,990 → 111,006 |

Process peak was 592,531,456 then 622,542,848 bytes, including
compilation. The timing samples are too short for a speed claim.
[Fresh-process replay](clock-replay.txt) matched all compared values
across the two revisions for both raw and archive restarts.

Repeat the measure and replay commands above with these two collections.
Use `HISTORY` for the path to `history.jl`. Pass `witness` to run
only the four damaged files on the old implementation.

```sh
julia +1.13.5 --startup-file=no --threads=1 --project=ENV -O0 --check-bounds=yes HISTORY
julia +1.13.5 --startup-file=no --threads=1 --project=ENV -O0 --check-bounds=yes test/runtests.jl models/empic_schedule_planning models/empic_species models/empic_restart models/full_pic
```
