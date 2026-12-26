# Rounded clocks in distributed PIC

A saved clock can agree across ranks and still be impossible. With two
steps of 1/8, the clock is 1/4. Replace only the last fast interval by
`eps(1/4) / 16`, storing twice this in the macro record for two substeps.
Even the immediate predecessor of 1/4 cannot reach it in the final
addition. Both standalone models accepted this state at `c9e444f4`.
The [shared regression](../../../test/support/pencil_particles.jl) now
checks diagnostics, zero and positive steps, live transfer, save and load.
It also checks the first step, the largest counter and the minimum
duration of preceding steps.

The [electrostatic](../../../ext/pencil_electrostatic.jl) and
[electromagnetic](../../../ext/pencil_empic.jl) models start at zero.
Standalone single steps use the preceding rounded time. Common subcycles
require a possible sequence of fast additions from a clock late enough
for every preceding substep. A variable Coulomb wrapper with one field
interval rounds the exact sum of all accepted durations instead. The
[positive control](../../../test/support/pencil_collisions.jl) reaches a
half-spacing tie, then advances by an interval smaller than half a spacing
by retaining that sum. The same case survives restore and live transfer.

## Two-rank replay and timing

The [driver](compare.jl) uses two CPU ranks on a periodic 4 × 4 × 4 box
of side four with one positive and one negative marker per rank. It uses
Float64 and CIC. The integer `n` in the logs is zero for electrostatic PIC
and is the fast count for electromagnetic PIC. The latter starts with
`E_y = 1/4` and `c = 1`. Each call requests 1/16. The variable wrappers
use a cap of 1/8 and zero Coulomb logarithms to isolate the clock and
persistence paths.

Each case warms one step, diagnostic, save and load. Per-call timings
take the slower rank after a barrier. Allocations sum both ranks. Logs
give medians in microseconds and bytes. Peak resident bytes report the
larger process peak, including compilation. The second process pair in
each comparison also loads the first writer's checkpoint. Each rank
checks the fields, particle positions, velocities, IDs, weights, tags
and diagnostics exactly before and after another step. All six cases
matched in both transfer directions.

The [short pair](short.txt) took nine steps, nine diagnostics and three
saves and loads on each revision. It overlapped other testing. Step
time ratios exceeded 1.5 for standalone EM with one and two intervals
and for wrapped ES (1.665, 1.532 and 1.688 respectively). The final
six rows repeat the candidate alone to verify the combined driver
against the same saved files. The
[reverse pair](reverse.txt) ran the candidate first with 101 steps and
diagnostics and five saves and loads. Its largest step ratio was 1.374.
Standalone EM with one interval took 1.648 times as long to load.

The [forward repeat](full.txt) used 101 steps and diagnostics and 21
saves and loads. Each row gives the old and new median step times and
the new time divided by the old time for each operation.

| Owner | Step µs | Step | Diagnostic | Save | Load |
| --- | ---: | ---: | ---: | ---: | ---: |
| ES | 160.3 → 183.8 | 1.147 | 0.901 | 0.877 | 1.065 |
| EM, one interval | 398.0 → 593.1 | 1.490 | 1.202 | 0.990 | 0.592 |
| EM, two substeps | 682.6 → 672.2 | 0.985 | 0.909 | 1.352 | 1.009 |
| Wrapped ES | 225.1 → 262.1 | 1.164 | 0.899 | 1.002 | 0.963 |
| Wrapped EM, one interval | 446.2 → 406.2 | 0.910 | 1.177 | 0.694 | 0.924 |
| Wrapped EM, two substeps | 1050.3 → 999.6 | 0.952 | 0.919 | 0.805 | 0.893 |

Median step allocations changed by at most 48 bytes in this pair.
Wrapped diagnostics reused the agreement already made on entry,
saving between 14,784 and 20,535 bytes per call. Process peak changed
from 1,283,670,016 to 1,212,841,984 bytes.

The largest repeat step ratio was for EM with a single interval. The
[read-only comparison](agreement.txt) alternated the order of two
checks on the same trajectory. One ran the full standalone agreement
and the other ran only the checks shared with the wrapper. Every
actual step kept the standalone check. In 909 pairs, the median
times were 19.6 and 19.5 µs, both allocating 14,816 bytes. The median
of the individual time differences rounded to 0.0 µs. The extra clock
check alone did not reproduce the whole-step difference.

This small shared-host test does not isolate the cause of the timing
variation. Exclusive runs at representative occupancy are still needed
for resource acceptance. The zero-log wrappers exercise exact clock
receipts without measuring active collision work.

## Reproduction

The Windows workstation used an Intel Core Ultra 7 265K, Julia 1.13.5,
MPI.jl 0.20.29 with Microsoft MPI, FFTW.jl 1.10.0, PencilArrays 0.19.13,
PencilFFTs 0.15.4 and SpectralOperators 0.1.10. Use one Julia, FFTW,
OpenBLAS and OpenMP thread per rank. Point project OLD at `c9e444f4`
and NEW at the pencil sources in `17e52282`. The candidate ran from the
live checkout alongside unrelated device work. The logs replace local
checkout paths with these source revisions.

Run the same driver with fresh output directories for each pair.
For the short run change the counts to 9 and 3. For the reverse run
use 101 and 5 and swap which project runs first.

```sh
mpiexec -n 2 julia --startup-file=no --threads=1 -O0 --check-bounds=yes --project=OLD compare.jl 101 21 FIRST
mpiexec -n 2 julia --startup-file=no --threads=1 -O0 --check-bounds=yes --project=NEW compare.jl 101 21 SECOND FIRST
mpiexec -n 2 julia --startup-file=no --threads=1 -O0 --check-bounds=yes --project=NEW compare.jl agreement
```
