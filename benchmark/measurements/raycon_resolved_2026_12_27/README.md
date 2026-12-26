# Where the 60 MHz ray deposits its energy

The [M063 experiment](../raycon_m063_2026_12_27/README.md) measured
integrated absorbed power. Here the observable is the full array of
energy shares over the radial and poloidal nodes, summed over toroidal
sectors. An error of 0.01 means one percent of the launch. For each
species we measure the signed sum of nodal errors, their absolute
sum (L1), and the largest absolute error at any node.

The [driver](../../raycon_resolved.jl) uses the same 60 MHz deuterium
launch, no conversion, one trace, `σ = 0.008`, and the
[independent SI solver](../../raycon_absorption_reference.jl). Fixed
RK4 steps and bisection of both inner wall crossings give incremental
absorption on the part of the path in the annulus. Explicit polar
coordinates and linear hats give the dose at each node. This calculation
uses neither production wall cuts nor cubic fits, stencils or volumes.
Refining the reference from 65,536 to 131,072 steps changed the total by
at most 4.59 × 10⁻¹⁴ and the array by at most 2.76 × 10⁻⁸ in L1.

## Checks and results

The limits chosen before implementation were 2 × 10⁻⁸ for the reference
integral and 2 × 10⁻⁵ for reference L1. At adaptive tolerance `1e-9`
the resolved L1 limits were 0.002 for electrons and 0.00008 for ions
at every mesh, with at least 10× and 4× reductions over midpoint at
32 radial cells. For the same samples, an independent reconstruction
of the default midpoint rule must match production to 10⁻¹¹ in L1.
The original relative tolerances on the coupled electron pressure
increment and integrated heat are 0.001 and 0.0001.

The [245 checks](maps.txt) include five ray tolerances on each of
five meshes with `(M+1, 2M+1, 3)` nodes. The direct midpoint control
passed all 50 comparisons. Three deliberate changes to the SI map at
`M=8` reversed the poloidal angle, dropped the radial interpolation or
discarded the inner ring. Each exceeded both species' L1 limits.

| Radial cells at `1e-9` | Electron midpoint | Electron resolved | Ion midpoint | Ion resolved |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.0015313 | 0.00004482 | 0.00062983 | 0.000004425 |
| 4 | 0.0015748 | 0.00006596 | 0.00062983 | 0.000004425 |
| 8 | 0.0027848 | 0.00010296 | 0.00062983 | 0.000004426 |
| 16 | 0.0270047 | 0.00014105 | 0.00062983 | 0.000004427 |
| 32 | 0.0494723 | 0.00019542 | 0.00063106 | 0.000004428 |

At 32 cells the SI solver mapped 0.6170252 to electrons and 0.00660024
to ions. The default electron integral differed by +0.00130579, while
its L1 error was 8.02% of the mapped electron share. The largest nodal
error was 16.94% of the reference peak. Resolved deposition reduced L1
by factors of 253 and 143 for electrons and ions respectively. Its
signed errors were +1.83 × 10⁻⁸ and −4.43 × 10⁻⁶.

| Adaptive tolerance at 32 cells | Resolved electron L1 | Resolved ion L1 |
| ---: | ---: | ---: |
| `1e-6` | 0.00297825 | 0.000066959 |
| `1e-7` | 0.00190626 | 0.000047514 |
| `1e-8` | 0.00069247 | 0.000004474 |
| `1e-9` | 0.00019542 | 0.000004428 |
| `1e-10` | 0.00007750 | 0.000001006 |

At `1e-6` the resolved electron error still exceeded the target set
for `1e-9`. Refining only the mesh with a fixed trace increased the
resolved electron L1 error. The line source has zero physical width.
These checks establish neither a continuum limit for the heated sheet
nor experimental accuracy of the damping law.

With one cold ion per cell, we recovered work from the live pressure
change over `1/16384` using independently integrated toroidal volumes,
including both half-weight wall rings. For the measured opening
density and temperature, L1 errors against the SI node map were
0.00004998, 0.00009474 and 0.00013776 at 4, 8 and 16 cells. The maximum
relative discrepancy between pressure change and the production source
increment was 6.61 × 10⁻⁸. For their volume integrals it was 6.31 × 10⁻¹².

## Regression and restart

The [production tests](tests.txt) include both precisions, wall
transits and tangencies, stationary rays, a seam crossing, duplicate
conversion times, a prescribed linear absorption rate, a simultaneous
live electron and ion step, restart mismatch rejection and a joint
receiver comparison. Two precision issues surfaced during development.
Rounding a slope ratio before restoring the absorption increment failed
[two exact radial moments](tests_first.txt). Rounding after multiplication
preserved both. Fixed 96-bit crossing fractions also [merged both walls](crossings.txt) in a narrow
annulus traversed on a long chord. Increasing the precision with chord
length restored the exact nonzero share of 2⁻¹⁰³. The crossing comparison
uses the long chord in the production tests with unit gain. The first
test log abbreviates local paths.

The [writer](writer.txt) and [fresh reader](reader.txt) check both
raw and archive checkpoints after four steps of `1/8192`, then two
more steps against the uninterrupted trajectory. Each of the four
cases uses either the cold electron-heating setup or a warm single
ion receiver with four markers per cell, and either midpoint or
resolved deposition. The mesh has 2 radial cells and 5 poloidal nodes.
These runs cover serial CPU evolution. No rank, device, conversion
physics or extended history acceptance follows from these comparisons.

## Costs and reproduction

Per-map times include single-sample noise. On the 32-cell trace at
`1e-9` the electron map took 0.86 ms and allocated 1.21 MB with midpoint,
18.49 ms and 18.22 MB with resolved deposition. The ion map took
1.17 ms and 1.23 MB with midpoint, 22.95 ms and 18.70 MB with resolved
deposition. The more expensive rule is opt-in.

For whole calls the writer excludes trial zero, alternates order, and
reports the ratio of medians and the median of paired ratios across three
trials for both seconds and allocated bytes. Each must be at most 1.5
to pass the cost screen. In the [first run](writer_first.txt) warm ion
archive save missed that screen with a time ratio of 1.631 and paired
ratio of 1.050. Its [reader](reader_first.txt) passed. The second run
used the increased crossing precision for extreme chords. All trials
are retained.

In the second run all 28 screens passed. The highest time ratio over
both statistics was 1.257 rounded up. Warm ion archive save measured
1.008 and 1.091 respectively. The small sample and the first run's
miss leave timing reproducibility open. The table reports second-run
medians for four steps and the file sizes in trial three. Peak resident
memory of that writer, including compilation, was 1,457,143,808 bytes.

| Receiver | Rule | Time (s) | Allocated (MB) | Raw (bytes) | Archive (bytes) |
| --- | --- | ---: | ---: | ---: | ---: |
| Electron | Midpoint | 0.5005 | 333.63 | 46,449 | 47,039 |
| Electron | Resolved | 0.5446 | 359.11 | 46,493 | 47,083 |
| Ion | Midpoint | 0.5113 | 342.56 | 59,013 | 59,603 |
| Ion | Resolved | 0.5533 | 368.17 | 62,169 | 62,759 |

Run from the checkout with the package dependencies available. The
measurements used the working tree based on `4b705d2f` with the new
deposition changes and concurrent unrelated edits. Julia 1.13.5 ran
on Windows on an Intel Core Ultra 7 265K with one Julia thread and one
BLAS thread. The checkout was developed in a separate project with
FFTW 1.10.0, MPI 0.20.29 and SpectralOperators 0.1.10. Other processes
shared the machine.

```sh
export OPENBLAS_NUM_THREADS=1
julia --startup-file=no --threads=1 --gcthreads=1 --project=. --check-bounds=yes benchmark/raycon_resolved.jl
julia --startup-file=no --threads=1 --gcthreads=1 --project=. benchmark/raycon_resolved.jl write PATH
julia --startup-file=no --threads=1 --gcthreads=1 --project=. benchmark/raycon_resolved.jl read PATH
julia --startup-file=no --threads=1 --gcthreads=1 --project=. --check-bounds=yes -O0 test/runtests.jl raycon electrons/annulus_rf_heating models/toroidal_annulus_ion_rf models/toroidal_annulus_hybrid_restart models/toroidal_annulus_hybrid_wall_restart
```

Use the same new directory for both occurrences of `PATH`. The reader
must run in its own Julia process.
