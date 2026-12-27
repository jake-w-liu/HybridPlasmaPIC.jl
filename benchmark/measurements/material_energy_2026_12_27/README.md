# Relativistic energy at a returning material wall

A neutral unit-mass, unit-weight marker approaches the lower x wall at
`vx = −2⁻²⁹` and `vy = nextfloat(0.75, 10)`. Normal restitution of 1/2
gives `vx = 2⁻³⁰` at departure and leaves `vy` unchanged. With `c = 1`
and `vz = 0`, the squared speed decreases by `3 × 2⁻⁶⁰`. The old formula
used exact γ² and a rounded γ in `|v|² γ²/(1 + γ)`. It reported a loss
of 3.983534103733987e−17 by the wall. At 256-bit precision the material
gains 4.495980647412428e−18 per marker. The [original writer](matwrite.txt)
and [revised reader](material_read.txt) record both the computed value and
the reference for this contact.

## Sources and procedure

The [parent](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/a30947df40ddf694801e93ebb7920a33c115dd1b)
writes policy v3. The [revision](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/b3bb56580199a2ced61fe302297bc2a4d83597dd)
writes v4. Both use the same [plasma initial conditions](../../material_yee_walls.jl)
from Git blob `33a78e2d01a8ccd9e6e1555e7c1c977aa9d1a566`. The serial CPU runs used
Julia 1.13.5, FFTW 1.10.0, SpectralOperators 0.1.10 and MPI.jl 0.20.29 on
Windows 11 build 26300 with a Core Ultra 7 265K. One thread ran in each
process with `OPENBLAS_NUM_THREADS=1` and `--heap-size-hint=900M`. Only one
measurement process ran at a time. Other jobs shared the host.

[The comparison](costs.jl) constructs each model and advances its first
synchronized step. For the grazing case all 64 markers meet the same wall
within the interval of 1/8. The two charged plasmas use the first interval
of 1/16, 256 electrons, 256 ions, 16 tracers and a scheduled birth. One
plasma has returning walls in two dimensions and one has collectors in
three dimensions. Each later process compares the complete fields, charge,
current, particles, time and step with the first parent endpoint. The
reader also compares the diagnostics of each native restart with the
uninterrupted run. For the revision it checks both migrated formats
against a fresh v4 step and continues both through a second step.

## Accuracy

The independent reference uses `m w c² (γ − 1)` at 256-bit precision for
each stored velocity. The kinetic error is the absolute discrepancy in
the total live kinetic energy. The event error is the largest absolute
discrepancy in energy transferred on a birth, return or capture.

| Case | Events | Kinetic error v3 | Kinetic error v4 | Event error v3 | Event error v4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Grazing | 64 | 1.45e−15 | 4.34e−38 | 4.43e−17 | 4.50e−40 |
| Returning, 2D | 14 | 1.47e−16 | 1.64e−39 | 4.89e−17 | 1.19e−39 |
| Collecting, 3D | 14 | 8.11e−16 | 5.97e−40 | 9.61e−17 | 2.88e−39 |

The summed material gain on the grazing step changes from
−2.5494618263897515e−15 to +2.877427614343954e−16. The bulk Gauss
residuals are unchanged. This comparison isolates the energy formulas
at one step. The longer [wall campaign](../../material_yee_walls.jl)
checks accumulation and refinement separately.

## Time and memory

The four logs preserve the actual process order
[parent 1](parent_1.txt), [revision 1](revised_1.txt),
[revision 2](revised_2.txt), [parent 2](parent_2.txt). The
[reducer](summary.jl) skips index zero for every case and keeps all
eight subsequent observations per operation over the two processes.
[All summaries](summary.txt) include the measured range, median time
in garbage collection, allocated bytes and file sizes. Each raw log
also gives the cumulative peak process memory in bytes after each
case, including startup and compilation.

The table reports medians for one operation. The allocation unit is one
million bytes. Save and load refer to raw checkpoints. Each native load
reads a file written by its own revision. A migrated load reads the
original v3 file and publishes a v4 state. Loading excludes construction
of the target. The snapshot and both archive operations are in the
[full table](summary.txt).

| Case | Operation | v3 ms | v4 ms | v3 MB | v4 MB |
| --- | --- | ---: | ---: | ---: | ---: |
| Grazing | Step | 6.16 | 7.40 | 6.74 | 7.51 |
| Grazing | Diagnostics | 1.11 | 1.49 | 1.04 | 1.24 |
| Grazing | Save | 21.20 | 25.12 | 7.92 | 8.69 |
| Grazing | Load | 8.84 | 10.29 | 7.46 | 8.23 |
| Grazing | Load v3 in v4 | — | 15.09 | — | 15.17 |
| Returning, 2D | Step | 140.65 | 146.01 | 78.68 | 82.02 |
| Returning, 2D | Diagnostics | 5.08 | 7.49 | 4.98 | 6.61 |
| Returning, 2D | Save | 157.28 | 175.83 | 87.67 | 91.02 |
| Returning, 2D | Load | 133.66 | 159.37 | 87.24 | 90.59 |
| Returning, 2D | Load v3 in v4 | — | 282.29 | — | 173.47 |
| Collecting, 3D | Step | 181.72 | 210.67 | 112.29 | 115.55 |
| Collecting, 3D | Diagnostics | 9.57 | 11.57 | 9.21 | 10.82 |
| Collecting, 3D | Save | 215.29 | 308.41 | 139.05 | 142.31 |
| Collecting, 3D | Load | 258.71 | 212.59 | 136.76 | 140.02 |
| Collecting, 3D | Load v3 in v4 | — | 426.03 | — | 265.72 |

Step allocations rose by 11.5% on the grazing case and by 4.2% and
2.9% on the charged 2D and 3D cases. The step time ranges overlap in
each comparison. For instance, the 2D step ranged from 128 to 177 ms
on v3 and from 70 to 158 ms on v4. Contention and garbage collection
limit what the observed times can establish about the cost of the
energy calculation alone.

The revised reader checks the original interval under v3 before
recomputing it under v4. That first migration allocates 1.84 to 1.91
times as many bytes as a native v4 load. Saving the upgraded run avoids
another migration. The largest cumulative process peaks were 865.5 MiB
on v3 and 906.9 MiB on v4.

## Restart and accuracy checks

[The parent](matwrite.jl) writes 24 checkpoints and 24 archives for
Float32 and Float64. These cover three restitution coefficients, with
and without an emission before the saved interval, and one or two
steps in the latest call. The parent explicitly reproduces the
negative sign for the two inelastic Float64 returns. [The reader](material_read.jl)
checks the restored diagnostics, the next step and the policy in the
new file. It also checks the data that the MPI reader partitions into
one, two and four slabs. A separate v2 case combines an exactly timed
terminal hit with the former rounded point. These local partition
checks run in a serial process. The collective path has its own
[four-rank test](../../../test/mpi/material_yee.jl).

The same reader evaluates kinetic energy from the least positive
Float64 through `prevfloat(1.0)`, checks monotonicity and agreement
with the former momentum, and verifies the exact pulse energy of
25/64 per unit mass. [The shared fixture](witness.jl) and the three
sets of reader checks retain their assertions.

## Reproduction

Use Julia 1.13.5 on Windows and two environments pointing to the
indicated package revisions. Set `$parent` and `$revision` to the
respective project directories. Use PowerShell 7 in this directory.
The first run supplies the files for the other three.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$common = @('--startup-file=no', '-t1', '--heap-size-hint=900M')
$logs = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
$files = Join-Path $logs.FullName 'files'
julia @common --project=$parent costs.jl $files v3 1 4 > "$logs/parent_1.txt"
julia @common --project=$revision costs.jl $files v4 1 4 > "$logs/revised_1.txt"
julia @common --project=$revision costs.jl $files v4 2 4 > "$logs/revised_2.txt"
julia @common --project=$parent costs.jl $files v3 2 4 > "$logs/parent_2.txt"
julia @common --project=$revision summary.jl $logs.FullName
julia @common --project=$parent -O0 --check-bounds=yes matwrite.jl $files
julia @common --project=$revision -O0 --check-bounds=yes material_read.jl $files
```
