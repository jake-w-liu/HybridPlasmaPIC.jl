# Current from an injected pair

The [measurement plan](contract.txt) fixes the problem and comparison
before the repair. On a three-cell periodic line of length 3, each node
starts with one electron and one ion of unit weight and mass. Their
charges are −1 and +1, their y velocities are 3/4 and 0, and the uniform
electric field is −1/2 along y. All other components and the magnetic
field vanish. An interval of 1/2 puts the velocities at 7/8 and −1/8.
The current is −1 at each node, so the electric field returns to zero.

One equal-weight pair is born then with a common velocity of 1 along y.
Its two midpoint stencils are identical over the next interval. It adds
zero to the existing current. Consequently the current stays at −1 and
the field reaches 1/2 everywhere, regardless of the new weight.

With pair weight `2^(precision(T)+1)`, the [parent](writer.txt) lost
the existing current at one node in both Float32 and Float64. The
[witness](witness.jl) also uses a unit-weight control. The paired solver
now checks the magnitude of the net current against each population's
unsigned contributions at each node. Where severe cancellation occurs,
it adds signed products from both populations with a common exact sum
before rounding. The [model guide](../../../docs/PAIRED_EMPIC.md)
describes the screen.

The [reader](reader.txt) restored both parent formats in a new process
and passed all 52 checks. The next step preserved the unit-weight
trajectory exactly and recovered the missing current in both heavy
cases. A separate [prescribed midpoint test](controls.jl) uses all
three current components on lines, planes and boxes, with each of the
four shapes, both precisions and two weights. [All 48 cases](controls.txt)
passed. The maximum absolute error was zero for NGP, CIC and TSC.
For PCS it was 2.39 × 10⁻⁷ in Float32 and 3.34 × 10⁻¹⁶ in Float64 or
less. These controls test deposition before the Fourier correction.

## Complete steps

These runs used Julia 1.13.5 on the shared Windows workstation, one
Julia thread, one OpenBLAS thread, one FFTW thread and the same
dependencies. The [parent](parent.txt) used the source at
`af1303904351722bc99c7fd5c5ad5cbf15c6433a`. The [candidate](candidate.txt)
used that source with just the paired current repair. Each run used
the production [restart driver](../../empic_restart.jl) with seed 42,
4,096 initial particles per species, source seed 7, 512 births per call,
two substeps and a final partial batch. The table gives the median
time and median allocated bytes for steps two through six. The counts
increase between steps. Setup, diagnostics, checkpoint IO and peak
resident memory including compilation are in the logs.

| Mesh and shape | Parent ms | Candidate ms | Parent bytes | Candidate bytes |
|---|---:|---:|---:|---:|
| 128 CIC Float64 | 12.93 | 16.21 | 5,893,472 | 5,903,952 |
| 16² TSC Float32 | 77.23 | 69.04 | 28,670,314 | 39,235,234 |
| 8³ PCS Float64 | 1,068.07 | 1,319.96 | 267,299,170 | 267,330,732 |

All six median ratios stayed below the 1.5 investigation threshold.
Peak resident memory after all three models was 958.0 and 963.5 MiB.
The plane allocated 37% more on the median step. The timed box
save took 368 and 560 ms. That single sample exceeds a ratio of 1.5
on an unchanged writer. Shared machine load and garbage collection
limit conclusions from these timings.

The [bounds-checked tests](verify.txt) passed all 442 checks. After
six steps, the two Float64 histories and next states matched the
parent exactly. In the Float32 plane the maximum absolute changes were
9.32 × 10⁻¹⁰ or less in E, 5.46 × 10⁻¹² or less in B and 1.50 × 10⁻⁸
or less in J. All three runs continued exactly in a fresh process from
both their own raw and archived states.

The [cross-revision comparison](continue.jl) also imported the six
original production files and matched their initial diagnostics.
Both file formats gave identical continuations on the repaired solver.
The line and box followed the earlier step exactly. On the plane,
advancing the imported parent state changed J by at most
7.46 × 10⁻⁹ relative to the earlier solver, measured in absolute units.

## Reproduction

Use matching Julia 1.13.5 projects pointing to the two solver trees,
with FFTW as a direct dependency. Create empty output directories
`old`, `new` and `pairs`. Run the commands in separate processes with
one OpenBLAS thread. The pre-existing benchmark script is the same
for both revisions.

```sh
d=benchmark/measurements/paired_current_2026_12_27
models='pair_line pair_plane pair_box'
julia --startup-file=no -t1 --heap-size-hint=800M --project="$parent" benchmark/empic_restart.jl measure old $models
julia --startup-file=no -t1 --heap-size-hint=800M --project="$revision" benchmark/empic_restart.jl measure new $models
julia --startup-file=no -t1 -O0 --project="$parent" "$d/witness.jl" write pairs
julia --startup-file=no -t1 -O0 --project="$revision" "$d/witness.jl" read pairs
julia --startup-file=no -t1 -O0 --project="$revision" "$d/continue.jl" old replay new $models
julia --startup-file=no -t1 -O0 --project="$revision" "$d/controls.jl"
julia --startup-file=no -t1 -O0 --check-bounds=yes --project="$revision" test/runtests.jl models/paired_empic.jl
```
