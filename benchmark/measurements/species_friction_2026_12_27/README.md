# CPU species friction on 27 December 2026

At zero current, a single ion population has no Coulomb recoil or heating.
Two markers at each node give a deposited transverse flux of 7 and a
density of 25 in Float64 or 13 in Float32. Rounding the quotient before
multiplication gives a spurious slip of `2^-50` or `2^-21`. The corresponding
resistivities `2^50` and `2^21` make the spurious recoil one. A first
half-kick at `dt = 0.125` changes every transverse velocity by −0.0625.
The recommended upper bound is 0.24 in both runs.

In [the baseline](baseline.txt), both controls show this error and the
final assertion fails. [The correction](candidate.txt) gives exactly zero
recoil, heating and velocity error in both precisions. The
[regression tests](../../../test/models/hybrid_pic_friction.jl)
also cover two moving species, an empty tracer, a nonzero current and a
one-spacing velocity perturbation on either side of the common drift.

## Work and memory

[The full run](run.jl) also evolves two beams of equal charge density and
opposite velocities on 256 periodic cells with 16 particles per species
per cell. It checks both accelerations and the pressure increase against
the uniform solution. Raw and archived restores must repeat the next
step's fields, pressure, recoils, particle coordinates, velocities,
energy budget and clock. Both revisions passed these controls.

The table reports medians for samples 1 through 7. Sample 0 includes
compilation. The runs used Julia 1.13.5 on Windows, one Julia and BLAS
thread, and an Arrow Lake CPU. Other jobs shared the machine. The step
time ranges overlap, and file operations showed large outliers.

| Operation | Baseline ms | Corrected ms | Baseline allocated bytes | Corrected allocated bytes |
| --- | ---: | ---: | ---: | ---: |
| Construct and initialize | 0.7106 | 0.7015 | 1,732,946 | 1,732,898 |
| Advance | 1.4087 | 1.3467 | 20,565 | 20,597 |
| Energy budget | 0.0182 | 0.0193 | 112 | 112 |
| Write checkpoint | 18.0932 | 14.3439 | 654,796 | 654,812 |
| Restore checkpoint | 2.2270 | 1.8603 | 1,070,641 | 1,070,545 |
| Write archive | 79.2724 | 72.2788 | 1,752,348 | 1,752,860 |
| Restore archive | 3.2858 | 2.8937 | 1,549,304 | 1,549,864 |

Process peak resident memory including compilation and both precision
controls was 809 MiB for the baseline and 885 MiB with the correction.
The table uses Julia's per-operation heap allocation counts.

[The isolated measurement](kernels.jl) times friction mixing and recoil
on 32,768 cells, including dense and sparse populations. Each of
[five samples](kernels.txt) averages 12 repetitions after warmup.
The additional arithmetic costs time. For three populated species
with distinct drifts, the median rose from 0.832 to 1.872 ms in Float64
and from 0.766 to 1.179 ms in Float32. Every measured kernel pair
allocated zero bytes after warmup. The extreme-range rational fallback
is outside this timing sample.

## Open Hall migration

[The older writer](legacy.jl) saved raw and archive records at initialization
and after one step with an empty charge-11 tracer. The earlier policy
gave an interior electric field of `−2^-52` at initialization. The v2
loader verifies that v1 field, restores zero and retains all recorded work.
[Both formats and both times](legacy.txt) passed field-by-field comparison
with the original state apart from the derived electric field and the
version. Rewriting and restoring the migrated state reproduced its next
step exactly. A step already taken with v1 can leave physical changes in
the saved ions and magnetic field. Migration keeps those changes.

## Reproduction

Use two instantiated Julia environments with MPI.jl and HybridPlasmaPIC
pointing respectively to `b8eef1a5ca0e544734bb445afc4d6ea8221e43e7`
and the corrected checkout. Run the following PowerShell commands from
this measurement directory with `$old` and `$new` set to those environment
paths. The baseline `run.jl` exits with the recorded assertion failure.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$dir = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
foreach ($envpath in $old, $new) {
    julia --startup-file=no --threads=1 --heap-size-hint=2G --project="$envpath" run.jl
    julia --startup-file=no --threads=1 --heap-size-hint=2G --project="$envpath" kernels.jl
}
julia --startup-file=no --threads=1 -O0 --heap-size-hint=2G --project="$old" legacy.jl write "$dir"
julia --startup-file=no --threads=1 -O0 --heap-size-hint=2G --project="$new" legacy.jl read "$dir"
```
