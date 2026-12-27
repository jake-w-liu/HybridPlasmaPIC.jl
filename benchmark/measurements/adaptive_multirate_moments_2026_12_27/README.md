# Adaptive Maxwell parent moments

On a periodic slab with alternating refinement, a stationary uniform
magnetic field produced a relative error of 1.20327 × 10⁻⁴ at time
1/32 with the leaf split and the slab metric at n = 64. With the same
inputs, the [parent split](../../../docs/ADAPTIVE_MAXWELL_VACUUM.md#constant-magnetic-intensity-on-refined-parents)
gave zero error at the first and last steps for every tested resolution.
The original split remains the default.

```julia
model = AdaptiveMaxwellMultirate(topology; dt, split=:parent_moments, metric=:slab_moments)
```

The temporal split and the spatial metric are independent. This study
covers fixed-topology scalar media on one CPU. The
[pre-edit controls](contract.md) include the earlier
[stationary and interface failures](../adaptive_gauss_wave_2026_12_27/README.md).
No result here qualifies oblique transmission, remeshing, resonance
avoidance, live-particle coupling, accelerator execution or matched-error
production cost.

## Field evolution

[run.jl](run.jl) calls the earlier Gauss-wave programs with the public
constructors. In the logs, `baseline` uses the leaf split, `candidate`
uses the parent split, and `single` and `fine` use single-rate fields.
All four use the slab metric, which reduces to the standard diagonal
form on the uniform fine control. The parent-average prototype supplies
an independent two-level reference. The first and last public steps of
each candidate run must reproduce its fields and signed work exactly.
The prototype recomputes its columns by applying each physical leaf
matrix to a constant field.

* The [27 stationary runs](static.txt) include a periodic tile at
  n = 2, 4, 8, 16, 32 and 64, the larger box comparison at n = 4,
  and fixed-mesh time refinement. In all ten candidate runs, both
  physical errors, splitting work and rounding work were exactly zero.
  The leaf split's first-step error at n = 64 was 5.87120 × 10⁻⁶.
* The [72 wave evolutions](wave.txt) include both propagation directions,
  raw and Gauss-compatible inputs and uniform fine controls. Each
  candidate had relative Hodge errors 0.0409751, 0.0102180 and
  0.00256509 at n = 4, 8 and 16. The ratios were 4.01009 and 3.98349.
  The counterpropagating errors decreased by factors 3.54471 and
  3.86434. The fixed-mesh temporal ratio was 4.00192. The reported
  Gauss changes were zero throughout. The physical fields' error norms,
  signed work and ratios agree with the earlier
  [offline prototype](../adaptive_metric_2026_12_27/wave.txt).
* The [three-level controls](geometry.txt) use a 75-leaf periodic
  mesh, then a mesh with PEC walls normal to x. The relative
  permeability jumps from one to three inside a refined parent. A
  tangential H field remained stationary for both metrics. The
  independent dense reconstruction uses the physical mass matrices
  and an explicit three-column projection per refined parent. All
  twelve band loads agreed with the sparse implementation to
  4.27 × 10⁻¹⁴ or better. The electric and magnetic matrices passed
  Cholesky checks and the band spectra were nonnegative to the
  stated eigensolver tolerance. Each measured maximum generalized
  eigenvalue lay below its own squared-frequency bound. The bounds
  can be very conservative. On the periodic slab metric at level two
  the maximum was 256.44 and the bound was 204730.3.
* The [repeat with deliberate faults](spectral.txt) passed 114 checks.
  Omitting transfers broke the per-level stationary load. Reversing
  the fine-level subtraction changed the sum of the loads. Removing
  permeability from the projection weight broke the stationary material
  interface. Using half of the scaled electric diagonal without the
  stabilization correction violated the lower bound.

The [stationary repeat](static-final.txt) and [wave repeat](wave-final.txt)
on the formatted source reproduced every logged physical error, work
term and ratio. [JuliaFormatter 1.0.62](style.txt) rewrapped a test
call. The [final check](formatter-final.txt) left the eight Julia
files in this change unchanged.

A separate compiler fix moved the optional material lookup in the
electric CFL comparison into two dispatch methods. The
[three-level repeat](spectral-cfl.txt) on digest `13ccd15f` passed
all 114 checks. All twelve band records, including the bounds,
eigenvalues and load residuals, agree exactly with the preceding
run. The full wave and restart measurements retain their earlier
source digests.

## Restart

The [old writer](legacy-write.txt) saved eight states using the original
split. These vary prescribed charge, partitioning and pending intervals.
The [new reader](legacy-read.txt) checked all 16 raw and archive restores
and continuations. All eight serialized-state fingerprints agree.
The [explicit writer](original-writer.txt) and
[reader on the formatted source](current-reader.txt) reproduced
those fingerprints. The earlier script selected read or write by
file existence. The current modes require separate invocations and
a missing input fails the read.

The [new writer](write.txt) saved eight parent-split states with the
slab metric, two logical partitions and both Float32 and Float64.
Its test count is zero. A [fresh reader](read.txt) passed 80 checks
of the next step or finest interval, rejection of the other split
and metric, and unchanged destinations after failed restores. These
models include a nonzero prescribed current. The logical partitions
ran on one thread.

The [focused multirate suite](tests.txt) passed 270 checks, including
rejection of a remeshed checkpoint, a damaged pending cochain, and
the other split or metric without changing the destination.

## Costs

[paired.jl](paired.jl) initializes the same 4 × 2 × 2 partially refined
wave in every trial. The original-split slab control uses the internal
field constructor of the earlier experiment. The table gives median
time in ms and median allocated MB for six warm steps, three per trial
after discarding the compilation trial. All three logs contain setup,
diagnostics, save and restore costs and peak process memory.

| Metric | [Original source](frozen.txt) | [Unchanged split](unchanged.txt) | [Parent split](balanced.txt) |
|---|---:|---:|---:|
| Standard | 12.19 ms, 8.46 MB | 13.62 ms, 8.46 MB | 15.58 ms, 11.17 MB |
| Slab moments | 16.87 ms, 13.46 MB | 15.95 ms, 13.46 MB | 18.28 ms, 14.88 MB |

The unchanged split reproduced the original diagnostic fingerprints
and passed the 1.5× warm time and allocation screen. The new split passed
the allocation screen against each corresponding spatial metric. Its
level schedule occupied 101336 bytes in this example, compared with
3648 bytes before the projection. These figures exclude the field
model. Peak RSS across the three processes was 1.125 GB. The largest
process RSS in the separate wave sweep was 1.402 GB.

Archive restore on the standard metric took a median 41.0 ms on
the original source and 383.1 ms in the first parent-split pair.
The [interleaved repeat](archive.txt) timed both policies in one
process. Across five post-compilation trials the medians were 41.28 ms
and 43.87 ms. With explicit garbage collection before the measured
loads the medians were 41.04 ms and 44.61 ms. Each measured restore
had zero recorded GC time in these repeated trials. The first pair
did not record GC time, so the cause of its long samples remains
undetermined. Both sets retain the original samples.

The [three-level trajectory](trajectory.txt) used a nonuniform initial
electric cochain and its curl on 75 leaves with four finest intervals
per macro step. All four two-step histories closed the physical work
ledger and advanced both fields. On the standard metric, one second
step took 264 ms and allocated 151 MB with the leaf split, versus
347 ms and 157 MB with parent moments. The corresponding slab-metric
samples were 824 ms and 116 MB, and 967 ms and 135 MB. The schedule
grew from 4272 bytes to about 133 kB. These are single warm samples
on a shared machine.

## Reproduction

Use one Julia 1.13.5 process and one BLAS thread on the CPU.
Set BASE and NEW to projects containing the respective source and MPI.
Use distinct empty directories for the two restart pairs. From here run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
job() {
    julia --startup-file=no --threads=1 --gcthreads=1 -O0 \
        --compiled-modules=existing --heap-size-hint=800M \
        --heap-target-increment=96M "$@"
}
old=$(mktemp -d)
new=$(mktemp -d)
job --project="$BASE" paired.jl old "$old"
job --project="$BASE" paired.jl legacy-write "$old"
job --project="$NEW" paired.jl legacy-read "$old"
job --project="$NEW" paired.jl old "$old"
job --project="$NEW" paired.jl balanced "$new"
job --project="$NEW" paired.jl archive "$new"
job --project="$NEW" run.jl wave
job --project="$NEW" run.jl static
job --project="$NEW" controls.jl geometry
job --project="$NEW" controls.jl trajectory
job --project="$NEW" controls.jl write "$new"
job --project="$NEW" controls.jl read "$new"
job --project="$NEW" ../../../test/runtests.jl models/adaptive_maxwell_multirate
```

The parent snapshot began at 9ea72da1 with the standalone metric
changes. Its sorted adaptive Maxwell and Yee source digest `125cd34d`
matches those files at 11fc3f4a. The first implementation ran as
`55f99cde`. Two line wraps in the split admission and Gram weight
changed the digest to `e81ad4be`. The digests in each log normalize
line endings to LF. The local Julia projects used the checkout's
dependencies with MPI 0.20.29, FFTW 1.10.0 and SpectralOperators
0.1.10 on one Intel Core Ultra 7 265K under Windows 11 Pro 10.0.26300.
Directory prefixes in error logs are abbreviated.

## Earlier failures

The first [paired comparison](double-transfer.txt) applied the
prototype correction to a model already using the new split. Its
endpoint comparison failed. The corrected reference applies its
projection to the original split. The first [suite launch](launch.txt)
lacked the test support file `tools/coverage_common.jl` in the isolated
source tree. Copying the frozen tools directory restored that dependency.
The [first integrated test](captured-target.txt) rebound its outer
model variable in a nested constructor. The two attempted cross-metric
loads then targeted the same model. The corrected test keeps the
constructed models distinct and checks that identity before trying
to load. Neither of these test corrections changed the field update.
