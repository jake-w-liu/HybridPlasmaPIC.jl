# Adaptive Maxwell slab metric

The [standalone solver](../../../docs/ADAPTIVE_MAXWELL_VACUUM.md#matching-moments-at-a-slab-interface)
with `metric=:slab_moments` passed the [wave tests](wave.txt) on both
propagation directions. Its relative full-field errors at n = 4, 8, 16
were 0.0408703, 0.0101872 and 0.00255689. All three tests used the
same dyadic refinement pattern, with the right half refined and the
period in each transverse direction equal to two base spacings.

This is a new optional metric. The default field policy still gives
the [prior failed ratios](../adaptive_gauss_wave_2026_12_27/README.md).
The current public multirate, sourced, particle and accelerator
constructors also retain their original metrics.

## Spatial and time tests

The [wrapper](run.jl) calls the [original program](../adaptive_gauss_wave_2026_12_27/run.jl)
with the same initial cochains, reference, split controls and thresholds.
The two split measurements use an internal constructor with the new field.
They test a fixed two-level spatial discretization. They do not supply a
new production multirate configuration or restart policy.

The two directions gave the same relative norm ratios. The integrated
analytic plane wave had exactly zero discrete charge. The original raw
and projected input families then gave identical results. The logged
Gauss changes were zero in all 72 evolutions, including the uniform
control. The counterpropagating component decreased on every refinement.
All twelve fixed-mesh time ratios were between 4.00138 and 4.00192.
The test uses the Hodge norm of each solver. Changing the metric also
changes the error norm.

| Evolution | Ratio 4 to 8 | Ratio 8 to 16 |
|---|---:|---:|
| Single rate | 4.01191 | 3.98424 |
| Original split, experimental field | 4.01288 | 3.98784 |
| Parent-average split, experimental field | 4.01009 | 3.98349 |
| Uniform fine | 3.97801 | 3.99456 |

## Derivation and failed alternatives

The [staged controls](contract.md) give the moment identities and
sequence of comparisons. Each case uses the local charts on the two
sides of the interface. For example Bz = x has curl −ŷ. On unit root
cells, the original weak Ampère load differs from the expected one by
1/8 on a coarse-to-fine plane and up to 1/4 in reverse. On one coarse
cell the electric mean of Ey = x acquires an x component of 1/4.
The electric charge at the interface then has magnitude 1/8.

- [Standard scalar metric](baseline.txt) failed the affine Ampère test
  in 96 of 96 cases. The electric mean and charge were wrong in 64 each.
  The magnetic mean, divergence and integrated Faraday checks passed.
- [Symmetric rows](first-affine.txt) corrected these local defects
  with the original reference weights, but [the 24 adaptive wave ratios](first-wave.txt)
  still missed the 3.5 limit.
- Anchoring the electric residual to the finest spacing and matching
  its diagonal to the slab rows gave [passing wave ratios](electric-only-wave.txt).
  That choice and the two-extreme-spacing anchor both failed the
  [two oblique cavity bounds](electric-only-corner.txt) with the magnetic
  form unchanged. The temporary comparison emitted a world-age warning
  while reporting its failed assertions. The two printed frequencies
  exceeded the corresponding upper bounds for each variant.
- The paired electric and magnetic stabilization gave
  [exact affine and quadratic loads](paired-affine.txt) and passed
  [both cavity bounds](paired-corner.txt) in the prototype. The standalone
  API and split wrapper reproduced all 72 prototype trajectories' logged
  physical errors, charge changes and work.

These preliminary logs retain the failed assertions, prototype names
and hashes where recorded. Local directory prefixes have been stripped.
They precede the production constructor. The current scripts below
exercise the exported metric and compare with a separate one-dimensional
endpoint matrix.

## Independent checks

The [public constructor replay](affine.txt) passed all 96 polynomial
cases in [affine.jl](affine.jl), including the extra integrated
quadratic load at each transition. Its peak process memory was 815 MB.

The [one-dimensional calculation](reduced.jl) assembles a dense
endpoint mass matrix from interval widths alone. In the
[three direct comparisons](reduced.txt), its +x single-rate errors
agreed with the three-dimensional measurements to 2.1 × 10⁻¹⁷
or better. The calculation uses the same phase, interval and exact
sinc face average. The n = 32 and 64 values are predictions from this
one-dimensional calculation only.

The [spatial operator test](spatial.txt) covered 16 inputs without
time stepping. For both directions the relative Ampère residual on
the adaptive mesh decreased from 0.14365 to 0.0023374 at n = 4 to 32.
The cross-polarization component and both charge measurements vanished.
Every integrated Faraday identity and uniform Yee symbol test passed.

The [stationary controls](static.txt) still distinguish the time
policies. The parent-average split preserved the constant field
exactly. The original split on the experimental metric had a nonzero
first-step error of 5.87 × 10⁻⁶ at n = 64. Its fixed-mesh time ratios
were between 3.99969 and 4.0. Passing the slab wave test does not
resolve this issue in the original split.

The [geometry run](geometry.txt) contains 643 checks. It covers
all 64 combinations of refining the six face neighbours of one
central leaf. For each Hodge form, it checks symmetry, equality
of a local matrix product and leaf energy, the global sum of leaf
energies, positive energy and a CFL comparison on one nonzero
cochain. The refined-corner squared frequency divided by π² was
0.50329 and 0.54575, inside the two prescribed intervals. The
defect decreased by a factor of 5.333.

The [vacuum suite](tests.txt) passed 223 checks including reversal,
adjoint work, invalid options and the uniform limit. A separate
[writer](write.txt) saved Float32 and Float64 states in both formats.
Its test count is zero. The [reader in a new process](read.txt)
performed all 12 comparisons of continued states and rejection of
mismatched policies without mutation.

## Resource observations

The [wave log](wave.txt) records Julia 1.13.5, an Intel Core Ultra 7
265K on Windows, one Julia thread and one BLAS thread. The process
high-water mark was 1.376 GB. For the n = 16 forward raw runs, the
single-rate advance and checks took 1.715 s and allocated 603 MB.
The uniform-fine run took 2.266 s and allocated 832 MB. Its error
was 0.00087872, smaller than the adaptive error. These runs include
diagnostics and do not compare speed at equal error.

The [earlier standard-metric measurement](../adaptive_gauss_wave_2026_12_27/wave.txt)
gave 0.0143077 for the forward raw single-rate error at n = 16, with
1.494 s and 384 MB of cumulative allocation. The two runs were taken
at different revisions and times on a shared machine. The additional
coupling in the electric mass can increase solver work.

## Reproduction

Use a Julia environment containing the checkout and MPI. Set HPIC to
that environment. Run each invocation in its own process from this
directory and use an empty temporary directory for the restart files.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
job() {
    julia --startup-file=no --threads=1 --gcthreads=1 -O0 \
        --compiled-modules=existing --heap-size-hint=480M \
        --heap-target-increment=96M --project="$HPIC" "$@"
}
job run.jl wave
job reduced.jl
job run.jl spatial
job run.jl static
job affine.jl slab_moments
job controls.jl geometry
directory=$(mktemp -d)
job controls.jl write "$directory"
job controls.jl read "$directory"
job ../../../test/runtests.jl models/adaptive_maxwell_vacuum
```

The first [batch launches](launch.txt) of the spatial, geometry,
static and affine diagnostics passed each letter of the mode as a
separate argument. Those launches exited with errors before the
intended calculations. Passing the mode as one string fixed the
launcher. The scripts and thresholds were unchanged.

Running `job affine.jl standard` separately should fail at its final
assertion and list the 96 original load mismatches. The original
wave and affine failures remain part of the evidence.

The wave, spatial and static headers record the git revision, which
could change while other work was in progress. Their source digest
identifies the adaptive Julia sources in use including local edits.
The `code` digest covers the unchanged Gauss-wave programs and
contracts. The `wrapper` digest covers this directory's constructor choices.
These results do not establish general interface transmission, more
than two active levels, arbitrary coefficients, hardware execution or
a comparative benefit at matched error.
