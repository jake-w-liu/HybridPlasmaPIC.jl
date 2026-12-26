# Continuing from earlier checkpoints

The [original compatibility review](DEEP_DEBUG_TRACKER.md#checkpoint-migration-follow-up)
identified six readers. Match the destination model, units, precision,
mesh, particle shapes, species order and physical policies to the saved run.
Use `load_checkpoint!` for a raw file or `load_archive!` for a checksummed
run archive. Rank-owned slabs use `load_mpi_checkpoint!` on a directory.
The schema numbers below belong to the model state inside the file.

| Reader | Earlier state | What changes on restore |
|---|---|---|
| [EMPIC collections](EMPIC_SPECIES_IMPLEMENTATION.md) | Schema 1, generic or planar | A dividing schedule of the same kind writes schema 2. Each mobile species gets stride one and its saved fast interval after a step. Fixed species get zero stride and zero history. Persistent and error-controlled schedules require their own records. |
| [Periodic implicit Yee](IMPLICIT_YEE_EM.md) | Schema 1, 1D nonrelativistic short paths, identity GMRES | A completed step can continue in schema 2. The old and current identity solver tags are accepted for this short-path configuration. The next solve uses the current linear tolerance policy. |
| [Adaptive open Yee](ADAPTIVE_YEE_EMPIC.md) | Schemas 9 and 10 | Plain open and scalar full-face thermal inflow continue in 11 and 12. The old emission history must have no terminal capture on the first flight. |
| [CUDA hybrid](CUDA_HYBRID.md) | Fixed isothermal CIC and TSC, schemas 1 and 2 | The matching ideal solver writes 3 or 4. The saved clock must replay the fixed intervals. The next kick uses the saved and requested half intervals. |
| [Metal hybrid](METAL_HYBRID.md) | Ideal isothermal CIC and TSC, schemas 1 and 2 | Both resistivities must be zero. Fixed destinations write 3 or 4. Variable destinations write 5 or 6 and recover the previous opening time from the fixed clock. |
| [MPI/CUDA electrostatics](CUDA_MPI_ELECTROSTATIC.md) | Schemas 1–4 with implicit uniform ownership | The reader reconstructs each saved cut as `floor((rank+1) * cells / ranks)`. Current writers store explicit cuts. Use `repartition=true` for a new rank count or to keep the target's different cuts. |

## Serial files from earlier writers

[The benchmark](../benchmark/checkpoint_migrations.jl) runs each writer
in its own Julia process. The reader loads both files into independent
destinations and checks each saved value after the transformations above.
It checks the next step against a separate calculation and compares both
continuations. The two EMPIC variants use an exact dyadic transverse
leapfrog recurrence. Implicit Yee uses the coupled midpoint solution for
two mobile species. The open-boundary cases check births, IDs, the first
flight and total charge including the walls.

| Writer commit | Case |
|---|---|
| [`71c07163`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/71c071637c963ff17811a0ebecd8e2d68903715d) | Generic and planar EMPIC with mobile electrons and stationary ions |
| [`18989472`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/18989472281905db75c89cff037a417301407d8a/src/integrators/implicit_yee_em.jl#L120-L147) | Implicit Yee with the original short path and solver tag |
| [`ecf85641`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/ecf85641a14505dfd5d62bac220a77533fa1d239) | Prescribed births with and without a thermal source |

The original adaptive checkout [failed during compilation](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51898319845/job/160455603154)
at its unrelated gyrokinetic inventory declaration.
[Writer preparation](../benchmark/checkpoint_writer.jl) substitutes the
declaration from [`85d5694f`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/85d5694fe1e5e054c9701d20e0edebbfc2bff3d7)
in a temporary source copy and prints the file digests. The adaptive
solver and its checkpoint writer are unchanged. The processes share the
reader's Julia and dependency versions, with Krylov added for the older
sources. This checks migration on the same runtime and platform.

The [two-writer run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51899210783/job/160458467196)
at `ff47d5f0` passed 56 EMPIC and 25 implicit Yee checks with Julia 1.13.5,
FFTW 1.10.0, SpectralOperators 0.1.10 and Krylov 0.10.14 on the writers.
The [six saved files](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51899210783/artifacts/17893177765)
include each raw state and corresponding archive.

The earlier implicit writer stored both a short-path tag and the original
identity solver tag. The previous fixture changed only the path. The
[reader](../src/io/implicit_yee_em_checkpoint.jl) now recognizes the
original pair. [Rejection tests](../test/models/implicit_yee_em.jl)
change the path, solver, tolerance or schema separately and check that a
refused load leaves the destination unchanged.

## Device records and rank changes

The [hybrid test](../test/device/support/hybrid_migrations.jl) reconstructs
the earlier fields of a record from a two-step device run. It checks the
whole state after raw and archive restore, then halves the interval and
compares with uninterrupted evolution. A checksummed archive whose fixed
clock differs by one floating-point increment must fail without changing
the state. These fixtures use the layouts at `93262d55` (CUDA) and
`9ecbe91f` (Metal).

[Three MPI readers](../test/device/support/cuda_slab_restart.jl) exercise
the host stage of the CUDA slab restart. Two saved ranks leave an idle
reader. Five require a partial second round. With three saved ranks only
the cuts change. The test compares every owned field value and every
particle column by ID, including IDs above 2⁵³ and signed zeros. It also
checks winding agreement, the bath ledger and global ID uniqueness.
Second-round checksum, ownership and winding failures must reach all ranks
before a retry. [Supply and photoionization cases](../test/device/support/cuda_slab_sources.jl)
extend this check through schema 20.

This host stage ends before publication to a CUDA device. Hardware
qualification still requires resident restore and evolution, including
changed GPU layouts. The [release gates](OPENCODE_IMPLEMENTATION_HANDOFF.md#p43)
also require a final revision with the full compatibility matrix and
backend results.

## Reproducing the checks

The [benchmark workflow](../.github/workflows/benchmarks.yml) retains the
raw files and archives in its results artifact. Inspect the script job
and its assertion counts because the workflow permits job failures.

```sh
gh workflow run benchmarks.yml --ref main \
  -f baselines='71c07163 18989472 ecf85641' \
  -f scripts='["checkpoint_migrations.jl baseline baseline2 baseline3"]' \
  -f options='-O0'
gh workflow run HybridPlasmaPIC-CI.yml --ref main -f checks=true \
  -f files='["models/implicit_yee_em models/empic_species models/adaptive_yee_empic_restart"]'
gh workflow run devices.yml --ref main -f metal=device/metal_hybrid -f cuda=false
```

The main workflow's two CUDA host jobs include the MPI test. The Metal
workflow uses a virtual Apple device. The CUDA device suite requires a
registered Linux x64 runner with an NVIDIA GPU and the `cuda` label.
