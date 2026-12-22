# Rank-owned periodic vacuum Maxwell

`distributed_maxwell_vacuum(grid; c=1)` evolves source-free Maxwell fields on
periodic 3D PencilFFTs physical pencils (CPU, Float32 or Float64). Load MPI,
PencilArrays and PencilFFTs with HybridPlasmaPIC to enable the extension. The
particle models built on the same grid are the
[electrostatic](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md),
[EMPIC](DISTRIBUTED_EMPIC_IMPLEMENTATION.md) and
[hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md) guides.

MPI tests: `test/test_distributed_models_core.jl` (vacuum lifecycle) and
`test/test_distributed_maxwell_repartition.jl` (changed-layout restore).
Grid operator tests are `test/test_distributed_derivative.jl`,
`test/test_distributed_operators.jl` and
`test/test_distributed_inverse_headroom.jl` (included by
`test/test_distributed_fft_core.jl`) and `test/test_distributed_staggered.jl`.

## Distributed Fourier grid

`distributed_fourier_grid(n, L; comm=MPI.COMM_WORLD, process_grid=nothing)` is the shared workspace
for every pencil model. `L` is a three-tuple of one Float32 or Float64 type and
selects the field precision; geometry is agreed collectively. Each rank owns
one physical pencil, and `distributed_field(grid)` returns a zeroed real field
on it. `PencilArrays.global_view(field)` addresses owned cells by global
logical index without copying.

`process_grid=(p,q)` selects the number of partitions along the physical y
and z axes. All ranks provide the same selection. Each dimension must
keep every transpose layout nonempty.

The grid supplies collective `deriv!`, `gradient!`, `divergence!`, `curl!`,
`laplacian!`, `project_divfree!`, `exp_filter!`, `dealias_two_thirds!`,
`staggered_shift!` and `staggered_deriv!`; their multipliers, operand rules
and rejections are in the
[Fourier operator guide](DISTRIBUTED_FOURIER_OPERATORS.md). Implementation
facts that matter for cost and correctness:

- Input scaling uses the maximum magnitude over all ranks and components and
  the global transform length. Every rank agrees on any local error before
  the next transpose, and outputs publish only after the last agreement. No
  operator gathers a field.
- Forward/inverse transforms per call: derivative, Laplacian, filters and
  staggered operators 1/1; gradient 1/3; divergence 3/1; curl and projection
  3/3.
- Scalar derivative and Laplacian outputs may alias their input. Gradient,
  curl and projection components must be pairwise distinct, and curl outputs
  may not alias its inputs. No operand may overlap the grid's workspaces or
  metadata (`Base.mightalias`).
- Each rank holds one complex physical, three complex spectral and three real
  staging arrays: `sizeof(T)*(5*local_physical_cells + 6*local_spectral_cells)`
  bytes, plus `O(nx+ny+nz)` replicated axis metadata. PencilFFTs transpose
  buffers are extra.
- The communicator is caller-owned and never freed. The grid serves one
  caller at a time and its metadata are read-only.

## Fields and collective lifecycle

`distributed_maxwell_vacuum` allocates zeroed `fields.E` and `fields.B`, each
a three-tuple of owned real PencilArrays; fill them through `global_view`.
`c` converts once to grid precision and must be finite, positive and equal on
every rank. Time and step start at zero.

`step_maxwell!(model, dt)` is collective. The converted `dt` must be positive,
equal on every rank and strictly below `maxwell_cfl(model)`. Nearest rounding
and gradual underflow are required. All three curls write private
fields; the six physical arrays and the clock are committed only after the
last collective success, so a recoverable failure leaves the state unchanged
on every rank.

## Live repartition

Call `repartition_maxwell!(destination, source)` collectively to copy a live
state onto a different physical pencil layout. Construct the destination
with the same global grid, precision and wave speed, using the desired
`process_grid`. Both communicators must contain the same processes in the
same rank order. Duplication with `MPI.Comm_dup` preserves that order.

The six fields move by global logical index through typed MPI exchanges.
Each rank uses one field's worth of send and receive storage and reuses it
for each component. Only its peer intersections are packed. The source
stays usable and the destination retains its plan, arrays and clock
references. Its field values, time and step publish together after all
ranks have received their cells. An invalid source rejects the collective
operation, and so does a model that is both source and destination.

The transfer preserves stored field values, including signed zero. Future
steps depend on the FFT layout's roundoff. Use the
[changed-layout checkpoint](#checkpoint-and-restart) to restart with a
different rank count. [The live transfer passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50450720383)
between process grids at 2, 4 and 8 ranks.

## Synchronized spectral map

With `h` and `c` the converted scalars, one step is the kick-drift-kick map

```text
Bhalf = round_T(Bold - (h/2) curl(Eold))
Enew  = round_T(Eold + h c² curl(Bhalf))
Bnew  = round_T(Bhalf - (h/2) curl(Enew))
```

Each affine row keeps the exact scalar coefficients and rounds once. This is
its own spectral map, not bit-identical to the serial EMPIC or Yee solvers.
A curl that leaves the representable range rejects the step. There is no
Gauss projection: an initial divergence residual stays.

`maxwell_cfl(model)` is `2/(c*sqrt(Σ gain_d²))` rounded down, where `gain_d`
is the largest derivative-resolved (odd-Nyquist-zeroed) wavenumber on axis
`d`. Equality is rejected, and a grid with no resolved derivative returns
`Inf`. The bound covers constant steps only; it differs from the Yee bound and
says nothing about accuracy.

## Diagnostics and cost

`em_field_energy(model)` returns `Σ(E² + c²B²) prod(dx)/2` as an exact
rank sum rounded once (`Inf` if unrepresentable). No field is gathered.
`distributed_maxwell_diagnostics(model)` adds time, step and the global
maximum `|div E|` and `|div B|`; it does not modify the fields.

The model owns six physical and nine private real arrays on owned cells. One
step makes three curls: nine forward and nine inverse transforms. Timing,
scaling and allocation have not been measured.

## Checkpoint and restart

`save_mpi_checkpoint(dir, model)` and
`load_mpi_checkpoint!(model, dir; repartition=false)` are collective; every
rank passes the same directory.

**Format.** A checksummed envelope `pencil_maxwell_manifest.ser` holds a
schema-2 manifest: discretization policies, precision, global `n`, `L`, `dx`,
`c`, rank count, the cells of every rank, time and step, the generation name
(prefix `_pencil_maxwell_`), ordered rank filenames and each file's SHA-256.
Each rank file repeats the configuration and the clock and adds its rank, owned
logical ranges, memory permutation, parent array dimensions and the six field
arrays. Plans, communicators and scratch are not stored, and no RNG is
involved. Files use trusted Julia `Serialization`; digests detect corruption
but do not authenticate input. Schema 1, which did not record the cells of the
ranks, is not read.

**Save.** Each rank writes and hashes its own file in a new generation; rank
zero then publishes the manifest atomically. A failure before publication
keeps the previous manifest and removes only the new generation's files. A
failure while cleaning the superseded generation is reported after the new
checkpoint is already usable. No global field is assembled.

**Restore.** The default requires the same rank layout.
All files, digests, shapes and values are validated on every rank before any
field or clock is overwritten; a recoverable failure leaves the model
unchanged.

**Changed layout.** With `repartition=true`, precision, global grid, `c` and
policies must match; rank count and ownership may differ. The saved boxes
must form an exact Cartesian cover of the mesh. Each destination rank reads
only the files that intersect its pencil, so no field values cross MPI and no
rank builds a global field. Filesystem traffic is about `2mB` bytes for a
file of size `B` read by `m` destinations. Restored fields and time/step are
bit-exact; later evolution on the new FFT layout agrees numerically, not
bitwise. Save to a new directory after restoring on a new layout.

The checkpoint directory needs a shared filesystem and exclusive access during
save and load. There is no power-loss durability guarantee.

## Scope

Not supported: Gauss projection, nonperiodic or mixed boundaries, sources and
GPUs. Multi-node performance is unmeasured.
