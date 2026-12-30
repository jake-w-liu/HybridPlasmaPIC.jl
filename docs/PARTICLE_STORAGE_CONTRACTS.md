# Particle storage contracts

Particle operations that write arrays check storage before they change
anything. A rejected call raises `ArgumentError` or `DimensionMismatch` (on
MPI, collectively on every rank) and leaves the public particles and outputs unchanged. The alias checks
cover admitted public storage and known wrappers; independently wrapped unsafe
pointers, arbitrary custom storage and fatal resource failure are outside
these contracts. The shared alias and growth predicates live in
`src/particles/particle_set.jl`.

## Gathered push storage

`push_gathered!(ps, E, B, dt; xmid = nothing)` (`src/particles/boris.jl`)
reads per-particle fields and writes positions and velocities.

- `E` and `B` are tuples of one-based, particle-length vectors. Read-only
  field components may share storage with each other or with unchanged
  particle weights or metadata.
- A field that overlaps a written position or velocity is rejected. For
  example, passing `reverse(v[1])` as an electric field would let one particle's
  velocity write change a later particle's field read.

### Midpoint output storage

When `xmid` is supplied it receives `x^n + (dt/2) v^{n+1/2}` and must hold one
writable, one-based vector per spatial dimension. Each vector must be
independent of the particle arrays (including positions), the gathered fields
and the other midpoint vectors. Ranges and other read-only or special-store
wrappers are rejected. `xmid = nothing` writes no midpoint.

CPU and Metal share the `_check_gathered_field_storage` preflight, which
revalidates particle storage in case a component was resized. Rejection comes
before CPU mutation or Metal launch, including zero-step calls.

Tests: `test/particles/boris.jl`; on Metal, `test/device/metal_particles.jl`.

## Moment storage

Moment deposition (`_validate_moment_storage` in `src/coupling/moments.jl`)
checks every buffer before it clears or accumulates anything:

- grid outputs and scratch have the expected dimensions and independent
  writable storage;
- particle scratch has the expected element type, axes and length, and shares
  no storage with grid arrays or any population's inputs (an overlap with a
  weight array would corrupt both the weight and the moment);
- every population and destination is admitted before the first write.

Independent writable views and documented sequential scratch reuse remain
valid. The serial and MPI paths share these checks; the MPI path tells all
ranks about a predictable rejection before deposition and reduction.

Tests: `test/coupling/moments.jl` and, on MPI ranks, `test/mpi/replicated_hybrid.jl`.

## CUDA motion and periodic boxes

`push_uniform!`, `push_gathered!` and `apply_periodic!` accept dense
CUDA DeviceMemory particle sets in D1–3 with Float32 or Float64. Every
vector, including metadata, must be on the current device and context.
Fields for a gathered push and the optional midpoint tuple must use
the same precision. A repeated read-only field or a weight array is
allowed. All writes must be disjoint from other writes and inputs.

The device uses the represented normal charge-to-mass ratio or a true
zero charge. The step must be zero or have magnitude at least twice the
smallest positive normal both before and after conversion to particle
precision. Fields, velocities, drift inputs and outputs must be normal
or zero. A nonzero uniform field component must remain normal after
conversion, including for an empty population. The shared native Boris
range guard rejects unresolved kicks. A fused multiply-add rounds each
midpoint and drift once. CPU exact kick recovery is unavailable on this
path.

For wrapping, each interval must have an exactly representable positive
normal width. Signed coordinates are reduced before translating the
origin. The shifted intervals use an integer number of widths and the
represented remainder, with a final fused translation. An image that
rounds to the high endpoint maps to the low endpoint. Finite coordinates
can span the full precision range, including subnormals.

The first kernel validates every row. A second kernel on the caller's
stream publishes only on success. [Device measurements](../benchmark/measurements/cuda_motion_2026_12_27/README.md)
show a 24-byte status transfer and zero particle copies with both
precisions. Inputs must remain unchanged by other writers during a call.

## CUDA gather and deposition

A [CIC coordinate](../benchmark/measurements/cuda_explicit_cic_2026_12_29/README.md) that rounds a nonzero
reduced displacement to zero is outside the supported range. The
public routines reject it before publishing any output, on either
side of the periodic seam. A representable small weight remains valid.

The public `deposit_scalar!`, `gather_scalar!` and `gather_vector!`
operate on collocated periodic `FourierGrid` metadata and dense
`CuArray` storage with `CUDA.DeviceMemory`. Use the same Float32
or Float64 precision for the grid, particles, scalar values and
fields. D1 through D3 support NGP, CIC, TSC and PCS. The active
device and context must own every array. Calls use the current CUDA
stream and synchronize before returning. An axis can have at most
the largest consecutive integer in grid precision. Counts are
limited to 2³¹−3 for both total nodes and particles.

```julia
# With a device population ions and a compatible host FourierGrid g
deposited = CUDA.CuArray{Float32,2,CUDA.DeviceMemory}(undef, g.n)
deposit_scalar!(deposited, ions, ions.weight, g, PCS())
samples = similar(ions.weight)
gather_scalar!(samples, deposited, ions, g, PCS())
```

Deposit overwrites the grid with the sum of the supplied scalar
values times the stencil weights. Divide by cell volume separately
to obtain a physical density. Gather outputs can replace velocity
arrays. Each must be independent of all field inputs, positions
and other outputs. The deposit output must be independent of all
particle arrays and source values. Repeated read-only fields
are allowed. Independent storage is required even for different
wrappers of the same allocation.

Each finite coordinate is reduced modulo its period before scaling
by cell width. When the exact primary image fits in grid precision,
the kernel uses that image. Adding a short negative remainder to the
period can round the image onto an NGP tie or a spline knot. In that
case the kernel measures the displacement from node `n`, including
the difference `L - n*dx`, and reflects the stencil. A tie still
selects the larger node before periodic wrapping.

The chart and shape use grid precision with one exception. A cubic
outer weight that rounds to zero or to a subnormal in Float32 is
recomputed in Float64. If it needs more range than Float64 supplies,
the call rejects it before publication. On the standalone path a
distance below 2⁻¹⁰⁶ cells in Float32 or 2⁻⁷¹³ cells in Float64 gives
the same rounded spline as zero. Even summing its cubic tails over
2³¹ markers and 64 visits per marker at maximum input magnitude
cannot reach half a storage quantum. The other three weights retain
their usual values.

Both directions form tensor products in Float64 and round the result
to storage precision. Nonfinite contributions and a nonzero product
or result lost to zero reject the call before publication. These
checks apply to the represented coordinates.

The scatter uses Float64 atomic additions. For a node with k nonzero
contributions, the usual order-dependent absolute error bound is
`γ_(k−1) Σ |term|` before the final cast, where `γ_j = j u / (1−j u)`,
u = 2⁻⁵³ and j u < 1, assuming ordinary rounding without overflow
or underflow. Repeated visits on short axes count separately.
Cancellation can make a relative tolerance inappropriate.

Gather uses one candidate per output. Deposit uses a Float64 grid
and, for Float32, one additional Float32 grid. A 24-byte status
record returns to the host before publication. Empty gather returns
after the layout checks. The [device results](../benchmark/measurements/cuda_coupling_2026_12_27/README.md)
cover extremes, adjoint work, rollback, caller streams and transfer
counts.

## Metal gather and deposition

The standalone Float32 operations support NGP, CIC and TSC. They recheck
all particle axes and every input and output dimension before writing.
Gather outputs must be independent of each other, the particle positions
and every input field. Read-only fields may share storage. The deposition
output must be independent of all particle arrays and of the deposited values.

For a nonempty cloud the device checks positions and reduces each coordinate
modulo its period before dividing by the cell width. This avoids overflow
for particles far outside the primary box. All three components of a vector
gather use the same validated coordinates. NGP reduces the binary
significands and counts half cells before subtracting a negative
image from the period. Its UInt32 buffer preserves adjacent indices
on axes wider than 2²⁴. CIC and TSC use Float32 coordinates and keep
a signed seam offset when addition would lose a weight. CIC rejects
a nonzero reduced displacement whose coordinate rounds to zero,
before writing any component of a gather or deposit. Scratch
requires four bytes per particle per axis and a four-byte status word.
The host reads only the status before allowing writes to public outputs.
[Host arithmetic tests](../benchmark/measurements/cuda_waterbag_2026_12_30/midpoint/images/r717host.txt) passed. The new chart still requires
compilation and execution on physical Apple hardware.

The tests in `test/device/metal_particles.jl` cover rejection without writes,
periodic images and the index arithmetic at the Int32 limit.

## Shape stencils: NGP nearest node

NGP deposits and gathers with unit weight. At an exact midpoint
it chooses the larger node index before periodic wrapping. On
a Fourier grid the reference is the represented periodic image
divided by the represented cell width, evaluated exactly for
the nearest-node decision. Rounding the quotient first can
erase which side of the midpoint the particle occupies.

CPU scalar and vector gathers, deposits, moments, and electron-ion
collision assignments share the comparison. [Physical CUDA checks](../benchmark/measurements/cuda_waterbag_2026_12_30/midpoint/README.md)
cover standalone coupling and native Cartesian steppers. New native
NGP records store `ngp = :physical_midpoint` in their configuration.
Older records preserve the previous rounded-quotient policy through
continuation and republication. For already normalized coordinates
`_ngp_node(s)` uses nearest rounding with upward ties. The standalone
Metal path still needs physical midpoint verification.

For CIC, TSC and PCS on CPU Fourier grids, [small negative images](../benchmark/measurements/cuda_waterbag_2026_12_30/midpoint/images/README.md)
retain their signed distance from the seam when adding the period
would erase a spline weight. This distance includes the residual
between the physical period and the stored widths of all cells.

## Collision storage

BGK, Coulomb, elastic neutral and ionization calls check particle axes before
reading velocities or positions. Active velocity updates require independent
writable components. Scratch views can use disjoint slices of one array.
Repeated destinations and views that can overwrite their own indices are
invalid. Ionization checks both species before drawing and validates their
growth separately once it knows the birth count. See `test/particles/collisions.jl`.

## Append and source growth

`append_particles!(dest, src)` in `src/particles/migration.jl` requires
matching charge and mass and consistent source axes. A valid empty
source returns after these checks. For a nonempty source the destination
needs independent, resizable, one-based components and enough capacity.
Distinct populations cannot share backing storage. Self-append is allowed.
The operation preserves the identities of ordinary destination vectors.

Ionization births (`ionize_mcc!` in `src/particles/collisions.jl`) validate
growth for both the electron and ion destinations and reject shared backing
between them before reserving IDs, changing primaries or appending. Calls with
no births keep the no-growth path.

Tests: `test/particles/particle_set.jl`, `test/particles/collisions.jl`.

## Migration

`migrate_particles!` (`src/particles/migration.jl`) and `mpi_migrate_particles!`
(`src/parallel/mpi.jl`) move whole particle records and keep population
identity, q/m and all non-position fields. Migration checks finite coordinates,
storage and species factors, builds the kept, outbound and incoming
replacements in private storage, and publishes only after the full replacement
is accepted. Periodic wrapping never writes through a shared input array.
An outbound dense vector is gathered once. A custom indexed result is
copied before wrapping, since the result may share the input's storage.

**Periodic seams.** A periodic axis owns the half-open interval `[lo, hi)`. A
wrapped remainder that rounds up to `hi` folds to `lo`
(`_periodic_coordinate` in `src/boundaries/periodic.jl`). `apply_periodic!`,
`rank_of_position` and migration therefore agree at seams, including negative
half-ulp and subnormal inputs. Nonperiodic loss follows each boundary's own
policy.

**Rank boundaries.** Each rank owns its stored lower face and excludes its
upper face. Migration uses the same cuts as `rank_bounds`. At a coordinate
where several cuts coincide, the last such lower face owns the coordinate.
The end of the last rank is the supplied box length, even at `floatmax`.

**MPI.** Every rank runs the preflight (position reads, replacement types,
MPI byte counts and displacements) before transport. All ranks accept their
incoming data before any rank publishes, so a predictable local failure is
rejected on every rank and the previous population stays usable. MPI
communication loss is out of scope.
Each source message is decoded from its own slice of the receive buffer.
The [migration comparison](../benchmark/migration_allocations.jl) sends
one eighth or all of 32,768 markers per rank in both precisions. It requires
identical marker records and counts with lower bytes and allocations on
both ranks.

[The two-rank run on Julia 1.13.5](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49454978235/job/152237600391)
passed every comparison with `89657ff2`. Rank zero reported the following
warmed complete-call costs at `65c604df`. Both ranks checked record equality,
the global move count and reductions in both costs.

| Precision | Moved per rank | Bytes before | Bytes after | Allocations before | Allocations after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 | 4,096 | 5,834,136 | 5,374,344 | 4,479 | 376 |
| Float32 | 32,768 | 14,948,976 | 11,274,160 | 33,123 | 348 |
| Float64 | 4,096 | 9,119,208 | 8,429,976 | 4,479 | 376 |
| Float64 | 32,768 | 24,910,528 | 19,400,704 | 33,123 | 348 |

Tests: `test/particles/migration.jl` and, on MPI ranks, `test/mpi/transport.jl`.
