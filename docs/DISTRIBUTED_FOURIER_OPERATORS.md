# Distributed periodic Fourier operators

Load `MPI`, `PencilArrays` and `PencilFFTs` with HybridPlasmaPIC, then call
`distributed_fourier_grid(n, L; comm, process_grid=nothing)` collectively with
three positive grid sizes and a three-tuple of positive finite Float32 or
Float64 lengths. Every axis is periodic. Each rank owns the cells of one
physical pencil. `distributed_field(grid)` allocates a zeroed rank-owned field,
and `PencilArrays.global_view(field)` addresses it by global logical cell
indices. Cell `i` on axis `d` sits at `x_i = (i - 1) dx_d` with `dx_d = L_d / n_d`.

## Process grid

Set `process_grid=(p,q)` in `distributed_fourier_grid` or
`distributed_fft_plan` to partition the physical y and z axes into `p` and
`q` parts. The product must equal the communicator size. The same topology
is used during the Fourier transposes, so its dimensions also have to fit
the decomposed axes of the later pencils. Those checks use the output size
on each transformed axis, including real-to-complex shortening.

The default preserves MPI's balanced process grid whenever it fits. If that
layout would leave a pencil empty, the planner looks for a valid factorization
closest to MPI's first process-grid dimension. For example, eight ranks
can use `(2,4)` on a `(2,6,18)` domain where `(4,2)` cannot fit. If no factor
pair keeps every pencil nonempty, construction fails collectively before
creating the Cartesian communicator. An explicit request always uses its
given orientation and must resolve to the same topology on every rank.

Existing model checkpoint readers bind the saved physical index ranges.
Recreate the original topology for a matching-layout restart. Models that
offer `repartition=true` can restore into different pencil bounds.

### Oversubscribed or thin grids

Call `with_active_distributed_fourier_grid` collectively when only a subset
of the parent communicator should participate in a Fourier run. The default
chooses the largest rectangular process grid that fits all native complex
FFT stages, using the ordinary layout preference for that rank count. For
`(2,3,4)` on seven parent ranks, it runs on the first six ranks with process
grid `(2,3)`. Set `process_grid=(p,q)` to select an explicit fitting count and
orientation. Parent ranks are zero-based and active ranks keep their parent
rank numbers in the split communicator.

```julia
local_cells = with_active_distributed_fourier_grid(
    (2, 3, 4), (1.0, 1.0, 1.0); comm = MPI.COMM_WORLD,
) do grid, placement
    grid === nothing && return 0
    rho = distributed_field(grid)
    E = ntuple(_ -> distributed_field(grid), 3)
    distributed_poisson_field!(E, rho, grid)
    return prod(length, placement.owned)
end
```

The callback runs on every parent rank. On inactive ranks `grid`,
`placement.active_rank`, and `placement.active_comm` are `nothing`.
`placement.owned` contains three empty ranges on those ranks. Active ranks
receive the ordinary distributed grid and its native physical ranges. Run
solver and grid collectives in the same order on all active ranks. Any parent
communicator collectives in the callback involve all parent ranks in the
same order. Callback errors that can reach the boundary are reported after
every parent rank arrives there. A rank failure that strands peers inside a
callback collective is outside this recovery contract.

The scope owns the grid, its fields and derived solvers, the active
communicator, and its native Cartesian and transpose communicators. Finish
operations inside the callback and return only independent results, such as
scalars or copied arrays. The split and transpose communicators are released
on exit. Production solvers use the active communicator and its ordinary
checkpoint layout rules. Existing model restrictions on mesh size and
admission still apply. The wrapper makes no global field copies.

### Balance particle occupancy

Call `pencil_rebalance_plan(grid, species)` on all ranks with the completed
rank-local populations. It counts particles by their wrapped lower-cell
anchors for every process grid that fits the complex FFT. It reduces only
per-pencil counts and keeps the current process grid when an alternative
cannot lower peak occupancy.

The returned `process_grid` can construct a destination on the same
communicator. Move the accepted state with `repartition_espic!`,
`repartition_empic!` or `repartition_hybrid!`. The planner measures marker
load. Field compute and communication costs still need separate measurement.

`test/mpi/pencil_rebalance.jl` places markers along single lines of cells, for
which the best process grid is known. It also checks ties and the rejection of a
misplaced marker on every rank.

## Operators

Every operator is collective over the grid communicator. It forward
transforms the scaled input, multiplies the global logical modes, inverse
transforms, and publishes the real part only after every rank succeeds. Apart
from the FFT transposes, only scalar agreement collectives (parameter
broadcast, magnitude maximum, stage status) communicate; no operator gathers a
global field. For signed
mode `m_d` on axis `d`, `k_d = 2π m_d / L_d`, and `k̃_d` is `k_d` with the
even-`n_d` Nyquist mode (`m_d = n_d / 2`) set to zero.

| Call | Multiplier or result |
|---|---|
| `deriv!(out, f, grid, axis)` | `i k̃_axis` |
| `gradient!(out3, f, grid)` | `i k̃_j` into `out3[j]` |
| `divergence!(out, v, grid)` | `Σ_j i k̃_j v̂_j` |
| `curl!(out3, A3, grid)` | `i k̃ × Â` |
| `laplacian!(out, f, grid)` | `-‖k‖²`, Nyquist retained |
| `project_divfree!(B3, grid)` | `(I - k̃ k̃ᵀ / ‖k̃‖²) B̂`; modes with `k̃ = 0` unchanged |
| `exp_filter!(f, grid; α, p)` | `exp(-α max_d (abs(m_d) / (n_d ÷ 2))^(2p))` |
| `dealias_two_thirds!(f, grid)` | keeps modes with `3 abs(m_d) < n_d` on every axis |
| `staggered_shift!(out, f, grid, s)` | `Π_d P_d(m_d)` |
| `staggered_deriv!(out, f, grid, axis, s)` | `i k̃_axis Π_d P_d(m_d)` |

`deriv`, `staggered_shift` and `staggered_deriv` allocate their output with
`distributed_field(grid)`.

## Half-cell shifts

The shift `s` is a three-tuple of integers in `-1:1`. The output is the
band-limited interpolant, or its `axis` derivative, sampled at
`x_i + s_d dx_d / 2`. Because `k_d dx_d / 2 = π m_d / n_d`, the per-axis factor
does not depend on the length:

```text
P_d(m) = 1                     if s_d = 0
P_d(m) = 0                     if s_d ≠ 0, n_d even and m = n_d / 2
P_d(m) = exp(iπ s_d m / n_d)   otherwise
```

The Nyquist rule follows the symmetric real cosine interpolant of the Nyquist
sample, `cos(π(i - 1))`, which is zero at every half-cell point. A user who
expects the sine partner gets a different value there. Consequently a `+1`
then `-1` shift on one axis returns the field minus its Nyquist component along
that axis when `n_d` is even, and the field itself when `n_d` is odd. The
multiplier keeps `M(-m) = conj(M(m))`, so real input gives real output. With
`s = (0, 0, 0)`, `staggered_deriv!` performs exactly the arithmetic of `deriv!`
and `staggered_shift!` is the identity up to transform rounding.

Each call builds one `n_d`-entry complex phase vector per shifted axis,
evaluated in Float64 and rounded once to the grid precision. The grid stores no
extra metadata for shifts. The phases have modulus at most one, so input
scaling uses the same multiplier bound as `deriv!` (unit gain for a shift).

## Operands and rejection

Inputs and outputs must be three-dimensional `PencilArray`s of the grid
precision on the grid's physical pencil with CPU `Array` storage. They must not
alias the grid's private physical, spectral or staging workspaces or its
read-only metadata. Scalar outputs may alias their input. Vector rules are
stated in each docstring.

A local failure is detected on every rank before any output is written. The
failing rank keeps its `ArgumentError` or `DimensionMismatch`, and peers raise
an `ErrorException` naming the operation and stage. The staggered operators
reject:

- a non-integer axis or one outside `1:3`;
- a shift that is not a three-tuple of integers in `-1:1`;
- an operand of the wrong type, precision, storage, pencil or axes;
- an operand that aliases private workspace or metadata;
- a non-finite input value;
- an axis or shift that differs between ranks;
- input whose dynamic range cannot be rescaled without losing a nonzero value.

The workspace belongs to one caller at a time, and the communicator remains
caller-owned. These operators hold no model state and have no checkpoint
schema.

`test/mpi/pencil_fourier.jl` compares every operator with the serial grid, and
the staggered ones with single waves. `test/mpi/distributed_fft.jl` tests the
transforms, `test/mpi/pencil_active_fourier.jl` the grids that leave ranks idle,
and `test/mpi/pencil_poisson.jl` the field of a density.

## Cost and agreement

`benchmark/pencil_operators.jl` times every operator on 64³ cells and compares it with the serial
grid. Its ranks share one machine. In a [run on 1 to 4 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51473243879)
the slowest rank took these times in milliseconds:

| Operator | Serial | 1 rank | 2 ranks | 4 ranks |
|---|---:|---:|---:|---:|
| `deriv!` | 9.3 | 11.4 | 6.3 | 4.6 |
| `gradient!` | 18.8 | 24.8 | 13.8 | 9.9 |
| `divergence!` | 18.4 | 28.0 | 15.0 | 10.5 |
| `curl!` | 28.9 | 38.4 | 20.2 | 14.9 |
| `laplacian!` | 8.5 | 11.6 | 6.4 | 4.4 |
| `project_divfree!` | 32.1 | 38.8 | 21.8 | 15.2 |
| `staggered_shift!` | – | 13.2 | 6.9 | 4.7 |

A call allocates 16 to 49 kB. The grid and its work arrays hold 13 numbers for each owned cell on
any number of ranks, and 8 in the serial grid. No rank therefore keeps a global field. In a
[run on 1 to 8 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51475805083)
the largest difference from the serial result was `1e-15` of the largest value for every operator
and every number of ranks.

## Package gates

Record of P08 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers the periodic pencils, their Fourier operators, the scoped grids with idle ranks and the
routes of particles to the owners of their cells. The solvers built on them belong to P09 and P10,
and runs on several nodes to P11.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | Layout, multipliers, treatment of the shortest wave, half-cell shifts, precision and limits are in this guide. |
| G2 architecture | pass | All distributed models use this grid, its operand checks and one particle route. |
| G3 discriminators | pass | [Seeded faults](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51472053743) change one operation at a time, and the tests noticed 51 of 60. Two of the others now have tests. The rest keep the result, or change the cell count of the heat models or a check of memory that cannot overlap. |
| G4 independent result | pass | `test/mpi/pencil_fourier.jl` compares every operator with the serial grid and with single waves, including the mean and the shortest waves. `test/mpi/pencil_electrostatic.jl` compares a deposited density with its exact sum, and densities and forces of all three shapes, with four-node cubic splines among them, with the serial model. |
| G5 failure | pass | A fault on one rank is reported by all ranks and leaves every output unchanged. The scoped grid frees its communicators after an error too. |
| G6 persistence | not applicable | The operators hold no state. The checkpoints of the models belong to P09. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51498032466) passed at `ebe701de`. |
| G8 backends | pass | The tests run on 4 ranks with square and thin process grids. The comparison above ran on 1, 2, 4 and 8 ranks. |
| G9 resources and review | pass | The table above gives time, allocation and memory for each number of ranks. |
| G10 documentation | pass | This guide, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
