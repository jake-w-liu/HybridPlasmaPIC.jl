# Domain-owned periodic operators: CAP-003A/B

Historical record for the revisions and runs identified below. See the
[package tracker](../../docs/OPENCODE_PACKAGE_STATUS.md) for current status.

Design source review: 2026-10-26. HPIC `00f7922`; sibling SpectralOperators
`cc515cf`, version 0.1.2. These identify the initial design baseline. Stages
P–D later landed; the [audit tracker](../../docs/DEEP_DEBUG_TRACKER.md) owns their accepted
revisions and CI. Resource/scaling closure and broader distributed solver families
remain open under the [completeness plan](../../docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md).

The separate [rank-owned periodic vacuum Maxwell source](../../docs/DISTRIBUTED_MAXWELL_IMPLEMENTATION.md)
now composes these operators into synchronized field-only evolution. It retains
the existing operator kernels, exact physical pencils and caller-owned lifecycle.
Runtime/compiler/resources are deferred during the implementation-first pass;
a [matching-layout physical-pencil checkpoint](../../docs/DISTRIBUTED_MAXWELL_CHECKPOINT.md)
is source-implemented. The separate [coupled EM core](../../docs/DISTRIBUTED_EMPIC_IMPLEMENTATION.md)
now supplies all-mobile nonrelativistic CIC/Boris, corrected current and carried
magnetic/velocity phase. [Complete matching-layout EM checkpoint source](../../docs/DISTRIBUTED_EMPIC_CHECKPOINT.md)
now retains actual fields/current/endpoints and phase; runtime/restart acceptance
remains open.

The [static rank-owned Poisson field](../../docs/DISTRIBUTED_POISSON_FIELD.md) also
source-implements the canonical electrostatic mode over these transforms, with
exact represented charge admission and staged publication. Runtime/rank/resource
acceptance remains open. The [distributed ES source](../../docs/DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md)
now adds actual-pencil particle ownership, complete CIC transport, migration and
the canonical leapfrog mover, with explicit represented-grid DC projection and
separate charge ledgers. [Matching-layout ES checkpoint](../../docs/DISTRIBUTED_ELECTROSTATIC_CHECKPOINT.md)
source now retains complete particles, fields and variable-step phase with detached
all-rank restore; restart acceptance is deferred.

## Checked architecture and pre-edit brief

- Mode: implement distributed physical storage and the periodic operator family.
- Requirement: real Float32/Float64 fields on fully periodic 3D pencils; derivative,
  gradient, divergence, curl, Laplacian, solenoidal projection and existing filters
  use owned cells and planned transposes. No full-field gather in these operations.
  Serial FourierGrid remains the numerical and compatibility reference.
- VERIFIED pre-edit source gap: HPIC's Pencil extension exposed transforms and a diagnostic,
  but no distributed field operator. `HybridFields` and existing stepper workspaces
  retain global Array storage; this stage does not imply a distributed stepper.
- Canonical owners: SpectralOperators owns signed modes, odd-derivative Nyquist
  handling, range scaling and mode arithmetic. HPIC's optional Pencil extension
  owns MPI layout, validation agreement and transform transport. Existing physics
  methods and serial storage remain unchanged by this stage.
- Compatibility: retain all current serial signatures, alias rules, operation
  order and range behavior. Add distributed methods to the same imported operator
  functions on a new HPIC-owned grid/workspace type. No type piracy, duplicate
  Fourier physics or mandatory Pencil dependency in either core package.
- Strategy: extract only the existing mode/metadata kernels actually required by
  both backends in SpectralOperators, with serial differential checks. Introduce
  a concrete distributed workspace and orchestration in the HPIC extension.
  A generic grid hierarchy is not needed for this bounded reuse.
- Verification: frozen serial source, independent analytic modes, actual logical
  pencil indices, 1/2/4/8 real ranks and both Julia versions. Include rank-local
  invalid inputs, asymmetrical partitions, finite extreme amplitudes, DC/Nyquist,
  alias behavior, workspace reuse and exact ordinary allocation comparisons.

Checked sources: `SpectralOperators/src/periodic_fourier.jl` constructs
`midx/kfull/kvec/ik` and owns `_fft_safe_magnitude`, `_fft_input_scale`,
`_copy_fft_input!` and output rescaling. `differential_operators.jl` owns the
first-derivative, curl and Laplacian formulas; `divergence_control.jl` owns the
normalized projection; `filters.jl` owns the mode-ratio filter and strict 2/3
cutoff. Source hashes accompany this design in the audit evidence directory.

`PencilArrays/src/global_view.jl` implements global *logical* indices through an
OffsetArray around a PencilArray and accounts for permutation. Its view does not
copy. `PencilFFTs/src/plans.jl` accepts a real precision type as the third argument
of the Pencil constructor. Its forward output may have a different distribution
and physical order from its input. `pencil_input` and `pencil_output` expose those
layouts. Multipliers must therefore consume the output's logical global indices.

## Public storage and lifecycle contract

Implemented entries: `distributed_fourier_grid(n, L; comm=MPI.COMM_WORLD)`
with matching Float32 or Float64 domain lengths, and `distributed_field(grid)`
for a real field on the workspace's physical input layout. Their detailed
[Stage B contract](DISTRIBUTED_DERIVATIVE_PLAN.md) retains the original design history.

Use an out-of-place full-complex FFT first, matching the serial mode convention.
Keep one reusable physical complex input, reusable spectral component buffers and
inverse scratch, plus physical real output scratch needed for complete publication.
Allocate through PencilFFTs/PencilArrays using the actual plan pencils. Use global
logical views for multiplier loops; do not infer permuted indices from raw parent
array dimensions. Replicated per-axis metadata costs O(nx+ny+nz); physical and
spectral fields cost O(owned cells). Measure both, including plan transpose buffers.

One workspace is used by one task at a time. Its communicator is caller-owned;
construction does not finalize MPI or free the caller's communicator. No global
mutable cache. Plans and workspace arrays have the same lifetime. Inputs/outputs
must use the compatible physical pencil and precision; matching local dimensions
alone do not establish ownership compatibility.

The first storage stage has no particle halos. It records owned physical ranges,
spacing, volumes and global coordinates; shape-radius halo exchange belongs to
003C before any local deposition/gather claim. Unsupported empty pencils reject
collectively, as the accepted transform constructor already specifies.

## Canonical numerical contract

1. Extract shared Fourier metadata construction without changing serial formulas:
   signed integer mode, 2π/L scale, finite spacing/wavenumber checks, full Nyquist
   for Laplacian/filter and zero Nyquist for odd derivatives/projection.
2. Reuse the existing first-derivative/curl multiplier kernels on globally indexed
   views. Extract the existing pointwise Laplacian, normalized projection and
   filter kernels once and call them from both serial and distributed owners.
   Keep each operation's arithmetic order; no new independent formula in HPIC.
3. Before each transform family, obtain the maximum finite input magnitude across
   ranks and components. The safety bound uses the **global transform length**,
   not local volume. All ranks use the same scale. Reject any nonzero value lost
   to rescaling on any rank before the next transpose. Use the existing scalar
   scale rule and representability guards.
4. Forward is unnormalized; inverse uses the dependency's normalized `ldiv!`.
   Apply physical rescaling exactly once after inverse. Preserve the serial
   projection's derivative-resolved null modes, including mixed DC/Nyquist modes.
5. Validate complete output/component alias constraints before communication.
   Scalar derivative/Laplacian may alias their input; curl outputs remain distinct
   from inputs and each other. Projection components remain pairwise distinct.
   Snapshot only where the existing valid alias contract requires it.
6. Stage output publication after successful shared validation and numerical work.
   Recoverable rank-local validation failures must give every rank an error before
   another collective. Unsupported MPI transport/process failures remain explicit
   exclusions; do not turn a transport error into an apparently successful result.

A bounded constructor prerequisite adds precision selection to the existing FFT
plan API, includes it in rank agreement, and passes it through to GlobalFFTParams
and PencilFFTPlan. Default Float64 behavior is preserved. Float16/BigFloat and
rank-mismatched precisions reject explicitly. This is a separate tested change.

## Stages and fixed gates

| Stage | Implementation | Acceptance evidence |
| --- | --- | --- |
| P | Collective FFT precision | Default compatibility; Float32/64 transforms and storage; rank mismatch and unsupported types; all family/rank matrices |
| A | Shared metadata and pointwise kernels | Serial complete-state differential, all public regressions, exact allocation comparison, compiler and both-version CI; publish a dependency revision consumed reproducibly by HPIC |
| B | Owned real storage and derivative | Uneven shape/rank ownership, global-coordinate modes, DC/Nyquist, in-place output alias, finite huge constants, one-rank invalid values, independent serial/dense-DFT references |
| C | Gradient/divergence/curl/Laplacian | Same-source kernels; divergence of curl, integration by parts, mixed Nyquist, Laplacian underflow/overflow behavior; output alias and failure publication |
| D | Projection and filters | Idempotence, divergence removal, nullspace retention, scaled k/field projection, strict 2/3 boundary, singletons and mode-ratio filtering |
| E | Resource and integration closure | Reused plans, bounded allocations/storage, full reports, transport inventory, docs/examples and existing six-job CI; no hot-path global gather |

For each stage, freeze source and the full workload matrix before execution. Cover
odd/even unequal axes, all physical directions, process grids 1/2/4/8 and both
precisions on minimum/latest Julia. Use serial equality only where arithmetic and
FFT ordering allow it; scientific error/order bounds are specified before the
run. Independent dense DFT and analytic references prevent circular shared-kernel
validation. Reject wrong local-index, wrong Nyquist, local-only scaling, omitted
inverse normalization, alias overwrite and dropped-rank-error mutants.

Timing is a separate frozen workload gate with parent/control measurements in an
uncontended window. Count global reductions, transposes and maximum rank-local
storage explicitly. A single-machine MPI result does not establish multi-node
scaling or GPU support. The first distributed ES source slice supplies CIC
particle ownership, remote stencils and migration. CAP-003C/D still require broader
hybrid/EM families, collision composition and actual-rank acceptance.
Matching-layout ES and EM checkpoints are source-implemented;
its actual continuation/liveness/compiler/resource acceptance is deferred.
A separate [distributed EM source](../../docs/DISTRIBUTED_EMPIC_IMPLEMENTATION.md) now shares
the transport and canonical current/mover/field expression owners.

## Progress

- [x] Inspect current owners, public signatures and dependency layouts.
- [x] Specify shared numerical ownership and staged integration contract.
- [x] Pin/review precision prerequisite and serial kernel extraction briefs.
- [x] Stage P (precision) landed as `3a9c85d`; stage A (shared kernels) released
  as SpectralOperators 0.1.3; stage B (owned storage and derivative) landed
  after `1b7b8b7`.
- [x] Stages C (gradient/divergence/curl/Laplacian) and D (projection and
  filters) implemented and verified as one slice; see the record below.
- [ ] Stage E (resource and integration closure); push each accepted slice.
- [ ] Integrate local field ownership with 003C and existing solver workspaces.

## Stage B concrete implementation boundary

The first operator slice fixes these public names before code changes:
`distributed_fourier_grid(n, L; comm=MPI.COMM_WORLD)`,
`distributed_field(grid)` and the existing `deriv!`/`deriv` function owners.
The grid factory and field allocator use the existing optional-extension hook
pattern. Derivative dispatch adds the HPIC-owned concrete grid type to the
imported SpectralOperators function; it does not redefine a dependency type.

Grid lengths must be a three-tuple of one common Float32 or Float64 type, with
positive finite values and representable spacing/wavenumbers. Shape conversion
uses the existing checked integer owner. Precision follows the lengths. Agree
all geometry and precision collectively before constructing topology; factor
the existing configuration-agreement transport into one private owner if it
is needed by both factories. Do not copy its serialization/error protocol.
The global transform element count is checked before using it in scaling.

Initially own one physical complex pencil, one spectral complex pencil and one
physical real publication scratch array. Derivatives can multiply the spectrum
in place through the shared safe exact-object alias contract. Stage C adds only
the extra component storage its complete vector operations actually require.
Each field allocator returns a zeroed CPU PencilArray using the exact physical
pencil object owned by the grid. Ordinary Array backing is the first supported
storage; GPU residency and arbitrary array adapters are separate stages.

The derivative validates all arguments collectively, including integer axis,
precision, exact pencil ownership, local axes and disjointness from private
workspace storage. Input and output may alias each other. `Base.dataids` is
implemented by PencilArrays, so storage aliases must be checked through the
actual arrays rather than object identity alone. All ranks must agree the axis.
A mismatched but individually valid axis must fail before the forward transform.

Compute the input magnitude locally during validation, reduce its maximum across
ranks, and call the shared scale rule with the global element count and global
wavenumber gain. Prepare only workspace storage; agree any lost-nonzero scaling
failure before the first transpose. Apply the shared multiplier to global logical
views, agree local multiplier errors before inverse transport, and rescale into
the real publication scratch. Publish public output only after the last required
collective success check. MPI transport/process loss and fatal memory errors keep
the existing explicit exclusions. No new guarantee that an unrepresentable
mathematical output is finite is inferred from the serial implementation.

The bounded gate matrix includes odd/even/asymmetric/thin grids, both precisions,
all axes and 1/2/4/8 ranks; analytic modes plus an independent dense DFT on small
grids; DC and mixed Nyquist; huge finite constants; global-versus-local scaling;
input/output aliasing; one-rank wrong ownership/type/axis/nonfinite values and
workspace aliases; subsequent collective liveness and unchanged rejected output.
Reuse the same grid repeatedly and record reductions, transposes, local storage,
ordinary allocation and complete compiler trees. No field gather is allowed in
production; test-only gathered serial comparisons are explicitly outside the
operator. This stage supplies no particle halo, current deposition, coupled
stepper or checkpoint compatibility claim.

## Stages C/D record (gradient, divergence, curl, Laplacian, projection, filters)

Methods of the existing SpectralOperators functions on `DistributedFourierGrid`:
`gradient!(out::NTuple{3}, f, grid)`, `divergence!(out, v, grid)` (first three
components of a tuple, as in the serial method), `curl!(out::NTuple{3},
A::NTuple{3}, grid)`, `laplacian!(out, f, grid)`, `project_divfree!(B::NTuple{3},
grid)`, `exp_filter!(field, grid; α=36, p=8)` and `dealias_two_thirds!(field,
grid)`. Each follows the stage B contract: one collective validation stage
(types, exact pencil, CPU storage, workspace disjointness, serial alias rules,
finite inputs, multiplier bounds and filter parameters), a communicator-wide
input maximum over all components, the shared scale with the global transform
length and the serial gain (largest axis gain for the gradient, summed gains for
divergence/curl, `_laplacian_gain`, unit gain for projection and filters), an
agreed stage after every local step before the next transpose, and publication
of all outputs only after the last agreement. `exp_filter!` also broadcasts and
agrees the converted `α` and `p`. Numerical work is done only by the
SpectralOperators 0.1.3 kernels on global logical views.

Workspace: the grid now owns three complex spectral buffers and three real
publication buffers (plus the complex physical buffer), allocated once at
construction. The curl transforms `A_y`, `A_z`, forms the x component, then
reuses its buffer for `A_x` and stores the y and z components over modes that
are no longer needed (kernel exact-identity aliasing), so three spectral buffers
suffice. Transform counts (forward/inverse): gradient 1/3, divergence 3/1,
curl 3/3, Laplacian 1/1, projection 3/3, filters 1/1. Operand validation is
allocation-free; this also removes 5.3 KB per warmed `deriv!` call. Remaining
warmed allocation is inside PencilFFTs transforms (about 8 KB each at one and
two ranks) plus 32-byte scalar collectives (at most 320 bytes per operator).

Public methods validate operands of any type, then call numerical cores typed
with the grid's exact field type behind type assertions; rejected argument
types therefore compile no core, and targeted `JET.report_call` analysis of
every new method (concrete and abstract operand types) reports only the
upstream PencilArrays transpose report that `deriv!` also has.

Verification (2026-10-26, Apple M5 shared with other jobs, base `cda63f1`):
`test/test_distributed_operators.jl` (included by `test_distributed_fft.jl`)
checks analytic gradient/divergence/curl/Laplacian modes on odd/even unequal
shapes in both precisions, bitwise equality of unscaled gradient components with
`deriv!`, div(curl)=0, curl(grad)=0, integration by parts and Laplacian =
div(grad) on band-limited data, Nyquist retention (Laplacian) and mixed-Nyquist
odd derivatives, projection of solenoidal/potential/DC/derivative-null modes,
idempotence, divergence removal, scale invariance under extreme domain lengths
and near-overflow amplitudes, the strict 2/3 boundary and independent mode-ratio
filter transfer, serial `FourierGrid` agreement (including singleton axes where
the process grid allows them), huge constants, lost-nonzero rejection,
Laplacian and summed-gain overflow, squared-wavenumber underflow, rank-local
invalid operands (NaN, foreign pencil, precision, workspace alias, serial alias
rules, tuple shape, filter parameters and their cross-rank agreement) with
unchanged outputs and later liveness, and warmed allocation beyond transforms
(at most 1 KB; measured 128–320 bytes). The whole file passes under
`MPI.mpiexec()` at 1/2/4/8 ranks on Julia 1.12.7 and 1.13.2 (CI's environment
recipe); `test_operators.jl`, `test_spectral_extra.jl` and Aqua pass on both, and
JET package counts equal the parent's (29/27 plain, 24/21 with the extension
loaded, Julia 1.12/1.13). The suite is compile-dominated: it adds 0.6–1.5 times
the previous distributed-FFT test work locally, so the eight-rank CI step timeout
is raised to 30 minutes. Timing of the operators themselves is not yet measured
under controlled conditions (stage E).
