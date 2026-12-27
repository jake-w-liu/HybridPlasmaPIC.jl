# Resident CUDA adaptive Maxwell

`cuda_adaptive_maxwell_multirate` advances synchronized electric edge integrals
and magnetic face fluxes on an [adaptive Yee topology](ADAPTIVE_YEE_TOPOLOGY.md).
It supports Float64 in three dimensions on one NVIDIA device, with periodic or
homogeneous PEC axes. The reference medium uses `ε₀=1` and `μ₀=1/c²`.
The optional relative material profiles accept the scalar and Cartesian
diagonal forms of [adaptive vacuum Maxwell](ADAPTIVE_MAXWELL_VACUUM.md).

```julia
using HybridPlasmaPIC
import CUDA

mesh = CartesianAMRHierarchy(
    (4, 4, 4), (1.0, 1.0, 1.0), ((0, (2, 2, 2)),); periodic=(true, false, true),
)
topology = AdaptiveYeeTopology(mesh)
state = cuda_adaptive_maxwell_multirate(topology; dt=1e-3, solve_rtol=1e-12)
init!(state, zeros(length(topology.edges)), zeros(length(topology.faces)))
step_maxwell!(state)
report = adaptive_maxwell_diagnostics(state)
```

The constructor starts with zero fields. `init!` accepts ordinary Float64
host or same-device DeviceMemory vectors, and resets the run on the active
hierarchy. Constrained electric edges and magnetic faces must be zero.
The configured macro interval stays fixed. The finest interval must
be exactly represented, and the finest and local kick intervals satisfy
their conservative CFL bounds, including assembled coefficient rounding.

## Level kicks and constitutive solve

Each occupied refinement level contributes its magnetic Hodge action at the
dyadic cadence of that level. Its device kernels visit just the supported
magnetic faces and incident free electric edges. The magnetic dual pairs
with the original adaptive adjoint curl. A whole-hierarchy Faraday drift
runs at each finest interval. It first solves the restricted electric Hodge
system for the edge cochain. Diagonal restricted systems use a direct device
solve. Other systems use diagonally preconditioned conjugate gradients on
resident vectors. The stored solution must satisfy the recomputed original
free rows within `solve_rtol * maximum(abs, D_free)`. Exceeding
`max_iterations` or failing the residual gate rejects the macro.

The physical field energy is computed from the represented device Hodge
matrices. `last_work` reports opening and closing energy, the maximum relative
constitutive residual, total PCG iterations and the largest bulk electric
and cell magnetic Gauss changes of that macro. The accepted Gauss envelope
accounts for cadence, cochain magnitudes, incidence row widths and the electric
solve tolerance. The signed `evolution_work` is the difference of measured
physical energies. It includes time splitting and arithmetic effects.
`mesh_work` accounts separately for represented energy changes at regrids.
The work ledger sums those signed differences exactly as dyadic rationals.

Normal macro stepping leaves all fields and sparse rows on the device.
Krylov and work reductions return scalars to the host. Request
`adaptive_maxwell_diagnostics(state; cochains=true)` to download detached
fields, Gauss cochains, PEC charge and periodic pairings.

## Remeshing and restart

`regrid!(state, mesh)` transfers the accepted fields at a completed macro
boundary, preserving the base domain and original constitutive regions.
This explicit operation downloads the two cochains, applies the existing
canonical Whitney/RT transfer and curl-free Gauss correction on the host,
and uploads the result into a new resident hierarchy. The new local
schedule starts at the same physical time and macro and finest counts.
The previous work record clears and a separate remesh record supplies the
canonical transfer energies and represented device energies. Failure leaves
the old hierarchy active.

Use `save_checkpoint` / `load_checkpoint!` or `archive_run` /
`load_archive!` for restart and `cuda_adaptive_maxwell_snapshot` for a
detached host record. Restore binds the originating hierarchy, medium,
macro interval and constitutive solve policy. It reconstructs the retiming
calendar and replays the latest remesh and active macro before publishing
the synchronized fields. Replay checks the represented endpoints and work
on the destination device.

The stored origin also fixes the [geometry convention](ADAPTIVE_YEE_TOPOLOGY.md#geometry-and-restart).
When continuing an origin without a `geometry_policy` key, pass
`AdaptiveYeeTopology(mesh; legacy_numbering=true)` to the CUDA constructor.

CUDA prescribed currents, adaptive Hall and particles, device-side
remesh transfer, Float32, multiple devices and MPI are outside this solver's
scope. Wave transmission, combined split resonances, and device scaling at
matched error require numerical qualification.
