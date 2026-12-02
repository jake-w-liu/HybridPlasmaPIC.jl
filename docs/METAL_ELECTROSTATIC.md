# Resident periodic Metal electrostatic PIC

`metal_electrostatic_stepper` advances periodic electrostatic kinetic
particles on one Apple GPU. It uses Float32, one spatial coordinate,
three velocity components, nodal CIC charge, a matching piecewise-constant
electric face gather, and synchronized velocity Verlet. The model accepts
a nonempty ordered collection of positive, negative or neutral species.
Each population can be empty. A uniform fixed background charge is optional.
The normalized electric permittivity is one.

```julia
using HybridPlasmaPIC
import Metal

N, L, np = 64, 8.0f0, 128
p = ParticleSet{1,Float32}(np; q=-1.0f0, m=1.0f0)
load_lattice!(p, (0.0f0,), (L,), (np,))
fill!(p.weight, L / np)
p.v[1] .= 1.0f-3 .* sinpi.(2.0f0 .* p.x[1] ./ L)

private(a::Vector{T}) where {T} = Metal.MtlArray{T,1,Metal.PrivateStorage}(a)
electrons = ParticleSet{1,Float32}(map(private, p.x), map(private, p.v),
    private(p.weight), private(p.id), private(p.tag), p.q, p.m)
st = metal_electrostatic_stepper((N,), (L,), electrons;
    dt=1.0f-3, background_charge=1.0f0)
init!(st)
step!(st)
budget = metal_electrostatic_host_diagnostics(st)
```

The example selects a small perturbation, with timestep and cell size left
to the caller's accuracy and stability analysis.

## Device field solve and particle motion

Node `i` stores `rho[i]`. Edge `i` stores `Ex[i]` between nodes `i` and `i+1`.
All components use `N` entries with periodic indexing. Each particle adds
the represented charge factor `q*w` divided by `dx` to its two neighboring
nodes with CIC weights. Fixed background and the complete raw charge stay
in the stored node array.

The field satisfies the projected periodic Gauss equation
`(Ex[i]-Ex[i-1])/dx = rho[i]-mean(rho)` in exact arithmetic.
A scaled device reduction computes the raw mean. A padded Blelloch tree
then produces the inclusive primitive of `dx*(rho-mean(rho))`.
The exact tail of this primitive is zero. The native tail is subtracted
linearly across the cells before subtracting the primitive's mean.
This closes the represented primitive at the periodic seam before the
zero-mean electric gauge is applied. Diagnostics measure the remaining
Float32 Gauss and mean errors. The solve removes only the uniform charge
mode and supports the even Nyquist mode.

The tree takes linear work and logarithmically many dispatch levels.
Its reduction and scan workspaces stay resident. All field scalars used
by the solve live on the device. The solver uses no FFT, MPSGraph or
host field solve. Atomic deposition can vary in summation order.

Initialization builds the electric field from the loaded positions
at time zero. Each positive step half-kicks longitudinal velocity
from the old field, drifts and wraps candidate positions, deposits charge
and solves the new electric field, and completes the half kick at those
new positions. The transverse velocities retain their data and storage.
Positions, velocities and fields are synchronized at accepted boundaries.
The original charge, mass and fixed timestep determine the half-kick
coefficient before its single Float32 rounding.

## Seam current and work

The allowed represented physical drift is strictly less than half a cell.
An accepted trajectory crosses at most one checked logical interface.
Both charge snapshots use the same position-to-CIC map as the current
scatter. The periodic wind shifts only the integer cell in the lifted
endpoint. Each local piece from fraction `a` to `b` deposits
`Ix = q*w*(b-a)` to its face. The endpoint impulses cancel at a crossed
node, including the seam. In exact arithmetic on the represented
geometry and shared stored charge amplitude,

```text
rho_new[i] - rho_old[i] + (Ix[i]-Ix[i-1])/dx = 0 .
```

The electrostatic solver constructs the new field from the actual new
charge. The saved impulse measures the compatible longitudinal field
change, which at exact zero mean is `-Ix + mean(Ix)`. The diagnostics
report charge continuity, projected Gauss and projected longitudinal
Ampère residuals using exact reductions of represented states. Both the
raw impulse work and the work of `Ix-mean(Ix)` are retained, using the
average old and new electric field at each edge. They are distinct from
the measured electric and kinetic changes. The model makes no exact
discrete energy-conservation claim.

## Admission, restart and qualification

All physical leaves are ordinary offset-zero private Metal vectors
on the bound task device, with independent storage. Physical values
and supported native intermediate results are normal Float32 or zero.
The ordered population objects, original charge/mass, timestep, fixed
background and grid are bound at construction. Initialization and
restoration can prepare changed particle counts. A true zero timestep
validates the ready state and advances nothing.

Device candidates and private scan/current scratch are prepared on the
current task's Metal queue. A scalar status flag reports unsupported
range, coordinates, or source failures. The queue must finish before
any new particle leaves, fields, prior accepted history or clock are
published. Refetch live arrays after mutation because old arrays may
become scratch. No host field or particle arrays are transferred during
hot evolution. Explicit snapshots, diagnostics and persistence transfer
the stored arrays on request.

`save_checkpoint(path, st)` and `archive_run(path, st; rng_seed=...)` use
distinct schema 1. The payload retains the actual synchronized positions,
velocities, provenance and field arrays, prior accepted fields and
longitudinal velocities, actual last impulse, geometry, fixed policy
and clock. The archive seed supplies provenance. The model owns no RNG.
Restore checks the matching configuration and synchronized history
before allocating and transferring complete candidate arrays. It replays
the deterministic device Gauss scan from the saved charge in scratch and
requires each electric field to match. It publishes the stored fields and
velocities after validation and synchronization.

Real Metal kernel lowering, numerical accuracy, late rollback,
continuation and storage/throughput qualification remain required.
The supported source covers one device, fixed-step periodic D1, CIC,
native-range Float32 and nonrelativistic electrostatics.
