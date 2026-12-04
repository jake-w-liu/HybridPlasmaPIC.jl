# Resident periodic Metal electrostatic PIC

`metal_electrostatic_stepper` advances periodic electrostatic kinetic
particles on one Apple GPU. It uses Float32, one spatial coordinate,
three velocity components, nodal CIC or TSC charge, a matched electric face
gather, and synchronized velocity Verlet. The model accepts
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
    dt=1.0f-3, background_charge=1.0f0, shape=TSC())
init!(st)
step!(st)
budget = metal_electrostatic_host_diagnostics(st)
```

The example selects a small perturbation, with timestep and cell size left
to the caller's accuracy and stability analysis.

## Device field solve and particle motion

Node `i` stores `rho[i]`. Edge `i` stores `Ex[i]` between nodes `i` and `i+1`.
All components use `N` entries with periodic indexing. Each particle
scatters the represented charge factor `q*w` divided by `dx`. The default
`shape=CIC()` uses two neighboring nodes and the matched top-hat face
gather. `shape=TSC()` uses three quadratic nodal weights and linear face
weights. Fixed background and the complete raw charge stay in the stored
node array.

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

The represented physical drift is strictly less than half a cell.
Both charge snapshots and the current use the same position-to-cell map.
The periodic wind shifts the closing integer label by `N` before
the path is integrated. CIC splits at one crossed nodal interface and a
local piece from fraction `a` to `b` contributes `q*w*(b-a)` to its face.

For TSC, write the logical position as `s = c + δ`, where the nearest
node `c` defines a chart with `-1/2 ≤ δ < 1/2`. The face weights are
`1/2-δ` at face `c-1` and `1/2+δ` at face `c`. An exact chart tie
selects the next chart, with the same nonzero charge and face weights
from either side. For a local piece from `a` to `b`, the impulse on each
face is the represented charge times `(b-a)*(F(a)+F(b))/2`, where `F`
is that face's linear weight. This is the integral of the face hat. It
uses endpoint values rather than subtracting two separately rounded
quadratic primitives. A flight can cross at most one chart boundary.
Across adjacent charts the represented logical displacement must be
strictly less than one cell and have the sign of the physical drift.
A same-chart nonzero path also checks that sign. A represented zero path
contributes zero. Repeated wrapped nodes or faces on a two-node grid
receive all their contributions.

For a nodal shape `S_i` and face weight `F_i` in logical coordinates,
`dS_i/ds = F_(i-1) - F_i`. The face weights sum to one, giving
`sum(Ix) = q*w*(s_lifted_new - s_old)`. In exact arithmetic on the
represented geometry and shared charge amplitude,

```text
rho_new[i] - rho_old[i] + (Ix[i]-Ix[i-1])/dx = 0 .
```

The device materializes the integrals and deposits in checked Float32.
The represented array identities carry arithmetic and atomic summation
rounding.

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
schema 1 for CIC and schema 2 for TSC. The payload requires a destination
with its bound shape and retains the actual synchronized positions,
velocities, provenance and field arrays, prior accepted fields and
longitudinal velocities, actual last impulse, geometry, fixed policy
and clock. The archive seed supplies provenance. The model owns no RNG.
Restore checks the matching configuration and synchronized history
before allocating and transferring complete candidate arrays. It replays
the deterministic device Gauss scan from the saved charge in scratch and
requires each electric field to match. It publishes the stored fields and
velocities after validation and synchronization.

Real Metal qualification remains required for kernel lowering, independent
charge and current references, both seam signs, chart ties, a zero path,
two-node aliasing, late rollback, shape-matched continuation and
storage/throughput. The source covers one device, fixed-step periodic D1,
CIC and TSC, native-range Float32 and nonrelativistic electrostatics.
