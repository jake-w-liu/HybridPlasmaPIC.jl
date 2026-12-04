# Resident Metal isothermal hybrid

`metal_hybrid_stepper` advances a periodic Float32 D1/3V ion population with
massless isothermal electrons on one Apple Metal device. The density, ion
moments, particle positions and velocities, magnetic RK4, and carried electric
field stay in private device storage. Apple GPU kernel lowering, numerical
acceptance, rollback, and resource measurements remain open.

## Construct and advance

```julia
using HybridPlasmaPIC
import Metal

N, L = 64, Float32(2π)
host = ParticleSet{1,Float32}(4N; q=1.0f0, m=1.0f0)
load_lattice!(host, (0.0f0,), (L,), (4N,))
fill!(host.weight, L / length(host.weight))
device(a::Vector{T}) where {T} = Metal.MtlArray{T,1,Metal.PrivateStorage}(a)
ions = ParticleSet{1,Float32}(
    map(device, host.x), map(device, host.v), device(host.weight),
    device(host.id), device(host.tag), host.q, host.m,
)
model = HybridModel(IsothermalElectrons(0.1f0); nfloor=1f-8)
B = (ones(Float32, N), zeros(Float32, N), zeros(Float32, N))
state = metal_hybrid_stepper((N,), (L,), model, ions; dt=1f-4, NB=2, B=B)
step!(state)
s = metal_hybrid_host_snapshot(state)
d = metal_hybrid_host_diagnostics(state)
```

The constructor initializes a ready state. A nonempty ordered population
vector also works. Each population has positive finite q and m, Float32
position, velocity and weight vectors, and UInt64 IDs and UInt32 tags.
Empty rows may be supplied with independent storage if the remaining ions
keep the entire density above its floor. Particle leaves must have offset
zero and reside on the same active task device without overlap. `B` accepts
three ordinary host or private device Float32 vectors and is copied into
solver ownership. The axial component must be constant. Omission gives
zero seed fields. Grid counts are powers of two between 2 and 2²³.

The fixed ion step and positive magnetic subcycle count must resolve the
physical problem. A zero-duration step checks the completed boundary.
Call `init!(state)` to reset the clock and interpret reloaded particle
velocities as physical integer-time values. Successful steps exchange
position, velocity and field storage with scratch. Fetch those leaves again
from the solver or the bound populations after advancing. Weight, ID and
tag storage persists through a normal step. Restore may replace all
particle leaves, including their counts. Explicit snapshots own detached
ordinary host arrays.

## Equations and phase

The normalized closure is

```text
n = Σ_s q_s n_s
u_i = (Σ_s q_s n_s u_s) / n
p_e = T_e n
J = curl(B)
E = -u_i × B + (J × B)/n - grad(p_e)/n
∂t B = -curl(E)
```

The solver admits finite nonnegative Te and requires exact zero η, ηH,
and de². The default `shape=CIC()` and optional `shape=TSC()` use the
same periodic nodal weights to gather E and B and to scatter each
population's number and momentum before scaling by its charge and cell
width. TSC uses the quadratic weights and chart selection shared with
Metal electrostatics. Half-node ties choose the next chart, where the
two active weights agree with the previous chart's limit. Ion leapfrog
starts with the canonical Euler back-prime. Every step then uses
Boris rotation, a periodic drift, frozen midpoint moments for all RK4
subcycles, and an endpoint Euler predictor for the carried electric
field. Stored ion velocity stays at nominal time `t - dt/2` after a
positive step. The predictor belongs to the moment evaluation only.

The derivative uses the represented SpectralOperators first-derivative
mode table, which has zero DC and Nyquist symbols. In-place Metal radix-2
butterflies perform forward and normalized inverse transforms. Complex
packing carries the two transverse derivatives in one transform pair.
The curl changes both transverse polarizations and keeps the axial
magnetic field unchanged.

Device arithmetic admits finite normal Float32 values and zero and
rejects unresolved intermediate overflow or underflow in the checked
kernel operations. One drift displacement must have magnitude less than
the domain length. Atomic deposition can differ at the rounding level
from sequential accumulation. The solver checks the density before
quotients and never clips it to the configured floor. A failed candidate
leaves accepted physical fields, particles and clock untouched, with
scratch available for a retry after the underlying reason is addressed.
The complete-call device execution and energy accuracy still require
measurement.

## Checkpoints

```julia
save_checkpoint("metal-hybrid.chk", state)
archive_run("metal-hybrid.run", state; rng_seed=0)
load_checkpoint!(state, "metal-hybrid.chk")
load_archive!(state, "metal-hybrid.run")
```

`:metal_hybrid_d1` uses schema 1 for CIC and schema 2 for TSC. Both
bind grid, stepping, closure, particle shape and original population
factors and store the sixteen carried field and moment arrays,
ordered particles and time phase. Save and diagnostics synchronize
and transfer all physical values explicitly. During restore the active
device reconstructs the force from the stored moments and compares its
derived field rows before committing. It uses the saved particle velocity
phase and charge moments verbatim. Cross-runtime or cross-device restore
requires those represented derived rows to agree.

Qualification requires an Apple GPU on minimum and latest Julia, an
independent derivative and Hall-wave reference, two transverse
polarizations with nonuniform pressure, mixed and empty species rows,
first and carried steps, subcycling, device rollback after failure, and
changed-count raw and archive continuation. Complete-step device
allocation and transfer budgets remain unmeasured.
