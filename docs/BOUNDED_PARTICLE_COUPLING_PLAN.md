# Closed Yee particle charge, current and path work

This guide covers particle coupling on a closed one-dimensional PEC Yee grid
`[0, L]` (CPU, Float32/Float64):

- static operators: `YeeChargeWorkspace`, `yee_particle_charge!`,
  `yee_longitudinal_impulse!`, `yee_longitudinal_voltage`, and the optional
  finite-width `YeeTriangularCloud` with `yee_longitudinal_field`;
- `YeeLongitudinalPIC`, an event-free longitudinal electrostatic model;
- `YeeElectromagneticPIC`, an event-free 1D3V electromagnetic model, whose wall,
  capture, inflow and damping options are described in
  [particle boundaries in bounded Yee electromagnetics](YEE_TERMINAL_CAPTURE.md).

Longitudinal reflection and capture are separate models:
[`YeeImpactLongitudinalPIC`](YEE_IMPACT_LONGITUDINAL.md) and
[`YeeAbsorbingLongitudinalPIC`](YEE_ABSORBING_LONGITUDINAL.md). The field solver
is described in [Bounded Yee Maxwell fields](BOUNDED_MAXWELL_IMPLEMENTATION.md).

## Charge and longitudinal impulse

```julia
workspace = YeeChargeWorkspace(grid)
charge = zeros(eltype(particles.weight), grid.n[1] + 1)
impulse = zeros(eltype(charge), grid.n[1])
yee_particle_charge!(charge, particles, grid, workspace)
yee_longitudinal_impulse!(impulse, particles, xold, xnew, grid, workspace)
```

For N cells, nodal charge uses CIC hats at the exact stored-input coordinate
`s = N*x/L`, including both wall nodes. It is extensive charge (no division by
dx). The impulse integrates the oriented path overlap of the same hats between
caller-supplied endpoints, scaled by species charge and particle weight; it has
N entries and needs no extra dt or dx factor. In exact arithmetic

```
Qnew − Qold + [I[1], diff(I)..., −I[end]] = 0.
```

Independently rounded charge and impulse satisfy this to a normwise residual,
not bitwise.

**Inputs.** One `ParticleSet`, a tuple, or a one-based vector of species;
strided views are accepted. Charges and weights must be finite, weights
nonnegative, endpoints in `[0, L]`. Mass, velocity and provenance are not used.
Outputs are ordinary vectors of grid precision. Outputs and the workspace must
not alias each other or any input; one workspace serves one call at a time.

**Arithmetic.** All inputs are checked before scratch writes. The default
point/CIC native accumulation has error at most `gamma*S` per entry, where
`gamma = (P+10)u/(1−(P+10)u)`, `u = 2^-53`, P is the particle count and S the
sum of absolute contributions; final conversion adds
`eps(T)/2*(|exact| + gamma*S)` plus half a subnormal quantum. If hardware
rounding is not nearest, subnormals are flushed, or the range checks fail, the
same kernel replays exact rational operands and rounds nearest-even. An entry
that rounds to a nonfinite value raises `ArgumentError` before output is
written.

**Cost.** The workspace holds `(8+sizeof(T))*(N+1)` bytes of payload. Charge is
O(N+P); impulse is O(N+P+crossed cells), at worst O(N+P·N).

## Longitudinal path voltage

`yee_longitudinal_voltage(Ex, xold, xnew, g)` returns
`V = dx*sum(Ex[e]*C[e])`, where `C[e]` is the oriented cell overlap used by the
impulse. Its exact contraction identity is

```
sum(q*weight*V) = dx*sum(Ex[e]*I[e]),
```

so with the temporal mean `(Eold+Enew)/2` it is the particle side of the field
source work. Each rounded quantity has its own error; no bitwise equality
between separately rounded APIs is promised.

The work metric uses stored `dx` while geometry uses exact `N*x/L`. A constant
field therefore gives `V = (N*dx/L)*Ex*(xnew−xold)`, and the factor `N*dx/L`
differs from one when stored `L/N` is rounded. Longitudinal DC is included; no
voltage condition or free plate charge is imposed.

`Ex` must be a CPU strided vector of grid precision with N finite entries;
endpoints have the same precision and lie in `[0, L]`. The result uses exact
stored operands and rounds once, nearest-even, independent of hardware modes.
A nonfinite result raises `ArgumentError`. A zero path returns zero and does not
define a stationary force. Cost is O(N) validation plus O(crossed cells)
rational operations.

## Optional physical-width triangular cloud

```julia
cloud = YeeTriangularCloud(0.05) # physical half-width, held fixed under refinement
yee_particle_charge!(charge, particles, grid, workspace; shape=cloud)
yee_longitudinal_impulse!(impulse, particles, xold, xnew, grid, workspace; shape=cloud)
voltage = yee_longitudinal_voltage(Ex, xold[1], xnew[1], grid; shape=cloud)
stationary = yee_longitudinal_field(Ex, xold[1], grid; shape=cloud)
```

The scalar calls take one coordinate; the impulse takes one endpoint vector per
population. The half-width keeps its own Float32/Float64 precision.
`yee_longitudinal_field` requires an explicit cloud and returns a field, not an
acceleration. Point/CIC remains the default.

The density is `S_a(t) = max(a−|t|, 0)/a²`, convolved with the closed CIC hats.
The end hats extend constantly outside their walls, so cloud tails outside
`[0, L]` remain **particle-bound endpoint support** — not absorbed particles,
free plate charge or injection. All centers in `[0, L]`, overlapping clouds and
mesh nodes are admitted. This static convention defines no wall reflection or
absorption.

With exact `h = L/N`, `P_a` the density's cumulative and `R_a' = P_a`:

```
A_e(x) = (R_a(x−e*h) − R_a(x−(e+1)*h))/h
g_e(x) = A'_e(x) = ∫_cell_e S_a(r−x) dr / h
C(x)   = [1−A_0, A_0−A_1, ..., A_last]
I_e    = sum(q*w*(A_e(xnew) − A_e(xold)))
V      = dx*sum(Ex*(A(xnew) − A(xold)))
G_E(x) = dx*sum(Ex*g(x))
```

`C` is nonnegative and sums to one; continuity and work contraction follow from
the same cumulative differences. `g` is C¹ through mesh nodes, so the
stationary field is continuous there. At a zero-field rest state the linear
coupling matrix `K_ef = dx*sum(q²*w*g_e*g_f/m)` is symmetric positive
semidefinite.

Interior DC response is `eta = N*dx/L`. Near a wall it is
`eta*Ex*∫_0^L S_a(r−x) dr`, which is half the interior value at either wall
when `a ≤ L`. For `Ex = r` the continuum cloud force at the left wall is `a/6`
(`a ≤ L`) or `L²/(2a) − L³/(3a²)` (`a > L`). Hold `a` fixed under refinement:
the cell-average force error is O(h²) with an a-dependent constant, and
`a = O(h)` does not give point-force convergence.

Cloud arithmetic evaluates exact rational polynomials and rounds each entry
once; the point/CIC native bound does not apply. With k_p supported edges per
particle, charge and impulse cost O(N + Σk_p), at worst O(N+P·N).

Other models that accept `YeeTriangularCloud` (compatible-periodic implicit
Yee, adaptive composite electrostatics) document their own periodization.

## Event-free longitudinal coupled source candidate

`YeeLongitudinalPIC` is a synchronized longitudinal electrostatic cloud model.

```julia
g = YeeGrid((32,), (1.0,))
particles = ParticleSet{1,Float64}(1; q=-1, m=1)
particles.x[1] .= 0.5
particles.weight .= 0.1
state = YeeLongitudinalPIC(g; shape=YeeTriangularCloud(0.1),
    background_charge=0.1, left_plate_charge=0.02)
init!(state, particles)
step!(state, particles, 0.001)
diagnostics = yee_longitudinal_diagnostics(state, particles)
save_checkpoint("longitudinal.bin", state, particles)
```

**Particles.** One `ParticleSet` or an ordered one-based vector, including
empty populations; all populations move. Charges are finite, masses positive,
weights finite and nonnegative (zero-weight tracers move without contributing).
Centers must lie strictly inside `(0, L)`; cloud tails may overlap the walls.
Transverse velocities, transverse E and all B must be stored zero. Storage must
be writable host memory: `Base.Experimental.Const` and `AtomicMemory` ancestry
are rejected. Initialization, stepping and restart require nearest rounding and
gradual underflow.

**Initialization.** The cloud must be given explicitly. Background density
`b` and left free-plate charge `sigma` keep their original precision. With exact
`h = L/N`, each field entry is evaluated exactly and rounded once:

```
E_e = sigma + b*(e+1/2)*h + sum(q*w*(1 − A_e(x)))
right_free_plate = −sigma − b*L − sum(q*w)
```

`right_plate_charge[]` holds the right plate exactly as `Rational{BigInt}`. No
DC removal, voltage condition or Gauss projection is applied. `init!` resets
the clock and diagnostics and binds particle objects, identities, q/m, weights,
IDs and tags; changing those requires re-initialization.

**Step.** Kick–drift–kick with the canonical cloud impulse:

```
u    = v + (dt/2)*(q/m)*G(E, x)
y    = x + dt*u
I    = sum(q*w*(A(y) − A(x)))
Enew = E − I
vnew = u + (dt/2)*(q/m)*G(Enew, y)
```

Each kick evaluates the gather, q/m and dt/2 exactly through the Boris
expression and rounds only the final velocity (nearest-even). The first
successful step fixes dt. Before staging, two strict guards are checked in
exact arithmetic:

```
dt²*stored_dx*min(1/h, 1/a)/h * sum(q²*w/m) < 4                 (rest-mode bound)
Ebound = max(|E|) + sum(|q*w|);  Bp = |q/m|*(stored_dx/h)*Ebound
|v|*dt + Bp*dt²/2 < min(x, L−x)                                  (wall-exit tube)
```

The first bounds zero-field rest modes only; the second conservatively excludes
a first wall exit. Rounded drift endpoints must also stay strictly interior. A
failing step is rejected atomically — no reflection, clipping or nudging.

**Diagnostics.** `em_field_energy(state)` is `stored_dx*sum(Ex²)/2`.
`yee_longitudinal_diagnostics` adds kinetic energy and the signed Gauss
residual including background and both plates. `last_work[]` is positive for
transfer out of the field; `last_energy_defect[] = Knew − Kold − last_work[]`.
Neither exact energy nor bitwise Gauss conservation is claimed.

**Checkpoint.** `save_checkpoint` and `archive_run` write schema 2 with
`force_policy = :original_geometry_boris_nearest_even` and
`force_policy_version = 1`: configuration, grid, ordered particles with
provenance, fields, clock, the exact right plate and last-step diagnostics.
Restore validates everything first and writes Ex verbatim. Schema 1 (the former
rounded-gather map) is rejected; there is no migration.

## Event-free 1D3V electromagnetic source candidate

`YeeElectromagneticPIC` adds both transverse polarizations and all three
velocity components on the same closed grid.

```julia
state = YeeElectromagneticPIC(YeeGrid((32,), (1.0,));
    shape=YeeTriangularCloud(0.1), c=1.0,
    background_charge=0.1, left_plate_charge=0.02)
# Set finite transverse E/B, with Ey/Ez endpoints and all Bx stored zero.
init!(state, particles)
step!(state, particles, 0.001)
diagnostics = yee_electromagnetic_diagnostics(state, particles)
```

Particle, source, plate, rounding-mode and fixed-dt rules follow the
longitudinal model. All x, v, E and B are at integer time. Ex, By, Bz have N
entries; Ey, Ez, Bx have N+1. Bx and the Ey/Ez endpoints must be stored zero
The model is serial and non-periodic, with classical motion by default.
Relativistic motion supports event-free, lossless specular and passive
restitution PEC.

With exact `h = L/N` and stored `delta = dx`:

```
G1(F,x) = delta*sum(F_e*g_e(x))
G0(F,x) = sum(F_i*C_i(x))
GE = (G1(Ex), G0(Ey), G0(Ez));  GB = (0, G1(By), G1(Bz))
Cbar_i(x,y) = ∫_x^y C_i(s) ds/(y−x)   (C_i(x) for a zero path)
Ix_e   = sum(q*w*(A_e(y) − A_e(x)))
Iy/z_i = sum(q*w*dt*u_y/z*Cbar_i)/delta   (interior nodes; endpoints 0)
```

`d_x G0(E) = G1(D_delta E)` follows from the shared cumulative. Masking the
transverse current at the PEC endpoints, where E is zero, keeps the work
contraction exact. The current and classical Boris rows use exact original
operands and round their final entries and velocity components.

The map is a Boris half-kick at old x/E/B, a straight drift with that velocity,
compatible currents, one B-half / E-full-minus-current / B-half field update,
and a Boris half-kick at new x/E/B. The ideal map is self-adjoint, hence
formally second order away from events. Classical motion with zero transverse
fields reduces to the longitudinal map.

**Admission.** dt must be strictly below the Maxwell CFL, satisfy the
longitudinal rest bound, and satisfy the combined transverse rest guard

```
dt²*(4c²/delta² + sum(q²*w/m)/delta) < 4,
```

derived from the rest operator `c²*D'D + sum(q²*w*Cint*Cint'/(m*delta))`. With
classical motion and `particle_boundary = :reject`, the physical energy
`H = K + delta*sum(E² + c²B²)/2` bounds the gathered field by
`E* = max(1, delta/h)*R` with `R ≥ sqrt(2H/delta)`, and each particle must pass
`dt*sum(|v|) + dt²*|q/m|*E*/2 < min(x, L−x)`.

**Diagnostics.** `em_field_energy` is physical field energy;
`yee_modified_energy(state, dt)` is the fixed-step modified quadratic.
`yee_electromagnetic_diagnostics` reports both, kinetic energy and signed Gauss
residuals with plates. `last_work` is positive out of the field,
`last_modified_energy_defect` is the difference of rounded endpoint kinetic
energies minus reported work. `last_physical_energy_change` rounds the physical
H difference between stored states.

**Checkpoint.** Classical event-free PEC saves schema 2. Material and
inflow options use their respective schemas 3–18. See
[particle boundaries in bounded Yee electromagnetics](YEE_TERMINAL_CAPTURE.md).
All candidates, diagnostics and clocks are staged before public writes, so a
rejected step leaves particles, fields and histories unchanged.

**Options.** `conductive_layer`, `particle_boundary` (`:reject`,
`:terminal_capture`, `:drift_capture`, `:open`, `:specular`, `:mixed`),
`max_drift_captures`, `capture_newborns`, `thermal_inflow`,
`normal_restitution`, `max_wall_contacts`, `wall_laws` and `wall_seed` are
documented in [YEE_TERMINAL_CAPTURE.md](YEE_TERMINAL_CAPTURE.md).

### Relativistic event-free PEC

Set `relativistic=true` with `particle_boundary=:reject` and
`conductive_layer=nothing`. Particle inputs and outputs store synchronized
physical velocities with exact `|v| < c`. Each half-kick converts
`v` to proper velocity `u = γv`, applies relativistic Boris with the gathered
fields and returns the resulting physical velocity. The wide Boris evaluation
uses 256-bit precision with the original rational gathers, charge-to-mass
ratio and half duration. Velocities are rounded to the grid type and checked
again for `|v| < c`.

The half-kicked drift has constant physical `vx`. Its exact endpoint
`x + dt*vx` and its grid-precision representation must both be strictly
interior. The longitudinal current uses the two represented centers. Both
transverse currents use the half-kicked physical velocities along the same
represented path. The cold rest-mode bounds and the fixed Maxwell step
remain in force.

The kinetic energy is `Σ w*m*c²*(γ−1)`. The physical energy change includes
both kinetic endpoints and the exact field energy difference before the one
final rounding. Schema 19 binds the relativistic mover and checks the saved
velocities against `c` on raw and archive restore.

Relativistic particles can also use
[stationary lossless specular walls](YEE_TERMINAL_CAPTURE.md#relativistic-specular-particles).
Use [relativistic passive restitution](YEE_TERMINAL_CAPTURE.md#relativistic-passive-restitution)
to contract the normal proper velocity at the wall. Both use the same field
update with reflected paths and have dedicated checkpoint schemas 20 and 21.

## Tests

| File | Coverage |
| --- | --- |
| `test/coupling/yee_charge.jl` | charge, impulse, continuity and path voltage of points and clouds, extreme numbers, invalid input |
| `test/coupling/yee_transverse.jl` | transverse current of clouds over whole flights, short sums, extreme numbers |
| `test/coupling/yee_straight_flights.jl` | currents of clouds through the intervals between captures |
| `test/models/yee_longitudinal_pic.jl` | initial field, exact steps, energy, oscillation of a cloud, restart, refused steps |
| `test/models/yee_electromagnetic_pic.jl` | complete steps against an exact replay, second order in time, extreme forces, restart, refused steps |
| `test/models/yee_electromagnetic_walls.jl` | every wall law against an exact replay, drawn distributions, restart |
| `test/models/yee_electromagnetic_open.jl` | captures, births and sources against an exact replay, restart |

[`benchmark/yee_coupled_steps.jl`](../benchmark/yee_coupled_steps.jl) records the
time and the allocations of complete steps.

## Package gates

Record of P04 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers the closed Yee fields and the bounded longitudinal and electromagnetic particle models on
one CPU process. Open plasmas and absorbing layers belong to P06, further materials to P05.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | Equations, units, plates, cloud shape and step limits are in this guide, [Bounded Yee Maxwell fields](BOUNDED_MAXWELL_IMPLEMENTATION.md), [impact](YEE_IMPACT_LONGITUDINAL.md) and [capture](YEE_ABSORBING_LONGITUDINAL.md). |
| G2 architecture | pass | All models share the charge and current sums of `src/coupling/yee_charge.jl` and `yee_transverse.jl`. |
| G3 discriminators | pass | Seeded faults change one operation at a time: [vacuum](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51153973481) 32 of 40 noticed, [longitudinal models](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51268683636) 40 of 60, [electromagnetic model](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51271817411) 49 of 60. The others changed a repeated check, a shortcut or the margin of an error bound. The tests compare results and not the size of these bounds. |
| G4 independent result | pass | The tests replay complete steps in exact arithmetic with separately written equations, for both polarizations and every wall. They also measure a cavity mode, the swing of a cloud in a uniform background and the second order in time with contacts and captures. |
| G5 failure | pass | The tests named "refused", "invalid" or "fails late" check that particles, fields and histories stay unchanged. |
| G6 persistence | pass | Every model continues from raw and archive files with the same bits and refuses damaged ones. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51282570926) at `f5f4c400`. |
| G8 backends | not applicable | These models are serial. Resident Yee models on devices belong to P13 and P14. |
| G9 resources and review | pass | YEE-COST-001 and YEE-COST-002 in the [cost record](DEEP_DEBUG_TRACKER.md) give paired times and allocations with equal bits. The review of the contact model found and fixed YEE-IMPACT-002. |
| G10 documentation | pass | This guide, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
