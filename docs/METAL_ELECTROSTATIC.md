# Resident periodic Metal electrostatic PIC

`metal_electrostatic_stepper(n, L, species; dt, background_charge=0, shape=CIC())`
advances periodic electrostatic particles on one Apple GPU: Float32, one spatial
coordinate, three velocity components, nodal CIC or TSC charge, a matched
electric face gather and synchronized velocity Verlet. `species` is a nonempty
ordered vector of positive, negative or neutral populations (a single
`ParticleSet` also works); a population may be empty. A uniform fixed
`background_charge` is optional. The normalized permittivity is one, the grid
has 2 to 2²³ cells, and `dt` is fixed and positive.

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

The caller chooses `dt` and the cell size for accuracy and stability.

## Device field solve and particle motion

Node `i` holds `rho[i]`; edge `i` holds `Ex[i]` between nodes `i` and `i+1`.
Each particle deposits `q*w/dx`. `shape=CIC()` uses two nodes and a top-hat face
gather; `shape=TSC()` uses three quadratic nodal weights and linear face
weights. The background charge is stored in the node array.

The field satisfies the projected periodic Gauss law

```text
(Ex[i] - Ex[i-1])/dx = rho[i] - mean(rho)
```

A device reduction computes the mean, and a padded Blelloch scan forms the
prefix sum of `dx*(rho - mean(rho))`. The scan's nonzero rounding tail is
removed linearly across the cells to close the periodic seam, then the mean is
subtracted (zero-mean gauge). There is no FFT and no host field solve. Atomic
deposition can vary in summation order.

`init!` builds the field from the loaded positions. Each step half-kicks `vx`
in the old field, drifts and wraps positions, deposits charge, solves the new
field and completes the half-kick. The electric mover keeps transverse velocities unchanged.
Positions, velocities and fields are synchronized at step boundaries.

## Prescribed velocity bath

Set `velocity_bath=(frequency=0.1f0, temperature=0.02f0, seed=3)` to
apply a homogeneous Ornstein–Uhlenbeck bath after the final electric kick.
Use a scalar frequency or a tuple in population order. Each Cartesian
component is mapped as

```text
v_after = exp(-frequency*dt)*v_before
          + sqrt((1-exp(-2*frequency*dt))*temperature/mass)*Z
```

The device draws independent Gaussian components from a Float32 Box–Muller
map of Philox words. Each draw is keyed by the seed, initialization epoch,
completed step, population and bound row. Populations with zero frequency
and markers with zero weight bypass the bath. At zero temperature the bath
only damps. A zero-duration step leaves the bath clock and history intact.

The bath acts at fixed positions and keeps the deposited current and Gauss
field from the preceding electric step. Per-population Float32 reductions
report signed bath energy and momentum to a Float64 cumulative ledger.
Explicit diagnostics compute `velocity_bath.last_exact_work` and
`velocity_bath.last_exact_momentum` from the accepted endpoint velocities
and remove exact bath work from the particle work residual. The last
kinetic-energy change covers all three components.

## Seam current and work

Each drift must move less than half a cell. CIC splits a path at one crossed
nodal interface; a piece from fraction `a` to `b` adds `q*w*(b-a)` to its face.

For TSC, write the logical position as `s = c + δ` with nearest node `c` and
`-1/2 ≤ δ < 1/2`; an exact tie selects the next chart. The face weights are
`1/2 - δ` at face `c-1` and `1/2 + δ` at face `c`. A piece from `a` to `b` adds
`q*w*(b-a)*(F(a)+F(b))/2` to each face, the exact integral of the linear weight
`F`. A path crosses at most one chart boundary. Because `dS_i/ds = F_(i-1) - F_i`,
the deposited current satisfies, in exact arithmetic,

```text
rho_new[i] - rho_old[i] + (Ix[i] - Ix[i-1])/dx = 0
```

Float32 arithmetic and atomic summation add rounding to this identity.

`metal_electrostatic_host_diagnostics` returns, from exact rational reductions
of the stored state: energies, the charge-continuity, projected Gauss and
projected Ampère residuals, the raw and mean-removed impulse work (using the
average of old and new `Ex`), and the field and particle work residuals. The
scheme makes no exact discrete energy-conservation claim.

## Admission and state

All particle leaves must be offset-zero private Metal vectors on the bound task
device, with independent storage. Physical values and intermediate results must
be normal Float32 or zero; a device status flag reports range, coordinate and
source failures, and a failed step publishes nothing. `step!(st; dt=0)` only
validates the ready state. `init!` and restore accept changed particle counts.

A successful step swaps live arrays with scratch, so fetch particle and field
arrays again after stepping. The bath reads only four reduced scalar receipts
per population during stepping. Particle and field transfers happen on
explicit snapshots, diagnostics and checkpoints.

## Checkpoints

```julia
save_checkpoint(path, st)
archive_run(path, st; rng_seed=0)
load_checkpoint!(st, path)
load_archive!(st, path)
```

The integrator tag is `:metal_electrostatic_d1`. Schemas 1 and 2 cover ordinary
CIC and TSC. The payload holds the configuration, clock, particles, current
and previous fields, previous `vx`, and the last current impulse. Bath
configurations use schemas 3 and 4. They additionally retain the counter
epoch and signed ledger, previous transverse velocities, and the longitudinal
velocity before the last bath. The configuration's bath seed drives Philox.
The archive seed records provenance.

Restore re-solves Gauss from each stored charge and requires the stored field
to match. Bath restore also replays the last velocity update and transfer on
the device before publication. Matching runtime behavior is required for
bitwise replay.

## Scope

One device, fixed-step periodic D1, CIC or TSC, normal-range Float32,
nonrelativistic electrostatics. There are no Metal electrostatic tests in
`test/`; Apple GPU runtime and resource qualification are open (see
[package status](OPENCODE_PACKAGE_STATUS.md)).
