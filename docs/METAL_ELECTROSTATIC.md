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
field and completes the half-kick. Transverse velocities are carried unchanged.
Positions, velocities and fields are synchronized at step boundaries.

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
arrays again after stepping. No host transfer happens during stepping;
`metal_electrostatic_host_snapshot`, the diagnostics and checkpoints transfer on
request.

## Checkpoints

```julia
save_checkpoint(path, st)
archive_run(path, st; rng_seed=0)
load_checkpoint!(st, path)
load_archive!(st, path)
```

The integrator tag is `:metal_electrostatic_d1`; schema 1 is CIC and schema 2 is
TSC. The payload holds the configuration, clock, particles, current and previous
fields, previous `vx`, and the last current impulse. The model owns no RNG; the
archive seed is provenance only. Restore checks the configuration, re-solves
Gauss from each stored charge on the device and requires it to match the stored
field before publishing.

## Scope

One device, fixed-step periodic D1, CIC or TSC, normal-range Float32,
nonrelativistic electrostatics. There are no Metal electrostatic tests in
`test/`; Apple GPU runtime and resource qualification are open (see
[package status](OPENCODE_PACKAGE_STATUS.md)).
