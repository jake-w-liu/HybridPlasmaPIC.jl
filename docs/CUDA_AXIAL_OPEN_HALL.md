# CUDA axial open Hall PIC

`cuda_axial_open_hall` integrates the perpendicular, isothermal limit of
open Hall PIC on a single NVIDIA device. The magnetic field has two
tangential components on a finite axial interval. Each axial face applies a
prescribed magnetic inflow target. Ion faces independently support
specular reflection and absorption. An optional finite cold emitter
supplies new ions at either face. The solver stores all grid and
particle arrays in CUDA device memory. Each advance returns only
scalar status, time, and budget data to the host.

## Set up and advance

```julia
using HybridPlasmaPIC
import CUDA

N, L = 65, 1.0
np = 8(N - 1)
host = ParticleSet{1,Float64}(np; q=1.0, m=1.0)
load_lattice!(host, (0.0,), (L,), (np,))
fill!(host.weight, L / np)
fill!(host.v[1], 0.05)

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
device_ions(host) = ParticleSet{1,Float64}(
    map(device, host.x), map(device, host.v),
    device(host.weight), device(host.id), device(host.tag), host.q, host.m,
)
ions = device_ions(host)
B = (device(fill(0.1, N)), device(zeros(N)))
model = HybridModel(IsothermalElectrons(0.1); nfloor=1e-8)
st = cuda_axial_open_hall(N, L, model, [ions];
    dt=1e-4, subcycles=2, B, targets=((0.1, 0.0), (0.1, 0.0)))
init!(st)
step!(st)
state = cuda_axial_open_hall_host_snapshot(st)

save_checkpoint("axial-hall.restart", st)
load_checkpoint!(st, "axial-hall.restart")
archive_run("axial-hall.archive", st; rng_seed=0)
load_archive!(st, "axial-hall.archive")
```

Use finite, nonnegative marker weights, positive species charge and mass,
and a positive charge density at every node. The configured density floor
is an admission threshold. The solver also rejects inputs or intermediate
values outside its supported CUDA Float64 range. Each population keeps
its owner, order, and species factors throughout continuation. Its count
changes through optional emission and absorption. The clock uses a fixed macro
interval. Magnetic substeps must exactly tile the represented interval.
A zero-duration call checks the current binding and leaves the accepted
phase and budgets unchanged.

## Discrete field and particle advance

Folded CIC places charge and charge-weighted velocity on the axial nodes
and gathers fields with the same shape. The second-order summation-by-parts
(SBP) derivative uses one-sided rows at the two ends, spacing `dx` in the
interior quadrature, and `dx/2` as each endpoint volume per unit transverse
area. The moments are charge-equivalent density `n` and charge-weighted ion
velocity `ui`. The isothermal pressure is `pe = Te*n`.

With normalized permeability, `J = (0, -D(Bz), D(By))`. The longitudinal ion
force uses the full axial Ohm component, including `(J×B)x/n` and
`-D(pe)/n`. With zero axial magnetic field, the Hall term is longitudinal.
The tangential electric field is `(ui_x*Bz, -ui_x*By)`, so a magnetic
substep integrates `(D(Ez), -D(Ey))`. Each face adds the simultaneous
approximation term `-max(0, -normal*ui_x)*(B_t-target)/H_face` evaluated at
the current RK4 stage. Its sign uses the deposited opening axial velocity.
The explicit guard `4*substep*max(abs(ui_x)) < dx` restricts the
frozen-velocity step. Grid, temporal and particle convergence still need
evaluation for the intended regime.

At each macro step, RK4 advances induction with the opening moments held
fixed. The completed magnetic field and the corresponding Ohm field from
those moments drive a nonrelativistic Boris kick and an axial drift. The
selected wall law acts at first contact, including contact exactly
at the closing drift endpoint. A specular face reverses the kicked axial
velocity and preserves tangential velocity and ideal wall kinetic energy.
The drift requires axial travel shorter than `L/2` and admits at most one
contact. The solver redeposits the retained and emitted ions and completes
the endpoint Ohm field before publishing fields, particles, clock and work.

## Finite cold ion emitters

Provide one `(left,right)` source pair per population. A face takes
`nothing` or a positive integer marker `stock` with a Float64
`OpenHallReservoir`. Use zero normal and tangential spreads and a strictly
positive inward drift. Fixed tangential drift is allowed. For the single
population configured above, create a fresh solver with its initial ions.

```julia
inlet = OpenHallReservoir(1.0, 0.10, 0.0; weight=1e-5, tag=UInt32(9))
st = cuda_axial_open_hall(N, L, model, [device_ions(host)];
    dt=1e-4, subcycles=2, B, sources=[((source=inlet, stock=100), nothing)],
    ion_boundary=(:specular, :absorbing), max_births=8, max_particles=np+100)
init!(st)
step!(st)
injection = cuda_axial_open_hall_host_diagnostics(st).injection
```

The source number flux per unit transverse area is
`density*inward_speed`. The emission rate in markers per unit time is
that flux divided by `weight`. At accepted step `k`, the total delivered
through each face is `min(stock, floor(rate*k*dt))` using the exact
represented coefficients. Ordinal `j` is emitted at `j/rate`. An ordinal
at the closing time belongs to the interval that just finished and
starts at the face with its inward velocity. The stock never replenishes.
`max_births` bounds the sum of new rows in one step and `max_particles`
bounds the survivors plus births awaiting publication. Both are optional
and default to allowing the complete configured inventory. An exceeded
budget rejects the step.

New markers enter after the opening population's Boris kick and drift.
CUDA computes their residual ballistic positions from a rounded closing
distance and ordinal spacing, assigns their velocities, weights, IDs and
tags, then deposits their contributions with the moved ions for the
endpoint Ohm field. Full-interval source flight must be shorter than
`L/2`. These prescribed particle and energy sources can share a
reflecting or absorbing face. A newborn travels inward and first
participates in the field kick on the next macro interval.

With either an emitter or an absorbing face, seed population `s` uses the canonical
`global_particle_id(p; species=s-1)` for its original row `p`. For
multiple populations, call `assign_global_particle_ids!(host; species=s-1)`
before uploading each one. Within each namespace the initial IDs precede
the reserved left and right stock ranges. Emission records append in
accepted step order, left then right, with increasing face ordinals.
Use the population owner to retrieve the current arrays after each
advance. Emission or absorption replaces its device leaves and preserves
survivor IDs, tags, weights and relative order.

The `injection` snapshot lists the latest and cumulative per-species,
per-face ledgers and each face's remaining marker stock. Each ledger
gives marker count and exact represented emitted mass, charge, momentum
and kinetic energy. The source receipts are separate from the Boris and
wall impulse channels. Use `cuda_axial_open_hall_host_diagnostics(st)`
to read scalar work, counts and budgets without copying the device arrays.

## Ion outflow

Set `ion_boundary=(left,right)` using `:specular` or `:absorbing` on each
face. The default reflects at both faces. An absorbed marker leaves
the domain at first outward contact with its incident post-kick velocity.
It contributes its mass, charge, momentum and kinetic energy to the
outflow ledger. Specular recoil is accounted separately. A device prefix
scan compacts the survivors in opening order before appending this
interval's inward emissions. A failed field or density admission leaves
the previous particles, phase and wall and source receipts intact.

The `outflow` diagnostic stores the initial per-species inventory, the
latest opening and closing inventories, per-species and per-face exits,
and cumulative loss and balance. The exact marker-count balance subtracts
emissions and adds departures to closing minus opening inventory. It is
zero for each accepted interval. The signed weight, mass, and charge
balance compares the same inventories. Momentum also subtracts the
Boris kick and adds specular wall impulse. Ion kinetic balance subtracts
the Boris kinetic change. CUDA reductions of weights, momentum and
kinetic energy round to Float64 before the host stores them as rationals.
The reported weighted balance defects retain this arithmetic rounding.

## Work and continuation

The host snapshot is explicit. It supplies the latest and cumulative
magnetic energy change, integrated raw inductive power, electric current
work, two signed outward Poynting terms, SAT work, and separate SBP,
arithmetic assembly and RK time residuals. The field uses the same
stage values and RK4 weights as induction. Ion receipts give the kicked
kinetic-energy change, the electric work estimated with the mean opening
and kicked velocity, and the left and right wall impulse. The impulse
uses momentum transferred to the wall, with negative values at the left
face and positive values at the right. Rational host receipts preserve
the already rounded device reductions and their bookkeeping arithmetic.
The split advance carries no exact total-energy balance.

Raw checkpoints and archives require a matching fixed policy,
configuration, and ordered destination populations. Restore validates the
clock and receipts, recomputes Ohm fields from the saved represented
moments, and replays the most recent magnetic advance and its work from
the saved opening field on a CUDA device. A second particle bank retains
the latest opening positions and velocities while the next proposal is in
progress. Restore repeats the Boris kick and wall interaction, checks the
resulting positions, velocities and wall receipts, and retains the saved
atomic deposition results. Both endpoint moment sets must match folded
particle contributions within bounds for floating-point summation order
and the density and velocity divisions. Replay requires compatible CUDA
arithmetic and reductions.

All-specular runs use schema 1 without emitters and schema 2 with
emitters. Absorbing runs use schema 3 without emitters and schema 4
with emitters. Reconstruct a destination with the same boundary laws
and original population counts, emitter stocks and limits. With
absorption, checkpoints retain the latest full opening rows, including
metadata for markers since lost. Restore checks source-ordinal eligibility
and stable ordering in both banks, repeats the latest exit classification,
compaction and birth generation, and compares the resulting particles
and loss ledger. Opening and closing deposition checks use their own
complete populations. Restore checks both live inventories against
`max_particles` and verifies emission batch limits even for markers lost
before the opening bank. Earlier exits are represented by their cumulative
ledger and the exact count and represented balance checks. Earlier live
occupancy and old exit trajectories are not reconstructed.

This scope covers one nonperiodic spatial axis with unit transverse area,
zero axial magnetic field, stationary absorbing or specular ion faces,
optional finite cold inflow, and an isothermal algebraic electron closure.
Thermal sources, sheath or partial material laws, axial guide-field
whistlers, evolving pressure, electron inertia, resistivity and multiple
devices remain outside this solver.
