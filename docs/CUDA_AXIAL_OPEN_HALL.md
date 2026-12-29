# CUDA axial open Hall PIC

`cuda_axial_open_hall` integrates isothermal open Hall PIC on a single
NVIDIA device. Two tangential magnetic components evolve on a finite
axial interval with an optional constant longitudinal guide field.
Each axial face applies a prescribed magnetic inflow target. Ion faces independently support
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
and gathers fields with the same shape. A positive axial position whose
ratio to the cell width vanishes lies outside the supported chart.
Both device coupling and checkpoint moment replay check this condition.
A gather rejects a nonzero weighted field sample lost to zero before
the kick. The second-order summation-by-parts
(SBP) derivative uses one-sided rows at the two ends, spacing `dx` in the
interior quadrature, and `dx/2` as each endpoint volume per unit transverse
area. The moments are charge-equivalent density `n` and charge-weighted ion
velocity `ui`. The isothermal pressure is `pe = Te*n`.

With normalized permeability, `J = (0, -D(Bz), D(By))`. The longitudinal ion
force uses the full axial Ohm component, including `(J×B)x/n` and
`-D(pe)/n`. With the default zero axial magnetic field, the Hall term is
longitudinal and the tangential electric field is `(ui_x*Bz, -ui_x*By)`.
A magnetic substep integrates `(D(Ez), -D(Ey))`. Each face adds the simultaneous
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

## Longitudinal guide field

Use `guide_field` to fix a signed, spatially constant `Bx` and evolve
transverse Hall induction. Optionally provide
`hall_electric_faces=((Ey_left,Ez_left),(Ey_right,Ez_right))` to
prescribe the Hall part of the tangential electric trace at each face.
A zero trace is the default. This condition can reflect dispersive waves.
The existing `targets` still sets inflowing advective magnetic data.

```julia
bump = [0.01 * cospi(j / (N - 1)) for j in 0:(N - 1)]
Bguide = (device(bump), device(zeros(N)))
st = cuda_axial_open_hall(N, L, model, [device_ions(host)];
    dt=1e-4, subcycles=2, B=Bguide, guide_field=0.2)
init!(st)
step!(st)
hall_work = cuda_axial_open_hall_host_diagnostics(st).last.field.hall
```

Write `b=(By,Bz)` and let `R(y,z)=(-z,y)`. The perpendicular current is
`R*D*b`, and the transverse Hall electric field is `E_H=α*D*b`, where
`α=Bx/n` uses the represented opening reciprocal density throughout
each macro step. For diagonal SBP norm `H` and boundary sign matrix
`S=diag(-1,0,…,0,1)`, induction differentiates `E_H` as
`D*E_H + H⁻¹*S*(g-E_H)` with the prescribed face trace `g`.
Equivalently this is `-D†*E_H + H⁻¹*S*g` using the `H` adjoint
`D†=H⁻¹*Dᵀ*H`. The Hall generator is therefore skew-adjoint in the
`H` inner product at homogeneous trace. Its outward face power is
`normal*(g_y*Bz - g_z*By)`. The bulk Hall current work vanishes in
exact arithmetic.

The guide field also contributes `Bx*D(ui_t)` through the ideal
electric field. The ion mover gathers full bulk Ohm and magnetic
fields, including `Bx`, from the completed field state. The prescribed
Hall trace enters the induction boundary flux. It does not replace
the bulk Ohm field sampled by particles at the boundary nodes.

Use enough magnetic subcycles to keep
`h_fast*(4*max(abs(ui_x))/dx + 4*max(abs(α))/dx²) < 1`.
The derivative and its adjoint each have `H` norm at most `2/dx`,
giving the Hall term in the bound. The advective derivative and
inflow penalty each contribute at most `2*max(abs(ui_x))/dx`.
The homogeneous pure Hall RK4 step is contractive in exact arithmetic.
For mixed frozen advection, under this guard its homogeneous RK4 operator
has norm at most `1 + (8/3)*h_fast*4*max(abs(ui_x))/dx`. This follows by
telescoping each power in the RK4 polynomial about the Hall-only
operator. Variable compression and imposed forcing can increase
magnetic energy. The bound covers one field substep with frozen
moments. Grid and time convergence of the coupled ion advance need
independent checks.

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
The split advance carries no exact total-energy balance. Guided runs
include a `field.hall` receipt for strong Hall induction power, the weak
boundary correction, bulk Hall current work, two imposed outward Hall
fluxes, and their SBP residual. The total field ledger includes the Hall
boundary correction before closing the SBP and time residuals. Its
`sat_work` remains the advective inflow contribution. Magnetic change
uses tangential energy because the longitudinal field is constant.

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

With zero guide field, all-specular runs use schema 1 without emitters
and schema 2 with emitters. Absorbing runs use schema 3 without emitters
and schema 4 with emitters. The corresponding guided schemas are 5–8.
They bind the guide strength and Hall electric traces and replay the
latest Hall and total field receipts. Reconstruct a destination with
the same boundary laws, original population counts, emitter stocks and
limits. With absorption, checkpoints retain the latest full opening rows, including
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
a constant axial magnetic field, stationary absorbing or specular ion
faces, optional finite cold inflow, and an isothermal algebraic electron
closure. Thermal sources, sheath or partial material laws, evolving
pressure, electron inertia, resistivity and multiple devices remain
outside this solver. Guided-wave qualification still needs independent
dispersion, boundary flux and coupled-ion reference calculations.

## Physical tests

The [device model tests](../test/device/cuda_models.jl) cover a terminal
absorption, a cold birth and an independent SBP guide-field induction
calculation. The full file passed 149 assertions on both CUDA.jl 6.4.1
and 6.6.0 on an RTX PRO 4000 Blackwell, including the adjacent implicit
electrostatic, CGL, CAM-CL, vacuum, gyrokinetic, toroidal and adaptive
tests. Signed Int32 compaction arrays keep their declared storage types.
Their validation checks length, axes, context, device, liveness and
overlap before the first kernel.
