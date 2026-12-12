# CUDA axial open Hall PIC

`cuda_axial_open_hall` integrates the perpendicular, isothermal limit of
open Hall PIC on a single NVIDIA device. The magnetic field has two
tangential components on a finite axial interval. Each axial face applies a
prescribed magnetic inflow target and specularly reflects ions. The solver
stores all grid and particle arrays in CUDA device memory. Each advance
returns only scalar status, time, and budget data to the host.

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
ions = ParticleSet{1,Float64}(
    map(device, host.x), map(device, host.v),
    device(host.weight), device(host.id), device(host.tag), host.q, host.m,
)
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
values outside its supported CUDA Float64 range. Each population keeps its
count, order, and species factors throughout continuation. The clock uses
a fixed macro interval. Magnetic substeps must exactly tile the represented
interval. A zero-duration call checks the current binding and leaves the
accepted phase and budgets unchanged.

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
wall reverses the kicked axial velocity at contact, including contact
exactly at the drift endpoint. Tangential velocity and ideal wall kinetic
energy are preserved. The drift requires axial travel shorter than `L/2`
and handles at most one reflection. The solver redeposits the moved ions
and completes the endpoint Ohm field before publishing the fields,
particles, clock and work together.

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
progress. Restore repeats the Boris kick and specular drift, checks the
resulting positions, velocities and wall receipts, and retains the saved
atomic deposition results. Both endpoint moment sets must match folded
particle contributions within bounds for floating-point summation order
and the density and velocity divisions. Replay requires compatible CUDA
arithmetic and reductions. Earlier steps are not replayed.

This scope covers one nonperiodic spatial axis with unit transverse area,
zero axial magnetic field, reflecting ion faces and an isothermal algebraic
electron closure. Ion injection and absorption, axial guide-field
whistlers, evolving pressure, electron inertia, resistivity and multiple
devices remain outside this solver.
