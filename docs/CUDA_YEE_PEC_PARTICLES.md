# Resident CUDA electromagnetic PIC with conducting plates

`cuda_yee_pec_em_stepper` advances D1/3V Float64 particles and
Maxwell fields on one CUDA device. The two stationary PEC plates reflect particles
specularly. Use a nonempty ordered list of DeviceMemory populations or one
DeviceMemory `ParticleSet`. Each species can be empty, and its charge may have
either sign or be zero. The constructor returns a ready state.

```julia
using HybridPlasmaPIC
import CUDA

dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
p = ParticleSet{1,Float64}(1; q=-1.0, m=1.0)
p.x[1][1] = 7.99
p.v[1][1] = 0.5
p.v[2][1] = 0.1
p.weight[1] = 0.01
electrons = ParticleSet{1,Float64}(
    map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m,
)
state = cuda_yee_pec_em_stepper((64,), (8.0,), electrons; dt=0.025)
step!(state)
latest = cuda_yee_em_host_diagnostics(state)
```

The normalized units use `ε₀=1` and `μ₀=1/c²`. Positions are inclusive on
`[0,L]`. The exactly tiled uniform grid has `n` longitudinal electric and
transverse magnetic faces and `n+1` transverse electric and charge nodes.
The optional `E=(Ey,Ez)` and `B=(By,Bz)` seeds accept Float64 CPU or resident
vectors. The electric endpoint seeds must be zero. `left_electric` initializes
the first longitudinal face. The interior Gauss solve determines the other faces;
the longitudinal field then evolves by Ampère's law. This leaves the cavity's
electric trace free to respond to the particles. `Bx` is zero. Every positive
fine interval must satisfy the represented Maxwell CFL bound.

## Choice of mover

The default is classical Boris, stored as schema 1. Pass `relativistic=true`
for the proper-momentum Boris mover, schema 2. Input, endpoint and restart
vectors store physical velocity. The electric half impulse and the magnetic
rotation act on proper velocity, with the Lorentz factor evaluated after
the first electric impulse. Opening, drift and closing velocities must
satisfy the same subluminal margin as in the periodic CUDA mover. The
drift velocity determines both the contact and the split current.

Both classical half kicks check the electric coefficient and the
intermediate rotation before accepting a finite velocity. In the
[earlier run](../benchmark/measurements/cuda_pec_relativistic_2026_12_27/rotations/pkold.txt) with unit initial speed,
unit magnetic field and Boris parameter 2⁵²⁶, squaring that parameter
overflowed. The code advanced from x = 0.125 to x = 0.375 with no plate
contact. The normal velocity after the opening rotation should round
to −1. A nonzero electric coefficient could also round to zero. The
[classical range tests](../test/device/cuda_pec_boris.jl) now require
rejection without changing the state on two attempts. They also check
an accepted 2⁵⁰⁶ rotation with reflection. At `56a31163` with the range
check applied, the combined particle and Yee suites passed 604 checks
each on [6.4.1](../benchmark/measurements/cuda_pec_relativistic_2026_12_27/rotations/pk1-641.txt)
and [6.6.0](../benchmark/measurements/cuda_pec_relativistic_2026_12_27/rotations/pk1-6.txt).

For a specular reflection, the drift Lorentz factor stays fixed. The normal
impulse delivered to a plate is `m*w*γ*(vx_in - vx_out)`. The kinetic
diagnostic evaluates `m*w*|v|²*γ/(1 + 1/γ)` to retain slow-particle energy
when `γ - 1` rounds to zero. Both signs of charge, neutral particles and
contacts at either end of the drift use this convention.

## Particle contact and current

A synchronized Boris half kick is followed by drift, the PEC Yee
magnetic/electric/magnetic update, and a closing Boris half kick. The
opening drift speed obeys `abs(vx)*fine_dt < dx`, so it can hit at most one plate
in the interval. At contact, the plate reverses only the drift's normal
velocity. An outward particle at a plate reflects immediately. A contact
exactly at the closing time also reverses the drift velocity. An ambiguous
or unrepresentable contact or remainder rejects the proposal. In particular,
a positive opening gap requires a positive represented time to contact.

The nodal CIC cloud stores extensive charge `Q` per unit transverse area.
An exact interior plane belongs to the cell on its right. If `x/dx`
rounds to an integer, the sign of the fused difference `x − k·dx`
selects the physical cell for the discontinuous longitudinal electric
and transverse magnetic fields. The linear nodal weights still use the
represented quotient. Every crossing uses physical distances on the
two sides of the plane to split the time. For example, points one
Float64 spacing below and above 1.5 each occupy half of a straight
leg. Dividing by a cell width of 0.75 first would assign just one
third of the leg to the left cell.

The normal impulse `Ix` is `q*w` times the signed overlap in cell units.
Reflected normal legs telescope to the endpoint incidence. The transverse
impulses integrate the linear nodal weights through the outgoing and returning
leg durations separately. A leg with a stationary represented position keeps
its nodal weights over that leg. Stored transverse impulses include both plates.
The PEC field update projects out the plate tangential electric coefficients,
so those current coefficients do zero electric work. Interior Gauss and
the endpoint-inclusive continuity residual use the stored arrays.

```text
interior Gauss:  Ex[i] - Ex[i-1] = Q[i]
all-node continuity: Q_new[i] - Q_old[i] + Ix[i] - Ix[i-1] = 0
plate charge: (Ex[1] - Q[1], -Ex[end] - Q[end])
```

Here the missing face impulse outside each plate is zero. Each deposited
Float64 term enters an integer accumulator. The rounded sum is independent
of CUDA atomic arrival order. CUDA field updates, contact materialization
and source products still round in Float64. The step applies a numerical
admission envelope to the resulting continuity and Gauss residuals.

## Implicit midpoint

Select the coupled method with an explicit nonlinear tolerance and
iteration limit. The constructor still takes physical velocities.

```julia
st = cuda_yee_pec_em_stepper((8,), (8.0,), ps; dt=0.125, c=2.0,
    relativistic=true, implicit=(atol=1e-13, rtol=1e-13, max_iterations=64))
step!(st)
residuals = cuda_yee_em_host_diagnostics(st).nonlinear
```

The method solves for an unfolded endpoint and both transverse electric
components. For physical endpoint velocities a and b in that chart,
let p(v) = γ(v)v with γ = 1 for classical motion. The orbit velocity
u = (p(a) + p(b))/(γ(a) + γ(b)) transports the marker for a fine
interval h. The path folds at a specular wall and the stored normal
velocity changes sign there. The closing equation in the unfolded chart is

```text
p(b) − p(a) = (q/m) ∫ (Ē′ + u × B̄′) dt
Ē′ = (s Ēx, Ēy, Ēz)      B̄′ = (0, s B̄y, s B̄z)
```

Here s changes from +1 to −1 on reflection. The bar averages the two
endpoint fields. The force integrates over the same linear nodal pieces
as the transverse current. Ex and the magnetic components are constant
on each cell. Normal charge transport telescopes on the represented
folded path. A plate receives twice the signed physical momentum
reconstructed at incidence. The incident velocity must point out and
the stored velocity after a terminal contact must point in.

Each Picard iteration computes charge, current, longitudinal Ampère
and the two endpoint half curls for Faraday. It then checks transverse
Ampère and the Lorentz equation on the same trial. Each component must
pass `abs(trial-target) ≤ atol + rtol*max(abs(open),abs(trial),abs(target))`.
Use a positive normal Float64 absolute tolerance, a normal or zero
Float64 relative tolerance in [0,1) and a positive Int iteration limit.
`velocity_residual` is in proper velocity units for relativistic motion.
`scaled_residual` is the largest ratio from the rounded Picard equations.
An overflowing ratio on an early trial permits another iteration.
A separate check uses directed rounding to bound the Lorentz equation
and both Maxwell equations on the stored endpoints. This check rounds
the scaled tolerance downward before comparing it to the upper bound
on the magnitude of each defect. It includes
longitudinal Ampère and the two Faraday components. The check retains
the represented trajectory durations, CIC coordinates, coefficients,
Lorentz factors and relativistic orbit velocity. It also checks the
incoming leg independently, since a reflected orbit can have zero net
normal force and a nonzero impulse before contact. The plate impulse
uses the compensated incident momentum when the rounded value misses
the component tolerance. An unresolved sign rejects the proposal.
A macro step sums iteration counts and takes the maximum residuals over
its fine intervals. If the solver exhausts the limit, the committed
state remains unchanged. The explicit CFL and travel bounds still apply,
and do not guarantee Picard convergence.

Schemas 5 and 6 store the single-interval classical and relativistic
methods. Schemas 7 and 8 add synchronized subcycling. The replay also
checks the nonlinear receipt. The [physical study](../benchmark/measurements/cuda_pec_midpoint_2026_12_27/README.md)
includes separate time, mesh and loading refinements, force and wall
checks, a CUDA version change on restart and transfer measurements.

## Synchronized subcycles

Choose `subcycles=s` to publish one step of duration `dt` after `s`
coupled steps of duration `fine_dt = dt/s`. The division must be exact
in Float64. `maxwell_cfl(state)` applies to each fine step. The default
`s=1` retains schemas 1 and 2. With more steps, schemas 3 and 4 store
the classical and relativistic configurations respectively. Every
population follows the same fine clock.

Each fine interval admits at most one specular contact. A marker can
hit both plates during a published step. Each component of the current
impulse, each plate impulse and the work are summed in chronological
order. Work uses the individual fine midpoint fields. The diagnostic
compares their summed work to the energy change across the entire
interval. It reports the maximum charge residuals over the individual
steps and the full interval, including the summed normal impulse.

Only two candidate positions, velocities and field sets are needed,
regardless of `s`. Their roles alternate so the final step always ends
in the publication buffer. The current sum and one scratch impulse
are separate. A late rejection leaves even the first fine step
unpublished. A restart replays the entire last interval from its
opening state. Its cost therefore increases with `s`, while checkpoint
storage at fixed grid and population remains independent of `s` apart
from the configuration.

## Prescribed intervals

For a sequence of different intervals, pass `variable_dt=true` at
construction. Prescribe the duration of each macro step. For example,
given device particles satisfying the input conditions above, the
following calls publish three synchronized steps at times 1/64, 1/16
and 3/32.

```julia
solve = (atol=1e-13, rtol=1e-13, max_iterations=80)
st = cuda_yee_pec_em_stepper((64,), (8.0,), electrons;
    dt=1/32, c=1.0, implicit=solve, subcycles=2, variable_dt=true)
step!(st, 1/64)
step!(st; dt=3/64)
step!(st)
latest = cuda_yee_em_host_diagnostics(st).interval
```

Omitting the duration uses the constructor value. Zero leaves the clock
and last receipt unchanged. Each positive duration must advance the
Float64 clock, divide exactly into the chosen number of fine intervals
and meet the existing range, CFL and travel bounds. The variable fine
interval must be at least `2floatmin(Float64)` before halving. The
[next smaller value](../benchmark/measurements/cuda_implicit_current_2026_12_28/README.md#product-cancellation-and-conducting-intervals)
rounds up on division and can give an unreadable clock. Both movers store
velocity, position and fields at the same endpoint. The new duration
requires fresh Maxwell coefficients and, for relativistic Boris, fresh
kick coefficients. When the new duration differs by a power of two the
solver scales the rounded coefficients exactly, falling back to the
full calculation at a range or stability boundary.

**The CFL test alone does not guarantee stability under step changes.**
In a [vacuum test](../benchmark/measurements/cuda_pec_intervals_2026_12_27/README.md)
near the grid cutoff, alternating 1/2 and 7/8 at a CFL limit of 1
increased the explicit field energy by a factor of 114,379 in 24 steps.
The measured growth agrees with the two-step Maxwell matrix. The
coupled midpoint solver kept the relative energy change below 7 × 10⁻¹⁴
in the same test. For long wave trains, use the midpoint solver or a
stable fixed interval. There is no automatic step controller.

Variable intervals add 8 to the schema number. Schemas 9–12 use Boris
and 13–16 use implicit midpoint. The snapshot and scalar report include
`interval = (time, step, dt)` with the latest opening time, number of
completed earlier steps and accepted duration. The origin has three
zeros. The reader checks the clock addition and replays the latest
interval including its fine steps using the saved duration. The first
two durations are known exactly at step two. At later steps the reader
checks bounds from exact subdivision, the Maxwell coefficients,
the strict CFL and any relativistic Boris coefficients. It repeats
rounded clock additions up to saturation, retaining a conservative
lower bound for very long histories. Earlier states and
the full schedule are not saved. Keep the prescribed sequence with
your run if you need to reconstruct it.

## Work and restart

`cuda_yee_em_host_diagnostics(state)` returns the latest scalar record,
including per-plate contact counts, left/right signed normal impulse delivered
to the plate, and induced plate charge. Ideal mechanical wall work is zero
because the reflection changes the sign of the drift velocity's normal
component. Positive current work transfers energy from the fields to the
particles. The record separates the synchronized field energy change plus
current work from the kinetic energy change minus current work. These defects
measure the actual split integrator and its arithmetic. All sums use
represented terms.

Fields, particles, proposal storage and trajectory reductions stay on the
CUDA device. Stepping transfers a bounded number of control and diagnostic
scalars. Each implicit iteration reports its status and residuals together.
The first iteration reads the committed field and velocity directly.
Subsequent iterations alternate between private transverse field buffers.
The [four-iteration measurements](../benchmark/measurements/cuda_pec_midpoint_2026_12_27/README.md#iteration-storage-and-reductions)
show the effect on transfers and step time.

`cuda_yee_em_host_snapshot(state)` downloads the committed arrays
and latest opening state. The raw `save_checkpoint`/`load_checkpoint!` and
`archive_run`/`load_archive!` methods use the same fixed grid, species factors,
ordered population sizes and wall policy by default. To grow or shrink a
population during restore, specify `load_checkpoint!(state, path; resize=true)`
or `load_archive!(state, path; resize=true)`. An empty species is allowed.
Only the counts may differ. The destination species objects remain bound,
and the loader publishes their replacement arrays after device replay
has passed. Both loaders replay the most recent
particle/field step and its work/contact history on the destination device
before publishing a restart. The phase at step zero replays the initial
charge and longitudinal solve. At step one, the reader also
[checks the opening normal field](../benchmark/measurements/cuda_pec_origin_2026_12_27/README.md)
against the initial left trace and opening nodal charge. Rejected proposals leave committed arrays
and the clock intact.

The correction for rounded cell planes keeps schemas 1–8. Earlier
step-zero files and histories that replay with the corrected forces
remain readable. An earlier step could have used the right cell for
a marker just to the left of a plane. If its saved interval disagrees
with the corrected replay, loading fails before publication. Resume
from an earlier valid checkpoint or the initial state to recompute
that interval. Replay checks only the last saved interval. A
[historical test](../benchmark/measurements/cuda_pec_plane_2026_12_27/README.md)
exercised all eight schemas. Both CUDA versions accepted 80 compatible
files and rejected 16 with the old, incorrect force.

The additional [crossing, contact and midpoint checks](../test/device/support/cuda_pec_defects.jl)
retain schemas 1–16 and the rounded nonlinear receipt. A history whose
latest interval fails the tighter checks or gives different stored
quantities during replay requires recomputation from an earlier state.
The [physical device measurements](../benchmark/measurements/cuda_pec_endpoint_2026_12_27/README.md)
cover 48 compatible files, 15 refusals, a separate 256-bit reference
and the added cost on a shared GPU.

This constructor covers CIC, fixed or prescribed intervals, a single CUDA device and
elastic normal reflection at both plates. Other shape orders,
multiple contacts within one fine step, absorbing or thermal particle walls, and field damping
require separate implementations.

## Physical checks

The [capacitor experiment](../benchmark/measurements/cuda_pec_relativistic_2026_12_27/README.md)
compares two charged beams to independent proper-momentum equations.
The maximum field, velocity and position error fell with orders
1.998–2.000. The [device tests](../test/device/cuda_yee_em.jl) include
a charged turn at a plate and separate instantaneous and terminal
contacts. CUDA.jl 6.6.0 read the schema 1 and 2 histories from 6.4.1
and reproduced the next step. The measured cost of proper momentum
was 10–12% per step at 8 and 256 cells.

The [subcycle comparison](../benchmark/measurements/cuda_pec_relativistic_2026_12_27/subcycles/README.md)
reproduced the fine endpoints bit for bit and checked both plate
contacts in one interval. A failed second drift left the published
state unchanged. [Grouping the status reads](../benchmark/measurements/cuda_pec_relativistic_2026_12_27/subcycles/README.md#grouping-device-checks)
reduced downloads for four updates from 104 to 32 in separate calls
and from 111 to 39 with four subcycles. The opening data and proposed
drift positions must each pass checks before any kernel gathers from
them. The final checks include every closing kick and the full tally.
