# Resident periodic CUDA Yee electromagnetic PIC

`cuda_yee_em_stepper` couples kinetic particles to self-consistent Maxwell
fields on a single NVIDIA device. The default mover is nonrelativistic.
Set `relativistic=true` on Float64 grids for the relativistic Boris mover. For classical
particles, `boris_certificate=:particle` replaces the default bound on
a whole population with a forward error check on each particle. The solver supports
periodic D1/3V [Float32](#float32-particles-and-fields) and Float64,
signed mobile species, a fixed uniform background
charge, and nodal CIC, TSC or PCS with constant, linear or quadratic
face weights, respectively. Electric and magnetic fields
and all particle positions and velocities share integer time at completed
boundaries. The normalized units have `ε₀ = 1` and `μ₀ = 1/c²`.

```julia
using HybridPlasmaPIC
import CUDA

N, L, np = 64, 8.0, 128
host = ParticleSet{1,Float64}(np; q=-1.0, m=1.0)
load_lattice!(host, (0.0,), (L,), (np,))
fill!(host.weight, L / np)
host.v[2] .= 1e-3 .* sin.(2π .* host.x[1] ./ L)
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
electrons = ParticleSet{1,Float64}(map(dev, host.x), map(dev, host.v),
    dev(host.weight), dev(host.id), dev(host.tag), host.q, host.m)
st = cuda_yee_em_stepper((N,), (L,), electrons;
    c=1.0, dt=1e-3, background_charge=1.0)
init!(st)
step!(st)
budget = cuda_yee_em_host_diagnostics(st)
```

The example sets a small transverse current. The factory also accepts a
fixed ordered vector of populations. Each population can be empty and the
owner list must be nonempty. The [original population objects](../benchmark/measurements/cuda_yee_float32_2026_12_29/README.md)
remain bound, including after a changed-count load. A replacement object
sharing all the same arrays is rejected. Original q/m, order, timestep, grid and wave
speed are fixed. The default `shape=CIC()` is immutable. Pass
`shape=TSC()` for a quadratic nodal cloud or `shape=PCS()` for a cubic
nodal cloud with its corresponding staggered face coupling.

Pass [`current_correction=:longitudinal`](CUDA_YEE_CURRENT_CORRECTION.md)
to project the deposited face current before each Ampère update. This
option adds 12 to the uncorrected PIC schema numbers below and includes
the signed correction work in diagnostics.

## Float32 particles and fields

Use a Float32 length and `ParticleSet{1,Float32}` with ordinary CUDA
DeviceMemory leaves. Optional electric and magnetic seeds must have the
same precision. A grid may have up to `2^24` cells. Both classical Boris
certificates, all three shapes, synchronized subcycles and longitudinal
current correction are available.

```julia
host = ParticleSet{1,Float32}(8; q = -1, m = 1)
host.x[1] .= 0:7
fill!(host.weight, 1)
fill!(host.v[2], 0.125f0)
electrons = ParticleSet{1,Float32}(map(dev, host.x), map(dev, host.v),
    dev(host.weight), dev(host.id), dev(host.tag), host.q, host.m)
st = cuda_yee_em_stepper((8,), (8.0f0,), electrons;
    dt = 0.125f0, background_charge = 1, shape = TSC(),
    boris_certificate = :particle, subcycles = 2)
step!(init!(st))
```

The following precision choices apply to the Float32 state. Evolution
and its wide scratch arrays stay on the device.

| Stage | Arithmetic and storage |
|---|---|
| Grid and clock | The length, spacing, wave speed, fixed interval, fine interval, time and last duration are Float32. Both Yee factors round directly from exact rational expressions to Float32. |
| Particle coupling | Positions, velocities, weights, charges and masses are Float32. The chart uses the stored endpoint and spacing widened to Float64. Gather products and sums use Float64 and the final forces round to Float32. |
| Boris | The quotient, increments, rotation, intermediate velocities and particle error radii use Float32. The four-ulp bound uses the Float32 operation scale. The batch admission estimates errors in Float64 from Float32 reductions. |
| Drift | The exact Float32 velocity times interval fits Float64. Each marker carries a Float64 remainder to the next drift. The published Float32 endpoint sets the winding and both ends of the current path. |
| Charge and current | The device computes each trajectory piece in Float64, accumulates all species with Float64 atomics and rounds each completed component to Float32. The macro impulse sums stored fine impulses in Float32. |
| Initial field | The staggered multiplier and cuFFT use ComplexF64. The mean is added in Float64 before rounding the field to Float32. The integer reduction checks the mean of the stored Float32 values. |
| Current correction | The defect, prefix and reduction use Float64. The device checks the rounded Float32 face current against every original row and the mean. |
| Field advance | Each curl product and field update uses Float32, with the original ordering of both magnetic half steps and the sourced electric step. |
| Diagnostics | Explicit host snapshots preserve the stored precision. Kinetic, field, current-work and residual accounts use exact rationals of the stored operands. |

A wide gather, deposit, field or correction that cannot be stored as
normal Float32 or exact zero rejects the proposal. The requested initial
mean and the correction bound use `sqrt(eps(Float32))`. The
[charge replay bound](CUDA_YEE_CHARGE_REPLAY.md) still applies to the
Float64 atomic order, followed by a single monotone conversion at each node.

Float32 checkpoints add 48 to the corresponding classical numbers.
Schemas 49–54 and 61–66 use batch admission, while 73–78 and 85–90 use
per-particle certification. Every Float32 schema retains the opening
positions and the opening and closing drift remainders. The writer and
reader replay the trajectory and compare the final positions, velocities
and remainders bitwise. The two private Float32 position banks support
opening replay even for a batch. The extra Float64 storage is four grid
vectors shared by bootstrap and deposition and three displacement vectors
per population, or four with subcycling. Calling `init!` starts a fresh
trajectory with zero remainders.

[Float32 Yee tests](../benchmark/measurements/cuda_yee_float32_2026_12_29/initial/README.md)
cover all 24 schemas in both CUDA projects. At 4,096 cells with four
markers per cell, two subcycles and longitudinal correction, the
per-particle proof used 655,360 fewer device bytes than batch
admission. Its step downloaded 896 bytes through the instrumented
array APIs, compared with 1,152 for the batch policy. [Driver traces](../benchmark/measurements/cuda_yee_float32_2026_12_29/README.md#driver-traces-and-cost)
also showed one eight-byte upload per step in both policies.

## Stagger and charge conservation

Nodal arrays store `ρ, Ey, Ez, Bx` at `x_i`. Face arrays store
`Ex, By, Bz` at `x_i + dx/2` with the same array index `i`. There are
`N` entries per component, and the last face is also the left edge of
node one. For a node, the backward face derivative is
`DₓF[i]=(F[i]-F[i-1])/dx`. The forward node derivative at face `i` is
`(F[i+1]-F[i])/dx`.

For CIC, charge, gather and drift current use the same native periodic
cell coordinate and local fraction `f`. The two node weights are `1-f`
and `f`. Each face gather is constant inside the cell. An exact node
selects the cell to its right for the face gather. When `x/dx` rounds
to an integer `k`, the sign of the fused difference `x − k·dx`
determines the side of the plane for `Ex`, `By` and `Bz`. The two
charts give identical nodal weights at the rounded plane. Older
checkpoints with a saved orbit that used the wrong face can fail
trajectory replay and require recomputation from an earlier state.
A crossing drift is split at the node between cells. The integer wind is
applied to the lifted cell index, preserving the endpoint fraction.

Within a drift piece in cell `i`, from local fraction `a` to `b`, its
longitudinal electric impulse on that face is `q*w*(b-a)`. In exact
arithmetic on the represented geometry and the shared stored particle
charge factor, the following identity holds.

```text
ρ_new[i] - ρ_old[i] + (Ix[i] - Ix[i-1])/dx = 0 .
```

The two endpoint CIC weights change by opposite amounts, and the face
impulse adds the same signed change. At an intermediate node the two
successive piece endpoints cancel. The identity includes periodic seams.
The two transverse impulses use the half-kicked transverse velocity times
piece duration and the average of each linear nodal shape along that
piece. Durations are proportional to absolute piece length in the
represented logical drift. A stationary piece takes the whole step
with unchanged endpoint weights. All three impulses are stored before
Maxwell evolution. Finite Float64 products and CUDA atomic ordering
and, on Float32 grids, final narrowing introduce represented residuals
measured from the actual stored arrays.

For TSC, a particle uses the CUDA nearest-even node center `i` and signed
offset `δ ∈ [-1/2, 1/2]` from that node in cell units. The nodal charge
and transverse electric gather use weights
`((1/2-δ)²/2, 3/4-δ², (1/2+δ)²/2)` on nodes `i-1, i, i+1`.
The longitudinal electric gather and transverse magnetic gather use
`(1/2-δ, 1/2+δ)` on faces `i-1, i`. The discrete face divergence is
the negative derivative of the nodal cloud in cell units. The
longitudinal impulse is the signed logical sweep times the represented
particle charge and the average of the two endpoint face weights.
The transverse impulses integrate the quadratic nodal cloud along each
chart leg. For a linear factor with endpoint values `u` and `v`, its
squared mean over the leg is `(u² + u*v + v²)/3`. Each outer nodal weight
is half this mean for its face factor. The center weight completes the
partition. A stationary drift uses its original weights for the full step.

Each signed center crossing splits at the two representations of the
same half-node. The adjacent charts give identical endpoint nodal and
face weights after indices are wrapped. A zero-length leg at an exact
tie contributes zero impulse. The same discrete continuity identity
applies in exact arithmetic, including periodic seams and coincident
wrapped stencil entries on a two-node grid. Native coordinate rounding,
products, accumulation and final storage determine the measured residuals.

### PCS trajectory coupling

For a particle in the floor cell `i`, use its local fraction `f` and
`l=1-f`. The four weights on nodes `i-1, i, i+1, i+2` and the three
weights on faces `i-1, i, i+1` are

```text
S = (l³, 1+3l(1+fl), 1+3f(1+fl), f³) / 6
F = (l²/2, 1/2+fl, f²/2)
```

Charge and the transverse electric gathers use `S`. The longitudinal
electric and transverse magnetic gathers use `F`. The derivative of a
node weight is its preceding face weight minus its following face weight.
On each represented piece the longitudinal impulse uses the signed sweep
times the mean face weights. The transverse impulses use the elapsed
piece fraction times the mean node weights. Each mean uses the normalized
Simpson rule on the two endpoints and midpoint, which is exact for these
polynomials in exact arithmetic.

The floor chart splits a crossing at the intervening node, including at
the periodic seam. The limiting nodal and face weights match the adjacent
chart after wrapping. Coincident stencil entries on a small grid both
contribute. The represented path keeps the drift orientation. Native
rounding and atomic order contribute to the measured continuity residual.

## Initialization and coupled step

Supply finite optional device `E` and `B` tuples. Longitudinal `Bx` must be
constant. Initialization deposits the loaded charge, keeps the seed
transverse fields and magnetic field, and constructs the initial `Ex`
from the periodic backward divergence. The bootstrap uses a resident
cuFFT inverse multiplier `dx/(1-exp(-im*θ))` on every nonzero mode. The
even-grid Nyquist is included with real multiplier `dx/2`. Only the
charge DC mode is projected. The raw stored charge preserves the fixed
background and the full charge deposit, and diagnostics expose its
mean. `mean_electric_x` supplies the initial uniform field.

For exactly uniform stored charge the solver sets every face to the
prescribed mean. When the densities have one sign and their magnitudes
are within a factor of two, it subtracts the minimum density in the
device workspace before the transform. This subtraction is exact and
keeps a large constant component from obscuring small variations on
[odd grids](../test/device/cuda_yee_dc.jl). A checkpoint at step zero or
one from a previous version can fail the bitwise seed check if its
original transform produced different face values. Reinitialize those
trajectories from the original particles and transverse fields.

When the prescribed mean is nonzero, the solver sums the stored longitudinal
field in signed integer bins on the device. Initialization and replay
of the initial field require relative error at most `sqrt(eps(T))` for field type `T`
in that mean. This catches loss of a small imposed field against a
large alternating charge, which a local Gauss check cannot see.
The reduction transfers 90 Int64 values on that boundary. A previous
record carrying an unresolved seed can fail replay. Subsequent steps
evolve `Ex` through Ampère's law, including its mean.

Starting with synchronized fields, the first Boris half kick uses
the loaded magnetic and electric interpolation. Candidates drift
with their half-kicked velocities, wrap, deposit the new charge and
the actual trajectory impulse, and then advance the fields by
magnetic half, sourced electric full, magnetic half. The sourced
electric row is `E_new=E_old+h*c²*curl(B_half)-I`. The second Boris
half kick uses the new actual fields and positions. A failed candidate
publishes no fields, particle phase, impulse or clock.

The constructor checks both `h*c/dx < 1` and `2αβ < 1` with
α and β the independently rounded magnetic and electric factors
`h/(2dx)` and `h*c²/dx`. The second test applies even with one
interval. The [Nyquist example](../benchmark/measurements/cuda_yee_replay_2026_12_27/README.md)
shows why the exact physical inequality alone is insufficient.
The kernel requires finite native coefficients, signed normal or
zero charge and strictly less than half a cell
of physical displacement along each accepted drift. A represented path
can cross at most one checked cell interface for CIC or PCS or one checked
nearest-node chart interface for TSC. When a grid coordinate is required,
a positive position whose quotient by `dx` rounds to zero is unresolved.
Its weighted charge at the adjacent node can still be normal, including
on a PEC grid. Represented TSC and PCS paths must
follow the drift direction. These conditions limit the supported native
integrator. Unsupported range or native Boris certification rejects
the transaction. The implementation keeps
particle and field arrays resident throughout initialization and
evolution. Synchronized scalar controls and reductions are used.
Full host transfers occur in explicitly requested diagnostics,
snapshots and persistence.

## Per-particle Boris certificate

Use `boris_certificate=:particle` to combine the matched gather with
a classical half kick. This is useful when a single bound over all
velocities and forces rejects a population with widely varying scales.
The default `:batch` policy and its rejection criteria are unchanged.
The two policies use the same native arithmetic. No CPU completion
or repair occurs after a failed device check.

Each native intermediate carries an absolute bound on its distance
from the exact expression on the represented inputs. The charge and
mass start as separate exact inputs. For addition a TwoSum residual
augments the sum of the two incoming radii. For a multiplication
a b, with radii r and s, the new radius bounds the product rounding
residual plus |a|s + |b|r + rs. For q = RN(a/b), it bounds
(|a − q b| + r + |q|s) / (|b| − s). A nonpositive denominator
bound rejects. Directed fused multiply-add instructions bound the
residuals, and the radius arithmetic rounds outward.

The maximum of the absolute input velocity components and the
lower bounds on the absolute electric kick components is a lower
bound on the exact Euclidean operation scale. Its binade sets a
four-ulp limit per output component. The native range check also
applies. Every component must lie strictly inside the nearest
overflow midpoint even at the edge of its error interval. In
particular, four ulps alone would allow two separately lost
electric increments at the largest finite speed.

Cartesian coordinates at the opening of the last macro interval
are retained to replay each synchronized substep on restore. The
periodic D1 Float64 schemas are 25–27 for CIC, TSC and PCS, 28–30 with
subcycles and 37–42 with longitudinal current correction. Choosing
a different certificate on restore is an error. This policy does
not apply to relativistic motion or conducting plates.

[Device measurements and exact checks](../benchmark/measurements/cuda_implicit_equal_error_2026_12_27/README.md)
include mixed-speed trajectories, current and Maxwell equations,
checkpoint damage and a common charged-wave error budget for the
explicit and implicit solvers.

## Relativistic particles

```julia
st = cuda_yee_em_stepper((N,), (L,), electrons;
    c=1.0, dt=1e-3, background_charge=1.0, relativistic=true)
```

All populations share the configured light speed `c`. Public velocities
are physical velocities at the synchronized field time. The device
checks three-component subluminality on loaded, half-kicked and accepted
velocities. The represented squared speed ratio must stay at or below
`1-16eps(Float64)`, which gives a margin for the rounding of the three
divisions, squares and additions. Faster admitted particles use a
conditioned Lorentz gap from the original power-of-two scaled velocity
components and their square residuals. Unresolved motion rejects the
whole candidate.

For each Boris half kick, the kernel converts physical velocity to
normalized proper velocity `u=γv/c`. It adds the first electric increment,
uses `t=(q*δt/(2m))*B/γ₋` for the proper-velocity magnetic rotation,
and adds the final electric increment before converting back to physical
velocity. Here `δt` is the duration of that half kick and
`γ₋=sqrt(1+|u₋|²)`. The electric increment in these units is
`q*δt*E/(2m*c)`. The coefficients are rounded from the original stored
charge, mass, interval and light speed. Normal or zero native
intermediates are required for the force and rotation products.
The loaded field gather and drift shape are the same as for the default
mover. Drift and the longitudinal and transverse trajectory currents
use the resulting half-kicked physical velocity. Zero-charge markers are
ballistic, with the same physical speed and drift admission.

CIC, TSC and PCS support fixed synchronized subcycles with this mover.
Relativistic checkpoints use schemas 7–9 for one step and 10–12 for
subcycles. They also store the preceding accepted positions. Restore
replays the latest particle kicks and wrapped trajectories against the
recorded opening, intermediate and closing fields and compares their
final positions and velocities bitwise. Maxwell replay uses the stored
current impulses. The restore does not require bitwise reassembly of
atomic charge or current deposits. Diagnostics use physical relativistic
kinetic energy and momentum from the stored velocities and compute the
signed kinetic change before final rounding. The field and source-work
diagnostics keep their stated staggered definitions.

## Fixed synchronized subcycles

Set `subcycles=4` to publish one macro step after four coupled Boris–Yee
steps. `dt` is the macro interval. The fine interval must be positive,
normal at the clock precision, and divide the represented macro interval exactly. The
Maxwell CFL and half-cell drift limit apply to each fine interval. All
populations use the same cadence, and the second Boris kick closes each
fine interval before another begins. Every fine Maxwell advance uses the
current integrated over its own trajectory. All candidates stay on the
GPU and only the closing macro boundary publishes.

The clock and step count advance at the macro cadence. The saved
macro impulse adds the represented fine impulses in chronological order.
Diagnostics also report the maximum difference between that aggregate
and the exact sum, the worst fine continuity and longitudinal Ampère
errors, and source work summed using the actual electric endpoints of
each fine stage. The additional memory scales with grid cells times
subcycles for the double-buffered latest field and impulse history, plus
one private alternate position and velocity per particle.

For the default Float64 mover, raw and archive schemas 4, 5 and 6 bind
subcycles for CIC, TSC and PCS. Macro and fine intervals must match on restore. The latest field and
impulse history replays each fine Maxwell advance before restore. The
particle state restores at the synchronized macro endpoint with no pending
fine steps. Hardware qualification includes fine-step equivalence,
rollback after a later fine stage fails, and raw/archive continuation.

## Diagnostics and persistence

The resident state keeps the prior accepted fields, particle
velocities and actual last current impulse. Snapshots retain those
arrays and the current integer phase. Diagnostics report the represented
Gauss residual after removing the raw mean, charge continuity error
and longitudinal Ampère rounding error. In represented arithmetic
the change of projected Gauss residual is the negative continuity
residual plus the divergence of the Ampère rounding error and any
change in represented mean charge.

Field and particle energies use the stored operands. The default mover
reports its exact rational kinetic account. Relativistic kinetic values
enter the work account as the exact rationals of their rounded physical
moments. Signed work
leaving the field through the actual current is

```text
W = dx * sum(I * (E_old + E_new)) / 2 .
```

The field energy change plus `W`, kinetic energy change minus `W`, and
total physical energy change are reported independently. The method
uses explicit splitting and finite arithmetic and does not enforce
discrete physical energy conservation.

With the default Float64 mover, single-step raw checkpoints and checksummed
archives use schemas 1, 2 and 3 for CIC, TSC and PCS. A restore must target the shape bound in the immutable
configuration. TSC and PCS diagnostics report `shape = :nodal_tsc_face_linear`
and `shape = :nodal_pcs_face_quadratic`, respectively. Records store signed
population configuration and provenance, current fields and particles,
prior fields and velocities, actual input impulse,
staggered bootstrap metadata and fixed integer clock. Changed-count
restore prepares complete ordinary DeviceMemory replacements on the
bound device before publication. On both the seed and the first step it
[reconstructs the initial longitudinal field](../benchmark/measurements/cuda_yee_origin_2026_12_27/README.md)
from opening charge and the prescribed mean. The [same origin
tests](../test/device/cuda_yee_origin.jl) cover the original 24 schemas
and twelve with per-particle certification.
Before replacing either file, the [writers](../benchmark/measurements/cuda_yee_replay_2026_12_27/README.md#replay-before-writing)
run the same device checks as the reader, including the last trajectory
for schemas with opening positions. They use spare device arrays and
leave the accepted state in place. [Charge replay](CUDA_YEE_CHARGE_REPLAY.md)
checks the deposit at the closing positions and, for schemas with
opening positions, also checks the opening and intermediate fine stages.
Ordinary snapshots and diagnostics
omit the extra device replay.
The decoder checks the clock and replays
both magnetic half-steps and all three electric components from the prior
accepted fields and stored impulse. It restores the accepted physical
fields and velocities as stored. The PCS floor chart must resolve the seed
and every fine endpoint, including neutral markers. Both writers and readers
check the saved positions and replay each completed Maxwell step with the
native curl range checks. After a successful step or restore, refetch
the arrays from the state and populations because former published
buffers can serve as new scratch. Write access to those arrays during
state operations is outside the exclusive-use contract.

Kernel lowering, numerical propagation, restart, late-rejection and
resource acceptance require real NVIDIA execution. This implementation
covers one device, fixed-step periodic D1 and the stated shape and
resolved drift domain. Relativistic qualification should cover electric
acceleration, magnetic gyration, the speed margin, fine-stage rollback
and raw/archive continuation. Higher dimensions, collisions and
nonperiodic relativistic particle walls remain outside this model. For charged particles between conducting plates,
see [CUDA Yee PEC particles](CUDA_YEE_PEC_PARTICLES.md).

## Field-only Maxwell vacuum

Omit the population argument to construct a ready D1 Float64 vacuum on
the active CUDA device. The default boundary is periodic. The solver owns two transverse electric
and two transverse magnetic buffers for each of the accepted and candidate
states. It has no cuFFT plan or particle and current storage.

```julia
N, L, dt = 64, 1.0, 0.004
ey = [sinpi(2i / N) for i in 0:N-1]
vacuum = cuda_yee_em_stepper((N,), (L,); dt, E = (ey, zeros(N)))
step_maxwell!(vacuum, dt)
energy = cuda_yee_em_host_diagnostics(vacuum)
save_checkpoint("cuda-vacuum.chk", vacuum)
```

Pass a pair `E=(Ey, Ez)` at nodes and `B=(By, Bz)` at right faces. Seeds
may be ordinary Float64 CPU or DeviceMemory CUDA vectors on the bound
device. The constructor copies them and zero-fills omitted pairs.
`step!(vacuum)` advances by the constructor interval. A zero interval
validates the accepted fields and leaves the clock unchanged.

Use `boundaries=(:pec,)` for a stationary perfect conductor at each end.
Supply `N+1` electric nodes including both stored zero tangential endpoints,
and `N` magnetic cell centers. Both magnetic half steps use neighboring
electric nodes within the interval. The electric step uses the adjacent
magnetic cells at interior nodes and carries the zero wall values.

The magnetic half, electric full and magnetic half stages reuse the CUDA
Yee curl rows. With separately rounded `α = dt/(2dx)` and `β = dt*c²/dx`,
the constructor requires a fixed step below `maxwell_cfl(vacuum)` and
`2αβ < 1`. Each polarization has dispersion
`sin²(ω dt/2) = 2αβ sin²(k dx/2)`. Each stage checks its native
arithmetic before a buffer swap. The step leaves the physical arrays
resident and publishes accepted fields and clock together.

Host diagnostics report exact stored physical energies, component means,
effective wave speed squared `β/(2α)` and the modified field energy
`dx/2 * (Σ E² + β/(2α) * Σ B² - αβ/2 * Σ (D+E)²)`, where
`D+E[i] = E[i+1] - E[i]`. The quadratic expression is invariant for the
exact fixed-step map without damping or sources. Represented kernel
arithmetic can change it.
For PEC, `D+E` uses the `N` differences between successive physical nodes.
The electric mean is the normalized trapezoid mean with zero endpoints.
`outward_poynting_flux` reports the exactly zero physical power at both walls.

Raw and archive schemas 1 (periodic) and 2 (PEC) under the
`:cuda_yee_vacuum_d1` tag
store the transverse pairs, configuration, synchronized phase, clock and
runtime provenance. Restore checks the same configuration, replays the
fixed clock, and validates fields on the device before swapping them into
the accepted state. Fetch the published arrays again after each step or
restore. Propagation, restart, and range rollback still require NVIDIA
device qualification. PEC qualification should cover standing waves in
both polarizations, zero wall values, the modified quadratic and
same-runtime raw/archive continuation.

### Conductive layer on the PEC vacuum

Set `boundaries=(:pec,)` and pass a profile in the host layer's per-axis
format.

```julia
vacuum = cuda_yee_em_stepper((N,), (L,); dt, boundaries=(:pec,),
    conductive_layer=(cells=((8, 8),), peak_rate=((20.0, 20.0),), profile=:quadratic))
```

Each end uses a quadratic or cubic conductivity profile evaluated at the
electric nodes and magnetic cell centers. The constructor enforces
`dt*maximum(peak_rate[1])/4 < 1` and the vacuum CFL. Each step applies
the Cayley conductivity half step, the PEC Yee step, and the second
conductivity half step. The sampled factor `(1-r)/(1+r)` with
`r=dt*conductivity/4` is rounded once to Float64. All fields stay on the
device and all candidate stages complete before publication.

The `conductive_layer` diagnostic measures physical field energy
`dx*(Σ E² + c² Σ B²)/2` at each of the four boundaries. The two
`last_losses` are the drops across the damping half steps, and
`last_vacuum_defect` is the signed physical energy change across the
intervening Yee step in the source-free mode. Its cumulative identity is
`current_energy + total_loss - initial_energy = total_vacuum_defect`.
Source work and physical wall power are zero. The undamped scheme's
modified quadratic is available as a separate diagnostic.

Each binary64 square is split into exact base-`2^24` digits and reduced
on the device with Int64 atomic additions. The admission bound is at
most `2*(N+1)` contributions below `2^24` to any one bin. Only the
fixed-size integer receipt crosses to the host for energy accounting.
The diagnostic reports the exact maximum node and cell coefficient
errors separately. `last_materialization_bounds` and its cumulative pair
bound energy error due to coefficient rounding and field multiplication
rounding, respectively. Both use the physical energy of the inputs to
the two damping stages.

Raw and archived schema 3 carries the opening fields and signed energy
ledger. Both writers and readers replay the last two damping stages and the
intervening Yee update before publication. Future NVIDIA qualification needs profile
and energy comparison with the host layer, pulse attenuation, rejected
candidate rollback, and raw/archive split runs.

### Prescribed transverse current with the PEC layer

Set `prescribed_current=true` when constructing the PEC vacuum with an
active conductive layer. Pass `current_impulse=(Iy, Iz)` at each driven
positive step. These arrays contain the time integral of transverse current
density on the `N+1` electric nodes in units with permittivity one. The
electric stage subtracts each impulse once between the two conductive half
steps. The caller supplies the integrated values directly.

```julia
vacuum = cuda_yee_em_stepper((N,), (L,); dt, boundaries=(:pec,),
    conductive_layer=(cells=((8, 8),), peak_rate=((20.0, 20.0),)),
    prescribed_current=true)
step_maxwell!(vacuum, dt; current_impulse=(Iy, Iz))
```

Each component must be an ordinary Float64 DeviceMemory `CuArray` on the
bound device and context, with zero impulse at both PEC wall nodes and
normal-or-zero values everywhere. The owner copies it into independent
device storage. Input may be reused after the call completes. Omitting the
impulse gives a source-free step with the same conductive profile.

The signed source work is `dx/2 * Σ I·(E_before + E_after)`, using the
electric fields immediately before and after the central Yee step. Positive
work is energy transferred from the field to the prescribed current. The
owner reduces positive and negative binary64 product digits in separate
Int64 bins, with at most `4*(N+1)` contributions per bin of each sign.
Only reduced work and energy receipts and scalar control cross to the host
during ordinary stepping. The conductive losses retain their original
definitions, and the driven defect adds source work to the central field
energy change. The cumulative identity is
`current_energy + total_loss + total_source_work - initial_energy = total_vacuum_defect`.

Raw and archive schema 4 binds the driven policy and records the last
accepted impulse alongside the opening fields and ledger. Each writer and reader compares
the latest device replay's closing bits, conductive losses, and source work.
The caller supplies subsequent impulses after restart. NVIDIA qualification
remains due for both work signs, PEC rejection and rollback, exact work
receipts, and raw/archive continuation.

## Physical test coverage

The [NVIDIA tests](../test/device/cuda_yee_em.jl) passed 173 assertions on
each of CUDA.jl 6.4.1 and 6.6.0 with Julia 1.13.5 on one RTX PRO 4000
Blackwell. The tests integrate the shape functions on each trajectory
interval and use a separate staggered Maxwell update. They check the three
current stencils, classical and relativistic motion, corrected fine steps,
PEC contacts, prescribed currents, conductive loss and restart. An
unsupported velocity batch and a later fine-step drift rejection each
preserved the published state. Scaling and the wider compatibility matrix
remain open.
