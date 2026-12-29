# Resident CUDA electrostatic PIC

`cuda_electrostatic_stepper` advances the periodic electrostatic
Vlasov–Poisson system on one NVIDIA device. Collisionless particles
can move in one, two or three periodic dimensions, with three velocity
components, Float32 or Float64 storage, and matched NGP, CIC, TSC or
PCS scatter and gather. The solver accepts a uniform fixed background
charge and ordered positive, negative and neutral mobile species.
For classical particles choose a homogeneous velocity bath, cell-local
Coulomb scattering, finite pair supply or cold neutral photoionization.
Both velocity sources can act together with the
[bath first](#bath-followed-by-coulomb-scattering) or
[scattering first](#coulomb-scattering-followed-by-a-bath). A bath can
also [precede finite pair creation](#bath-before-pair-creation).
Collisionless proper
velocity is available with signed charge bins. The D1 Float64 CIC and TSC
solver retains its own proper-velocity path.
The CUDA extension owns device fields, cuFFT plans and candidate particle
storage.

```julia
using HybridPlasmaPIC
import CUDA

N, L, np = 64, 2π, 128
p = ParticleSet{1,Float64}(np; q=-1.0, m=1.0)
load_lattice!(p, (0.0,), (L,), (np,))
fill!(p.weight, L / np)
p.v[1] .= 1e-3 .* sin.(p.x[1])

dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
electrons = ParticleSet{1,Float64}(map(dev, p.x), map(dev, p.v),
    dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
st = cuda_electrostatic_stepper((N,), (L,), electrons;
    dt=1e-3, background_charge=1.0, shape=TSC())
init!(st)
step!(st)
budget = cuda_electrostatic_host_diagnostics(st)
```

This model uses electric units with normalized permittivity one. The caller
selects a timestep to resolve the plasma oscillations and particle
transport. The example supplies no general stability or accuracy bound.

## Cartesian collisionless motion

Native Cartesian NGP now resolves [physical midpoints](../benchmark/measurements/cuda_waterbag_2026_12_30/midpoint/README.md)
before assigning the nearest node. Older NGP records lacking the
`ngp = :physical_midpoint` configuration entry keep their original
rounded-quotient rule during restore and continuation. This change
does not alter the compensated coordinate policy.

A nonzero [CIC displacement](../benchmark/measurements/cuda_explicit_cic_2026_12_29/README.md) that vanishes
in the cell coordinate can still carry ordinary charge. The solver
rejects that stencil before publication. Finite pair replay also
checks the quotient when reconstructing charge. Each charged half kick also rejects
a nonzero weighted field sample lost to zero before the charge-to-mass
factor can act. For example, with a CIC weight of 2⁻⁵⁴⁰, a field of
2⁻⁵⁵⁰/π and q/m = 2⁵⁵⁰, the Float64 sample vanishes even though the
acceleration is 2⁻⁵⁴⁰/π. A rejected kick leaves the accepted state intact.
Both charge sums and the force use the same
[PCS outer weights](CUDA_CARTESIAN_HYBRID.md#tensor-weights-close-to-underflow).
A Float32 tail can be smaller than the smallest positive Float32
number before multiplication and still contribute normal charge.
Neutral markers skip the electric gather in both half kicks. They
still drift and participate in any configured endpoint sources.

The particle, length and field types must agree. Use the vector of
device populations or a single population. In D2 for example,

```julia
n, L = (16, 8), (2f0, 1f0)
p = ParticleSet{2,Float32}(prod(n); q=-1f0, m=1f0)
load_lattice!(p, (0f0, 0f0), L, n)
p.weight .= prod(L) / prod(n)
p.v[2] .= 0.01f0 .* cospi.(2f0 .* p.x[2])
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
e = ParticleSet{2,Float32}(map(dev, p.x), map(dev, p.v),
    dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
st = cuda_electrostatic_stepper(n, L, e; dt=1f0/64, background_charge=1,
    shape=PCS())
init!(st)
step!(st)
s = cuda_electrostatic_host_snapshot(st)
```

By default D1 Float64 CIC and TSC retain their existing schema family and
`fields.Ex` interface. Other default cases use
`:cuda_electrostatic_cartesian` schema 1 without a source or schema 2
with a velocity bath. [Cartesian Coulomb scattering](#cartesian-coulomb-scattering)
uses schema 6 with the default sum. Device fields and detached
snapshots have `fields.rho` and a three-tuple `fields.E`. Inactive
components are zero. Velocity Verlet first gathers the electric field,
kicks for half the fixed interval and drifts. After depositing the
new charge it solves for the new electric field and finishes the kick.
A successful advance replaces all position and velocity arrays.
Reacquire references after a step, initialization or restore. Float32
stores the low part of each new coordinate as a Float64 displacement.
Only the next drift adds it back. Checkpoints carry this displacement
and check its rounding interval, including the periodic seam. The
[short-flight tests](../benchmark/measurements/cuda_cartesian_turns_2026_12_27/README.md#a-short-flight-through-the-seam)
include a signed gap of 2⁻⁷⁰ lost by direct addition in Float64.
A [Float32 midpoint](../benchmark/measurements/cuda_cartesian_turns_2026_12_27/midpoints/README.md) can
likewise depend on a term smaller than a Float64 spacing. The device
recovers addition errors at a tie, a stalled displacement or a lost
low word. Restore compares the remainder directly to half the spacing
on its side, with ties going to the even coordinate.

For displacements at least one period in magnitude, reduce the rounded
product and its fused residual before adding the position. This keeps
the opening coordinate even when the displacement spans 2⁵⁴ periods.
The [device trials](../benchmark/measurements/cuda_cartesian_turns_2026_12_27/README.md)
include both signs and precisions, complete and fractional periods,
and replay of 48 earlier files. A saved proper-velocity endpoint that
lost its original position can fail trajectory replay.

In schemas 1 and 2 each species scatters unsigned weights to a Float64 device grid.
The solver divides by cell volume and converts to field precision
before adding each signed charge contribution in population order.
A [3D cell](../benchmark/measurements/cuda_cartesian_volume_2026_12_29/README.md)
can have a normal volume even when the first two widths multiply to
zero, a subnormal or infinity. The constructor then rounds the exact
product of all three represented widths. For wavevector k the electric
multiplier is −i k / |k|². When this multiplier underflows, the kernel
combines its scale with the Fourier charge before rounding the field.
Nonzero components lost in the final field still fail. The odd
derivative sets an even axis's Nyquist component to zero. A mode
with another resolved component still contributes. The solver zeros
the electric field of the joint null modes and retains their charge.
Diagnostics give the exact mean charge of each joint parity class
in `projected_parity_means`. Subtract the corresponding class mean
at each node to compare the charge with the spectral divergence.
The usual DC mean is in `projected_mean_charge`.

The Cartesian and specialized D1 solvers guard against roundoff from
large projected modes in the forward transform. The device compares
each charge with the first value in its parity class. When the largest
difference is at most `sqrt(eps(T))` times the largest charge magnitude,
the solver subtracts the class reference where its magnitude exceeds
twice that difference. This subtraction is exact, and the removed
array belongs to the nullspace. Other classes are already small.
Both solvers reduce the maxima in blocks of 256 using the two FFT
buffers, keep the scale and threshold in two device scalars, and
project the source as it enters the forward FFT.
[Physical tests](../test/device/cuda_cartesian_extent.jl) compare the
input bits, including class boundaries, large magnitudes, short blocks
and a three-pass reduction. The stored charge, multipliers and
diagnostic means keep their original definitions.

Save and restore apply the same projection before comparing fields.
An older checkpoint whose field contains roundoff from a large projected
mode can fail the existing bitwise replay check.

Save and restore both repeat the deposition with bounds for Float64
atomic order, including repeated stencil visits on thin axes. Then
the solver checks every saved electric component bit for bit against
a fresh device solve of the saved charge. A changed transform plan
that breaks this check requires separate compatibility work. The
[physical checks](../benchmark/measurements/cuda_cartesian_electrostatic_2026_12_27/README.md)
cover all 22 Cartesian dispatches, changed counts, cross-runtime
continuation and performance. [Fusing the gather with each kick](../benchmark/measurements/cuda_cartesian_electrostatic_2026_12_27/README.md#gathering-into-a-kick)
removed three marker buffers per species and two status downloads
per step. All eight measured step medians decreased. The diagonal-wave mesh study passed
with 8 and 32 stratified particles per cell. Its one-particle
CIC continuum comparison remains outside the required order interval.
[Independent particle calculations](../benchmark/measurements/cuda_wave_controls_2026_12_27/README.md#one-electron-per-cell)
reproduced the second harmonic from deposition and gathering. With TSC
at the same loading, the position and velocity orders were 1.7254–1.8994
in both precisions across D1–3. A [plane calculation with cell crossings](../benchmark/measurements/cuda_cic_crossings_2026_12_28/README.md)
also matched both physical CUDA runs through 128 cells per side in
D1–3. Even after removing the time integration error, the largest
CIC errors in the reduced calculation fell only at first order
between 2,048 and 4,096 planes. The [exact sheet at compression](../benchmark/measurements/cuda_cic_crossings_2026_12_28/sheets/README.md)
has a finite CIC density discrepancy in every dimension. In the
extended physical TSC study the centred classical wave passed
through 128 cells per side. D1 missed both orders at 256 in
both precisions. Node-loaded proper TSC passed over 8–64 cells
per side. Signed CIC and TSC pairs matched independent discrete
trajectories on both CUDA.jl versions.

A [separate D1 refinement](../benchmark/measurements/cuda_cic_crossings_2026_12_28/sheets/sampling/README.md)
isolated the largest 256-cell TSC errors at markers that moved
only 0.062 cells. Sampling the density with one marker per cell
accounts for most of both errors. With 256 time steps, two TSC
markers per cell at the quarter points passed all 8–256 cell orders
in both precisions on both CUDA.jl versions. The 128-step position
order still missed on the last pair with that load.

In a separate [warm relativistic waterbag](../benchmark/measurements/cuda_waterbag_2026_12_30/README.md)
with cubic coupling, both physical CUDA releases passed 688
checks per release across one to three dimensions and both
precisions. Time orders were 2.0004–2.0131 and mesh orders
were 1.9093–2.0023 for the complex fundamental at unit time.
A D1 study with two blocks of 64 seeds measured noise exponents
of 0.495 and 0.533 for uniform proper velocities. The continuum
comparison follows both edges of the distribution. A separate
discrete model checks the particles, grid and signed energy
change. The three-dimensional Gauss measurement retains the
low part of its Fourier sums after two errors with direct sums.

## Signed charge accumulation

Set `charge_sum=:signed_bins` when large opposing contributions can
hide a small residual. This selects the Cartesian interface even for
D1 Float64 CIC or TSC. The particle shapes, background and field
projection are unchanged. This policy adds the signed, scaled Float64
stencil products and the background in integer bins before one
rounding to field precision. It removes order dependence in the sum.
It cannot recover bits lost in the weights, stencil or products.
The cost is persistent device storage of 448 B per node in Float32
and 720 B in Float64 in place of the default 8 B. The bin array must
fit the device index range. Marker count times the maximum stencil
visits per node, plus one, must be at most 2³⁸.

With signed bins the classical Cartesian family uses schema 3 without
a source, 4 with a bath, 7 with Coulomb scattering, 8 with finite
pair supply, 9 with photoionization, 11 with a bath followed by scattering
and 13 with scattering followed by a bath. A bath preceding pair
supply uses 14, or 15 for a bath preceding photoionization.
Pair supply followed by a bath uses 16 and photoionization followed
by a bath uses 17. Schemas 8, 9 and 14–17 always use signed bins, including when the
keyword is omitted.
Restore requires the same policy. Charge and electric fields replay
bit for bit. [Tests and cost](../benchmark/measurements/cuda_signed_charge_2026_12_27/README.md)
include a neutral cell that otherwise accelerated a tracer, direct
Fourier comparisons, 48 cross-version restores and measured copies.
The signed method was slower on one of the eight timing rows.

## Cartesian finite sources

Use the [pair supply](#finite-charge-neutral-pair-supply) or
[photoionization](#finite-neutral-photoionization) options with a
negative and a positive population of equal and opposite charge in
D1, D2 or D3. Set `charge_sum=:signed_bins` explicitly to select
Cartesian storage for D1 Float64 CIC and TSC. Omitting that keyword
there keeps the specialized D1 solver and schemas 21–24.

For example, start two empty populations on the same device.

```julia
T = Float32
mesh = (32, 16)
rows = map(1:2) do i
    p = ParticleSet{2,T}(0; q=2i-3, m=2i-1)
    device(a) = CUDA.CuArray{eltype(a),1,CUDA.DeviceMemory}(a)
    ParticleSet{2,T}(map(device, p.x), map(device, p.v),
        device(p.weight), device(p.id), device(p.tag), p.q, p.m)
end
st = cuda_electrostatic_stepper(mesh, (4f0, 2f0), rows; dt=1/64, shape=PCS(),
    photoionization=(hazard=2, capacity=2048, weight=1/256,
                     photon_energy=1.25, binding_energy=1, seed=729))
init!(st)
step!(st)
events = cuda_electrostatic_host_diagnostics(st).photoionization
```

The reservoir reserves space in the marker index and charge bin limits
for all future pairs. At each closing time the optical clock uses the
exact Float64 value of that represented time. Each axis has a separate
Philox counter. The two members receive the same position, with zero
initial Float32 displacement remainder. A coordinate rounded up to the
period wraps to zero. Marker weights and prescribed velocities round
directly from the supplied values to marker precision. Earlier runs
could round a high-precision input twice, first to Float64 and then
to Float32. A changed coefficient fails the restart configuration check.
Recoil speeds round down to keep within the photon energy budget.
For a [rational rate](../benchmark/measurements/cuda_bath_birth_2026_12_28/rounding/README.md),
the constructor rounds the exact quotient once. Rounding the numerator
and denominator separately could create an early pair or eliminate a
positive recoil. Bath and Yee coefficients use the same conversion.
A Float32 hybrid step also rounds directly from the supplied duration.

Only the old population receives the two kicks. Paired source rows
with identical represented coordinates cancel exactly during scatter.
Pairs that have separated and all original rows use signed deposition.
A growing step writes the proposed orbit directly into the enlarged
prefix, then publishes the fields, phase and arrays together. The
[copy comparison](../benchmark/measurements/cartesian_growth_2026_12_28/README.md#direct-writes-during-growth)
measured 69–71% less explicit device copy traffic during growth.
Reacquire all particle arrays after a birth. Starting another reservoir
requires a fresh solver.

Cartesian schema 8 saves `pair_source`. Schema 9 saves `photo_source`
with the phase and ordered lifetimes. Both readers check the reserved ID
range, initial prefix, represented clock, earlier batch caps and latest
births before replaying charge and fields. The live device inventory
also checks the ordered depths against their original neutral ordinals.
See the [physical GPU study](../benchmark/measurements/cartesian_growth_2026_12_28/README.md)
for growth at two scales, timing and sampling orders, rejection tests
and continuation across CUDA versions. A [coupled cold wave](../benchmark/measurements/cartesian_birth_wave_2026_12_28/README.md)
gave time orders 0.969–1.029 and mesh orders 1.883–1.894 on D2
Float32 and D3 Float64 TSC. This comparison isolates the current
response from cold births. Nonzero recoil needs separate validation.

## Bath before pair creation

Pass `source_order=:bath_then_birth` with `velocity_bath` and exactly
one of `pair_supply` and `photoionization`. For example, with two
resident populations of equal and opposite charge in negative then
positive order, use

```julia
st = cuda_electrostatic_stepper((7,5), (7f0,5f0), populations;
    dt=1f0/8, source_order=:bath_then_birth,
    velocity_bath=(frequency=(2,3), temperature=0.25, seed=557),
    pair_supply=(rate=40, capacity=12, weight=1/256,
                 velocity=(0.25,-0.5,0.125), seed=121))
init!(st)
step!(st)
d = cuda_electrostatic_host_diagnostics(st)
```

The populations present at the opening receive both field kicks
and the bath. New pairs enter at closing with no exposure during
their birth interval. The first bath draw for a new marker uses its
appended row and the next step's counter. The transfers in
`d.bath_source` exclude the new rows. The separate `d.pair_source`
or `d.photoionization` records the source contribution. A failed
update publishes neither the velocities nor the new pairs.

For active species, `bath_opening` saves the existing post-kick
velocities followed by the unmodified birth velocities. Both file
formats verify the tail against its source and replay the bath on
the prefix. Before a diagnostic, checkpoint or step, the device
also compares both the stored opening and the closing velocity
of each latest birth with the issued velocity. A damaged opening
would otherwise be lost at the next drift. See the
[physical CUDA controls](../benchmark/measurements/cuda_birth_bath_2026_12_29/prefix/README.md).
The reservoir fixes the bath epoch at zero. A first
eligible interval requires zero previous work and momentum. Both
zero and positive steps check the live history. The stepper tracks
prior eligibility from the original weights and accepted births,
and reconstructs it from the file on restore. The
[exposure study](../benchmark/measurements/cuda_bath_birth_2026_12_28/README.md) checks the decay of
each cohort, independent random draws, work, momentum, restart and
device transfers. Both source kinds work in one through three
dimensions with Float32 or Float64. Combining a finite source with
Coulomb scattering remains outside this order.

## Bath after pair creation

Set `source_order=:birth_then_bath` in the preceding example to apply
one complete bath update to a pair on its birth step. Both field
kicks and the drift still act only on the opening population. Insert
the neutral pairs at the closing positions. The bath then acts on
all positive-weight rows of active species. Its draw uses the
appended row and the current step counter. This order gives a
discrete endpoint impulse. A new pair travels no distance during
that interval.

The finite source records the issued velocity. The bath records
the additional work and momentum from that velocity to the value
stored in particle precision. For each active species,
`bath_opening` stores all velocities before relaxation, including
the issued tail. Before the next drift, the GPU reconstructs both
the issued velocities and the new rows' relaxed endpoints. On
restore it replays the full last bath. A change to the source
order requires a different schema.

In the [constant injection study](../benchmark/measurements/cuda_birth_bath_2026_12_29/README.md)
the two orders bracketed the continuum mean velocity under cold
drag. Over 8 to 64 steps the successive orders were 0.969–0.993
for immediate relaxation and 1.007–1.030 for delayed relaxation.
This test used exactly neutral pairs and zero field. Checks with
a nonuniform field compare the stages of the split separately.
Both compositions require classical velocities and exclude
Coulomb collisions.

## Cartesian proper velocity

In the D2 example above, add `relativistic_c=1f0, charge_sum=:signed_bins`
to the constructor. This selects Cartesian schema 5 for all shapes in
D1–3. It requires a positive normal light speed and no particle sources.
D1 Float64 CIC and TSC with only `relativistic_c` keep the
[specialized D1 path](#relativistic-proper-velocity-stepping).

Supply physical velocities with |v| < c. Initialization forms u = γ v
at grid precision, then sets the public velocities to v(u) =
u/√(1 + |u|²/c²). The round trip can change low bits. Each half
kick adds q E Δt/(2m) to u. The opening kick supplies v(u) for a
full periodic drift. The closing kick uses the new Poisson field.
The device checks the represented velocity vector against the light
sphere after both kicks. A step that rounds onto it fails before any
change to the accepted state. The uniform background and projection
rules above still apply.

In the `:synchronized_proper_integer` phase `proper` holds the three
components of u for each species. After a step, `previous` holds
the opening positions, u and any Float32 displacement tails. Save
and restore reconstruct the opening field and repeat both kicks and
the drift. They verify the coordinates, tails, u, public v and final
fields bit for bit. The checked interval starts at the last opening.
The file does not carry every previous trajectory.

Host diagnostics add `particle_momentum` from the exact weighted sum
of m u. `kinetic_energy_bounds` enclose the sum of m w |u|²/(1+γ)
using integer square roots and outward rounding. The reported
`kinetic_energy` is their midpoint. `total_energy_bounds` include
the grid energy. [Relativistic sheet tests](../benchmark/measurements/cuda_cartesian_proper_2026_12_27/README.md)
measured time orders of 1.967–2.011. TSC mesh refinement passed
at 16–64 cells. Fourteen coarser order checks remain outside the
original limits. In a [separate loading study](../benchmark/measurements/cuda_cartesian_turns_2026_12_27/README.md#the-original-fourteen-misses),
two strata per axis gave orders of 1.7346–2.0274 over 8–32 cells per
axis. An [independent harmonic calculation](../benchmark/measurements/cuda_proper_harmonics_2026_12_28/README.md)
reproduces the seven coarse misses in each precision. On the
parallel D1 sheet the second harmonic shifts the position order
below 1.7. In D3 the sampled linear response already misses all
six limits. Both CUDA.jl versions continued all six raw and archive
restart cases bitwise after accounting for the two package version
strings. Half-step velocity conversion and drift share a
kernel to avoid rereading the three temporary velocity components.

## Cartesian velocity bath

All four shapes and both storage precisions in D1–3 accept
`velocity_bath=(frequency=ν, temperature=θ, seed=seed)`. In the D2
example above, add this keyword when constructing the stepper.
The [bath convention](#prescribed-velocity-bath) gives the map,
normalizations and Philox counter. The map acts on all three velocity
components after the two field kicks. The source leaves the accepted
positions, Float32 displacement remainders and electric fields unchanged
for this step. A later drift uses the new velocities.

The device computes the bath map with Float64 coefficients and normal
draws. It rounds the result to the particle type before computing
mass-weighted impulse and kinetic work. A nonzero result lost to zero
or rounded into subnormal storage, a nonfinite sample or a rejected
transfer discards the complete proposal. Each active species keeps two
additional triples of velocity buffers and a four-Float64 transfer
buffer. The old witness is spare space after publication. Each
nonempty active species returns one 32-byte transfer and bounded
status data. Inactive species retain the field update and have empty
bath buffers.

Cartesian schema 2 or 4 includes `bath_source` and `bath_opening`. After
a positive step the latter stores the pre-bath velocities by species.
It is absent as a physical history at initialization (`nothing`).
Save and restore recompute the last draws and transfers on the
device and require exact agreement with both the accepted velocities
and the last ledger entries. Each step also checks the live bath
receipt against the one published at the preceding boundary. This
prevents a changed total from entering the cumulative history as
the previous replay witness is retired. Restore checks the cumulative
arithmetic
but cannot reconstruct earlier baths from this single witness. Step
addresses are row-based, so reordering particles changes future draws.

The [damped wave and temperature study](../benchmark/measurements/cuda_cartesian_bath_2026_12_27/README.md)
compares endpoint splitting with an independent continuous-time solve.
The production update is first order when the source is present. A
separate experiment with half-drag corrections at the ends of the
measurement interval tests a symmetric composition for zero temperature.

## Bath followed by Coulomb scattering

Pass both source configurations with `source_order=:bath_then_coulomb`.
The choice is explicit because the two maps generally do not commute.
The default still rejects two sources. This combination selects the
Cartesian solver even on a D1 Float64 CIC or TSC grid. It has three
electric arrays in `fields.E`. It uses Cartesian checkpoint schema 10
for ordinary deposition and schema 11 with signed bins.

```julia
st = cuda_electrostatic_stepper(n, L, species;
    dt = 1 / 64, shape = CIC(), charge_sum = :signed_bins,
    velocity_bath = (frequency = 4, temperature = 3 / 8, seed = 871),
    coulomb = (gcoeff = 0.5, u_floor = 1 / 8, seed = 872),
    source_order = :bath_then_coulomb)
init!(st)
step!(st)
report = cuda_electrostatic_host_diagnostics(st)
```

1. Velocity Verlet completes both field kicks. The new positions fix
   the charge, field and collision cells.
2. The bath acts on its active species. Its transfer is measured
   against the rounded intermediate velocity. Inactive species keep
   their field result.
3. The Coulomb self stage and any cross channel use those intermediate
   velocities. The Philox families are distinct. The initialization
   epochs and accepted step clocks must agree.

`report.bath_source` and `report.coulomb_source` separate the two
transfers. The exact work and momentum in the latter span only the
Coulomb maps. On an overlapping population, `bath_opening` retains the
field endpoint and `coulomb_source.before` retains the bath endpoint.
Buffer roles change only after all stages succeed. A raw or archive
read must reproduce each intermediate and final velocity and both
latest receipts on the GPU before publishing the restored state.
The two openings do not contain the full history of earlier draws.

[The two-rate study](../benchmark/measurements/cartesian_coulomb_2026_12_28/charged/ordered/README.md)
checks the moment equations, reversed source order, field coupling,
time refinement, transfer volume, late failure and restart. Its
specific physical law uses the speed floor throughout the sample.

## Coulomb scattering followed by a bath

Set `source_order=:coulomb_then_bath` in the example above. Velocity
Verlet again fixes the closing cells and fields. The self collisions
and optional cross channel now use the velocities from the final electric
kick. The bath acts on the rounded velocities after scattering. A species
with only one active source receives that source directly after the kick.

For a species active in both maps, `coulomb_source.before` stores the
velocity after the field kick and `bath_opening` stores the velocity
after scattering. The exact work and momentum in `report.coulomb_source`
end at that intermediate velocity. The bath transfer starts there and
ends at the public velocity. Neither update is published if either fails.

Cartesian schema 12 uses the default deposition and 13 uses signed bins.
A restart requires the same order and deposition policy. Save and restore
replay both maps and check the latest transfers and velocities.

[The two-order study](../benchmark/measurements/cuda_endpoint_order_2026_12_28/README.md)
measures the angular relaxation at four step sizes, warm-bath energy,
cross-version restart and synchronized transfer volumes. It covers
D1–3 at both precisions on one NVIDIA GPU.

## Cartesian Coulomb scattering

Select exactly one of the [prescribed](#resident-cell-local-coulomb-scattering)
or [physical](#physical-rates-from-the-closing-cell) Coulomb laws.
The Cartesian solver accepts both precisions, one to three periodic
axes, three velocity components and all four shapes. A nonzero self
rate activates its population. Optionally add one cross channel with
disjoint matches or cyclic reuse. The physical law uses cyclic reuse.
A bath may precede or follow scattering under the explicit source orders above.
Growth and proper-velocity policies exclude these random kicks.

```julia
# Use a population of resident ParticleSet{2,Float32} rows.
st = cuda_electrostatic_stepper((64,32), (8f0,4f0), rows;
    dt=1f0/128, shape=TSC(), charge_sum=:signed_bins,
    coulomb=(gcoeff=0.25, u_floor=1/32, seed=427, weight_policy=:stochastic))
init!(st)
step!(st)
scattering = cuda_electrostatic_host_diagnostics(st).coulomb_source
```

The second electric kick precedes the collision. Each represented
closing coordinate divided by its stored width in grid precision
selects a zero-based cell by flooring. A rounded upper face selects
the last cell. The Float32 drift remainder stays with the next drift.
Cell numbers start at one and run fastest in the first coordinate.
Sorting a cell and row key restores the same order before each
Philox shuffle. Step, initialization epoch, species and cell address
the draws. Changing row order changes the stream. A zero step does
not consume it. A new initialization starts the next epoch.

The physical rate divides by every cell width with separate
mantissas and exponents. The variance switch excludes the uncertainty
interval (64 + 4D) ε₆₄ around one. Rotations use Float64 and the
stochastic weight decision uses the stored weight precision. A self
pair publishes to the proposed velocity in marker precision after
each event, including within the three half-rate events of a triplet.
In a reused cross pair the smaller population's row stays in Float64
through its sequence of partners and rounds once at the end.
The larger rows each round after their single visit. Transfer sums
use the stored velocities at each stage boundary, including this
rounding. The host diagnostic independently differences exact
represented momenta and energies across the entire collision stage.
A failed conversion or transfer leaves the accepted state unchanged.

With scattering alone the Cartesian integrator writes schema 6 with ordinary deposition and
7 with signed bins. A separate vector triplet preserves the last
pre-scatter velocities of each active population. Inactive populations
store `nothing`. A save or restore regenerates the permutations,
velocities and latest stage receipts on the device. A fresh destination
can start empty. The configuration must match, including the precision,
cell rule, weight policy and all source coefficients. Other Cartesian
schemas and the original D1 family keep their prior layouts.

When two equal-size species match every particle without reuse,
their cell populations agree throughout the corresponding intervals.
If both self channels are active they contribute equal event and
triplet counts. A restore, step or write also checks which parities
the remaining self channels could supply. With cyclic reuse and both
self channels enabled, the two species must also be able to supply
the reported repeated visits from the same budget of self events and
triplets. The [count bounds and angular study](../benchmark/measurements/cartesian_coulomb_2026_12_28/charged/reuse_angles.md)
exercise both precisions. A [joint count table](../benchmark/measurements/cartesian_coulomb_2026_12_28/charged/ordered/joint/README.md)
checks the two cross populations together up to eight rows per side
and four earlier intervals. For longer histories a bounded sum test
excludes impossible numbers of visits. Additional active populations
are constrained by the remaining self counts. The
[minimum occupied cell count](../benchmark/measurements/cartesian_coulomb_2026_12_28/charged/ordered/joint/overlap/README.md)
also limits lost overlaps. In two cells with two rows per population
and both self channels active, matched visits and their self pairs have
the same parity across any number of intervals. Larger populations use
algebraic bounds. The receipts cannot recover unique cell
membership in earlier intervals. [Charged cells and restart
controls](../benchmark/measurements/cartesian_coulomb_2026_12_28/charged/README.md)
cover D1–3 in both floating-point precisions on both CUDA versions.

[The independent comparisons](../benchmark/measurements/cartesian_coulomb_2026_12_28/README.md)
cover the grid selection, Philox draws, self and cross laws, moments,
angular diffusion and sampling. The isolated-cell experiment measures
the angular law. It does not establish convergence of a collisional
shock or a multi-device decomposition.

The rest of this guide describes the specialized D1 Float64 paths.
The Cartesian implementation shares its collision laws with the
changes to geometry and rounding described above.

## Device map and periodic charge

The default `shape=CIC()` couples to two adjacent grid nodes.
`shape=TSC()` uses three consecutive nodes around the nearest grid node,
with ties to the even node in zero-based indices. All support nodes wrap
periodically. The scatter and both electric half-kick gathers use the
same represented stencil weights. On a two-node mesh, two support entries
can address the same node and both contributions enter the scatter and gather.

Each species deposits nonnegative number weights into its own number
density using a device atomic scatter. The number density is divided by the
represented cell width, multiplied by the signed species charge, and added
to the charge grid in population order. The raw grid includes the fixed
background. Atomic accumulation order can change roundoff.

For a nonzero resolved signed wavenumber, the resident Fourier solve uses
`Êₓ = -im*ρ̂/k`, with one normalization after inverse cuFFT. The periodic
electric field has no prescribed spatial mean. The zero mode of the charge
is projected from the solve, and the even-grid Nyquist mode is projected
because the centered real derivative has that null mode. Both values remain
in the raw charge grid. The diagnostics report the represented mean charge
and the signed coefficient of the alternating sequence `(-1)^(i-1)`.
The reported Gauss residual compares the stored electric derivative against
the charge after removing those two components. A nonzero reported charge
mode identifies the part of the represented source outside the solve.

Initialization solves from the loaded positions and retains the loaded
integer velocity. One positive step applies the first electric half kick,
drifts and wraps the candidate positions, deposits and solves at those
positions, and applies the second electric half kick from that new field.
Positions, all three velocity components and fields share integer time at
accepted boundaries. The field accelerates only longitudinal velocity.
The field-only configuration keeps both transverse velocity leaves in their
original device storage. Provenance leaves keep their original storage
throughout when the particle count stays fixed. A true zero timestep
validates the current boundary and leaves the state unchanged.

## Relativistic proper-velocity stepping

Set `relativistic_c=c` to select the collisionless relativistic D1/3V model,
with the same periodic CIC or TSC field solve. Use `c` in the same velocity
units as the three seed velocities.

```julia
st = cuda_electrostatic_stepper(
    (N,), (L,), electrons; dt=1e-3, background_charge=1.0,
    shape=TSC(), relativistic_c=1.0,
)
init!(st)
step!(st)
budget = cuda_electrostatic_host_diagnostics(st)
```

The seed `ParticleSet.v` is physical velocity and must have
`vx² + vy² + vz² < c²`. Initialization converts to `u=γ v` (proper velocity,
or momentum per unit mass) and publishes the physical velocity of the
represented proper phase. This conversion can round the seed velocities.
Each positive interval uses

```text
u_x^(1/2) = u_x^n + (q/m) E_x^n dt/2
x^(n+1)   = wrap(x^n + dt u_x^(1/2) / sqrt(1 + |u^(1/2)|²/c²))
u_x^(n+1) = u_x^(1/2) + (q/m) E_x^(n+1) dt/2 .
```

The transverse proper velocities are constant. The physical transverse
velocities change when the longitudinal kick changes the Lorentz factor.
The resident proper phase carries forward between steps. A timestep
reconstructs the public physical velocity from that phase, and admission
certifies strict subluminality of the represented velocity at the premises
of the drift and at the endpoint. Near the light-speed boundary the check
uses an outward bound on the original component squares. A velocity whose
represented norm cannot be certified below `c` rejects the proposal.

The relativistic spread deposits signed Float64 charge products through
integer bins, which makes the rounded nodal sum independent of atomic
arrival order. The diagnostic kinetic energy is the measured sum of
`w m c²(γ-1)` from the stored proper velocities, using a rationalized
mass-shell expression to avoid subtracting rest energy. The signed
`kick_work` is obtained from the accepted proper-momentum change across
both electric half kicks. Near reversal, the work depends on a small
sum of opposite signed proper velocities. If the magnitudes almost
cancel, the device adds the velocities before scaling. The
[ten reversal cases](../benchmark/measurements/cuda_null_modes_2026_12_28/README.md)
agreed within one ulp with a 256-bit energy calculation on each
tested CUDA.jl version. A saved step with the old inaccurate work
may fail exact replay. The ledger separates its rounding defect in
kinetic energy from the change in self-field energy. The total energy
change measures the explicit split scheme and arithmetic.

Raw checkpoints and run archives use the dedicated
`:cuda_relativistic_electrostatic_d1` schema 1. Restore binds `c`, shape,
grid, ordered species factors and fixed counts. It replays the latest
proper kicks, physical drift, fields and work on the destination device
before publishing either phase. At step zero it replays the Poisson
solve and admissible mass-shell state. The velocity bath, Coulomb and
particle supply policies require the nonrelativistic model.

## Finite charge-neutral pair supply

Choose two mobile populations ordered negative and positive, with equal
opposite charge and any positive masses. Use globally unique positive IDs
for the loaded markers. Both populations can start empty.

```julia
neg_host = ParticleSet{1,Float64}(0; q=-1, m=1)
pos_host = ParticleSet{1,Float64}(0; q=1, m=25)
device_particle(p) = ParticleSet{1,Float64}(map(dev, p.x), map(dev, p.v),
    dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
species = [device_particle(neg_host), device_particle(pos_host)]
st = cuda_electrostatic_stepper((64,), (2π,), species; dt=0.01, shape=TSC(),
    pair_supply=(rate=128, capacity=400, weight=0.01, seed=7,
                 velocity=(0.1, 0.0, 0.0), birth_limit=8, tag=1))
init!(st)
step!(st)
budget = cuda_electrostatic_host_diagnostics(st).pair_source
```

The total domain rate is in pairs per unit time. At a positive accepted
boundary with represented time `t`, the cumulative number is
`min(capacity, floor(rate*t))`, evaluated using the exact represented rate
and time. The optional `birth_limit` caps each closing batch and defaults
to the reservoir capacity. The seed, velocity and tag default to zero.
The two markers of each pair use consecutive IDs above the original
global maximum. The source checks the entire reservation against UInt64
and device row capacity. Initialization checks global ID uniqueness on
the device and binds the loaded weights, IDs and tags. A source instance
has one initialized reservoir. Initialize a fresh state to start a new one.

The initial maximum ID and the accepted birth count determine the next ID.
Each pair receives a common uniform coordinate from a Philox counter keyed
by the pair's first ID and seed. The birth kernel runs on the device after
the completed Verlet step. It writes the prescribed common full-time
velocity, ready for the next native electric half kick. The closing charge
and electric field retain the elapsed interval's solution because the
newborns have equal opposite charge and identical represented stencils.
At future deposits each still-coincident source pair cancels before the
per-species atomic sums. Separated ions and electrons each deposit their
charge through the usual stencil and signed assembly.

The diagnostic reports latest and cumulative pair count, reservoir
remainder, supplied number per species, kinetic energy and momentum.
Pair insertion contributes zero grid charge and no electric-field energy
jump. The phase history advances only after both replacement populations
and device work are ready. Each birth batch can replace all particle leaves
and length-dependent scratch. Refetch live leaves after a step. Batches
use device-to-device copies for old rows and generate new rows on-device.
Pair supply can include the OU bath in either explicit source order.
It excludes Coulomb scattering.

## Finite neutral photoionization

Choose `photoionization` in place of the prescribed pair rate. It starts
with a finite uniform population of stationary neutral markers and a
prescribed, optically thin, monochromatic photon exposure. Charged products
use the same negative/positive population order, equal opposite charges,
fixed macroweight, shared ID namespace and endpoint insertion as the pair
supply.

```julia
st = cuda_electrostatic_stepper((64,), (2π,), species; dt=0.01, shape=TSC(),
    photoionization=(hazard=0.8, capacity=400, weight=0.01,
                     photon_energy=1.4, binding_energy=1.0,
                     seed=7, birth_limit=32, tag=2))
init!(st)
step!(st)
reaction = cuda_electrostatic_host_diagnostics(st).photoionization
```

`hazard` is a nonnegative ionization probability rate per remaining neutral
and unit time. Each neutral ordinal draws one independent Philox midpoint
uniform from a strictly open Float64 grid. Its represented optical lifetime
is `D=-log(U)`. The device sorts the lifetime table by `(D, neutral ordinal)`
once, then uses binary search at each requested boundary to select the new
portion satisfying `D ≤ hazard*t`. The comparison uses the exact product of
the stored hazard and boundary time, including a fused residual when the
rounded product equals the lifetime. Lifetimes at the same represented
value share the endpoint and use the ordinal to order the batch. A neutral
can react once. Charged IDs use its original ordinal even when reactions
occur out of that order. The endpoint clock, accepted inventory and source
counters advance together. A batch beyond `birth_limit` rejects before the
mover starts.

The prescribed photon energy is at least the positive binding energy
`I`. With reduced product mass `μ`, the ideal stationary-neutral recoil
has opposite momenta of magnitude `sqrt(2μ*(photon_energy-I))`. The
direction uses an independent symmetric six-axis quadrature in 3V. Its
equal axis probabilities and sign preserve the first two isotropic
angular moments. Photon momentum and neutral motion are outside this
stationary, nonrelativistic closure. The two represented speeds round
toward zero, and the residual excess energy and signed momentum appear
in the recoil-rounding receipts. At threshold both speeds are zero.

Each accepted event removes one neutral macroweight and absorbs one photon
per corresponding neutral. Its two products appear colocated after the
closing electric kick with their full-time recoil velocities. Birth leaves
the accepted field unchanged and adds no trajectory to the elapsed interval.
Diagnostics report
last and accumulated neutral number, mass and kinetic energy removed,
photon number and energy absorbed, binding energy, charged kinetic energy,
and the recoil rounding. The exact represented energy partition is
absorbed photon energy equals binding energy plus charged kinetic energy
plus recoil energy rounding. The model has no photon transport, shadowing
or recurrent neutral supply. Smaller `dt` resolves the placement of
ionization events in time.

Ordinary stepping reads only the two selected prefix counts from the
lifetime table. The lifetimes, selected births and charged motion remain
on-device. Initialization and explicit checkpoints store one lifetime
and ordinal per neutral marker.

## Prescribed velocity bath

Add a spatially uniform, stationary neutral thermostat to selected species:

```julia
st = cuda_electrostatic_stepper((N,), (L,), electrons;
    dt=1e-3, background_charge=1.0, shape=TSC(),
    velocity_bath=(frequency=0.05, temperature=2e-3, seed=0x42))
init!(st)
step!(st)
work = cuda_electrostatic_host_diagnostics(st).bath_source
```

`frequency` is a nonnegative inverse-time value or a tuple in species
order. `temperature` is the normalized bath energy `k_B T_b`.
For each positive-weight marker with rate `ν > 0` and species mass `m`,
the bath applies the exact constant-coefficient Ornstein–Uhlenbeck map to
the three accepted-boundary candidate velocities after the second electric
kick. In each component the new velocity is
`exp(-ν dt) * v + sqrt(-expm1(-2ν dt)) * sqrt(k_B T_b / m) * Z`, where
the `Z` are independent standard normal draws. The field step and bath map
are composed by endpoint splitting. The bath supplies or receives kinetic
energy and momentum. It is a prescribed reservoir without finite capacity
or reciprocal particle collisions. Positions and weights stay unchanged
during the bath, so the accepted charge and field solve remain valid.

The scalar factors use their represented Float64 values. Positive
attenuation and thermal noise scales must be normally represented.
For a positive subnormal product ν dt, the noise calculation takes
the square root of 2ν dt times temperature divided by mass, using
the original factors. The
relative correction from the exponential is smaller than the least
normal Float64. Earlier runs could round the subnormal product
before the square root and change the variance. A checkpoint with
a different noise coefficient fails the configuration check.
Zero-rate species and zero-weight markers receive no bath kick. A
zero-temperature bath applies drag and consumes no random draws.
For sufficiently weak cold drag, the represented attenuation rounds to one.
If every species with positive particle weight has unit attenuation and
zero noise, a restart must have zero bath work and momentum history.

Philox addresses the three draws by the bath seed, initialization epoch,
accepted positive step, species ordinal and one-based resident row ordinal.
The draw sequence is independent of kernel launch grouping. Restore preserves
row order. Explicit reinitialization starts a new epoch, and a failed step
keeps the same step address for retry. The bath supports at most 65535 species
and `typemax(UInt32)` positive steps per epoch.

`bath_source.last_work` and `last_momentum` give the kinetic energy and
three-component particle momentum changes from the bath alone. The
`previous_*` and `total_*` fields give the opening and closing cumulative
values. Each component is computed from scaled velocity differences and
summed in a fixed adjacent-row tree with round-to-nearest arithmetic.
[Shared-memory tiles](../benchmark/measurements/cuda_transfer_tree_2026_12_27/README.md) reduce
eight levels per kernel. At 1,048,576 markers this cut launches from
20 to three with identical work and impulse bits.
Species totals are added in order. A nonfinite Float64 ledger value rejects
the candidate. One packed energy and momentum record per active nonempty
species and bounded status data cross to the host during a step. The bath
adds two transverse candidate leaves and a transfer buffer per active
species.

## Resident cell-local Coulomb scattering

The [device statistics and restart study](CUDA_COLLISION_STATISTICS.md)
compares four seeded unequal-weight beams with their predicted scattering
moments. It includes adverse work scales, corrupted histories and the cost
of computing exact transfer diagnostics.

Set `coulomb=(gcoeff=1e-4, u_floor=1e-3, seed=0x42)` to scatter each
enabled population after the final electric kick. Supply a scalar
`gcoeff` or a tuple in population order. Zero coefficients leave those
self stages inactive. By default each enabled population requires uniform, positive
marker weights and its single bound mass. The collision stage keeps particle
positions and counts fixed, so the closing charge and electric field stay in
their accepted phase.

The device sorts unique keys from the represented closing cell and marker
row, then Philox shuffles each cell's contiguous segment. After the shuffle,
disjoint pairs mutate their own rows. An odd cell with at least three markers
uses three sequential half-variance pairs on its first triplet. Empty cells
and singletons have zero events. Shuffling and scattering use separate
Philox domains with the same seed, initialization epoch, accepted step,
population and cell. Each scatter event owns two fixed Philox blocks.

The equal-weight Takizuka–Abe law uses variance
`gcoeff*dt/max(relative_speed,u_floor)^3`, with Gaussian half-angle tangent
at or below represented variance one and an isotropic angle above it. The
two markers receive opposite changes about their common center of mass.
The ideal pair conserves energy and momentum. The `coulomb_source`
diagnostic reports attempted pair and triplet counts, signed represented
energy and momentum defects, and exact last changes from the saved
velocities. Native range failures reject the candidate before it is published.
Only counts, reduced transfers and status records cross to the host in
ordinary stepping.

### Physical rates from the closing cell

CIC and TSC in the nonrelativistic D1/3V solver also accept the
[local physical rate](LOCAL_COULOMB.md). For example, this policy enables
both self stages and one cross channel between two charged species.

```julia
coulomb = (
    coulomb_log = [3.0 4.0; 4.0 5.0],
    epsilon0 = 1.0,
    weight_to_number = 2.0,
    u_floor = 1 / 8,
    seed = 2026122601,
    weight_policy = :stochastic,
)
```

Supply a nonnegative scalar for all channels or a symmetric nonnegative
host matrix in species order. Zero charge or zero logarithm disables a
channel. At most one active off-diagonal pair is allowed. It always uses
cyclic reuse. Omit `weight_policy` for uniform, equal positive weights.
The physical policy excludes `gcoeff` and explicit `cross` settings.
Choose consistent units for the entire model. These constants convert
the **collision rate** only. The normalized Poisson solve and marker
charge deposition are unchanged. The transverse area is one.

For reduced mass μ and the supplied logarithm L, the variance is

```text
K = (q_a q_b)² L / (8π ε₀² μ²)
v = K dt weight_to_number max(w_a,w_b) C / (dx max(|u_a−u_b|,u_floor)³)
```

For self scattering use C = N−1 with N in the closing cell. Each edge of
an odd triplet gets half this variance. For cross scattering use
C = max(N_a,N_b)/r with r the actual encounter count of the smaller
list's marker. The constructor calculates the constant factor with
the CPU scaled arithmetic. The device binds the two weights, occupancy,
reuse and current relative speed at each encounter. The isotropic switch
is discontinuous. A native variance within `68eps(Float64)` of one
rejects the interval and preserves the preceding state. The CPU can
refine a borderline comparison at higher precision. The CUDA physical
policy does not delegate the event to the CPU.

The [beam and restart tests](CUDA_COLLISION_STATISTICS.md#physical-rate-beams)
check this normalization independently of the prescribed-rate input.

### One cross-species channel

Add `cross=(species=(1,2), gcoeff=2e-4)` within `coulomb` to scatter two
designated populations. Give the two indices in ascending population order.
The cross coefficient is a separate, positive prescribed rate prefactor for
a matched pair. It includes any physical charge, reduced mass, and density
normalization chosen for the run. Both populations must have nonzero charge
and by default share the same uniform positive macro-weight. Their physical masses and
signed charges may differ. To enable only cross scattering, set the outer
`gcoeff=0.0`.

Enabled same-species stages finish first. The device then separately shuffles
both cross lists within each closing cell using independent Philox domains.
It pairs corresponding slots up to the smaller occupancy. Each marker can
appear at most once in the cross stage. An empty list gives no pairs and
extra markers in a larger list retain their pre-cross-stage velocity. This
pair law uses the prescribed cross coefficient and the same speed floor and
angular distribution as the self stage. Its effective population relaxation
depends on the matched fraction.

Let `Δg` be the rotated relative velocity minus its opening value. With
physical masses `m_a` and `m_b`, the pair applies

```text
v_a' = v_a + m_b/(m_a + m_b) * Δg
v_b' = v_b - m_a/(m_a + m_b) * Δg
```

The ideal rotation conserves the pair's momentum and kinetic energy. The
actual device exchanges use the represented endpoints. The `cross` receipt
inside `coulomb_source` gives the designated indices, matched-pair counts,
and each population's signed last, opening and accumulated work and momentum
in that order. The outer rounded receipt describes the self stage. The
exact last diagnostic reductions cover both stages together. Cross scattering
keeps positions and particle metadata fixed. Native failures reject the
whole candidate, including its signed receipts and accepted step. The OU
bath remains a separate source choice.

### Cell occupancy reuse

Set `cross=(species=(a,b), gcoeff=..., pairing=:reuse)` to use every marker
in the larger list of each closing cell. A cell with one empty list has
no cross events. Each shuffled slot in the smaller list owns a chain of
larger-list partners with ordinals `slot + j*n_small` in zero-based indexing.
Those chains touch disjoint rows. Encounters within each chain apply in
increasing order, so each new encounter sees the smaller marker's velocity
after any accepted preceding update.

For this policy, `gcoeff` is the prescribed physical variance prefactor per
unit macro-weight before the cell occupancy correction. The numerator of
the event variance is

```text
gcoeff * dt * n_large * max(w_a, w_b) / actual_reuse_count
```

The actual reuse count is the number of partners assigned to that smaller
marker. The speed floor and the physical mass fractions remain in the
pair law. Scaled coefficients keep weight, occupancy and time ratios
separate until the angle calculation. Equal and stochastic weights
are both supported.

The cross report includes `pairing=:reuse` and counts one event per larger
row in an interacting cell. Each row contributes one signed transfer from
its stored velocity at cross opening to its stored velocity after its
final encounter. Independent Philox domains bind the reuse shuffles,
angle draws and stochastic acceptance decisions to the saved source clock.

### Unequal marker weights

Use `weight_policy=:stochastic` inside `coulomb` for positive normal
weights that vary within or between populations. The default `:equal`
keeps the earlier admission rules and checkpoint format.

For each event, including each sequential triplet kick, the lighter
marker takes its full physical velocity update. The heavier marker takes
its update with probability `min(w_a,w_b)/max(w_a,w_b)`. A rejected
marker keeps its pre-event bits. Equal weights update both markers.
Matched pairs use their prescribed coefficient. The reuse policy applies
the occupancy and weight factor above.
The acceptance rule changes the effective per-marker rate.

The expected weight receiving each partner's update is the smaller
weight. Ideal weighted energy and momentum therefore balance in
expectation. A single unequal-weight event can have a nonzero defect.
Counts include all attempts. The signed work and momentum receipts use
only the velocities that were stored. A separate [Philox domain](DEVICE_COUNTER_STREAM.md#marker-weight-decisions)
isolates acceptance draws from the permutation and angle.

## Admission and publication

The model requires a functional CUDA and cuFFT context, a periodic D1
Fourier grid, finite normally represented positive mass and timestep, and
normal or zero signed charges. The half-kick coefficient is rounded once
from the original represented factors `dt*q/(2*m)`. Device arithmetic
uses explicit round-to-nearest products and sums for force and drift.
Unsupported native range, deposition, interpolation, drift, wrapping or
Fourier scaling rejects the private candidate. This model has no host
arithmetic fallback.

Particle leaves are one-based, ordinary contiguous DeviceMemory CuVectors
on the same context and device. Each population can be empty within the
nonempty ordered owner list. Weights must be nonnegative and positions lie
in `[0,L)`. The object order and original charges/masses remain fixed.
A [replacement population](../test/device/cuda_explicit_owners.jl)
sharing every device array with the original still fails the identity
check. Reinstating the original object permits further operations.
The relativistic policy fixes counts. Nonrelativistic counts can change
on restore, on reinitialization without a pair source or at a pair birth. Scratch, fields and particle storage
roles are checked for independence.

Positive steps replace the resident longitudinal position and velocity
leaves and both public field leaves after synchronization. Relativistic species
and species with an active bath or Coulomb channel also replace both transverse
velocity leaves. Refetch these
leaves after mutation because earlier references may become scratch. The
operation restores the caller's context and stream before publication.
Expected validation and numerical failures leave the live fields, particles
and clock intact. Device/context loss or an asynchronous driver failure
can leave the device unusable.

The ordinary line solve checks one device status after scatter and
both transforms. The relativistic solve also checks signed charge
assembly. The [physical comparison](../benchmark/measurements/cuda_line_poisson_2026_12_29/README.md)
reports step times, allocation bytes and endpoint digests on both CUDA
versions. The particle and field arrays stay on the device. The explicit host snapshot
and diagnostics perform full transfers on request. The ordinary model reports exact reductions of the represented energy.
The relativistic policy reduces rounded particle and field contributions
in signed bins and transfers six scalar metrics. Neither method enforces
discrete total-energy conservation.

## Restart and qualification

`save_checkpoint(path, st)` and `archive_run(path, st; rng_seed=...)` write the
same ordinary host payload. Bare CIC uses schema 1 and bare TSC uses schema 2.
The velocity bath adds the configured coefficients, Philox seed and
accepted epoch and energy and momentum ledger in schemas 3 (CIC) and 4 (TSC).
The specialized D1 solver and the Cartesian solver both check the
live receipt against its published copy before a step or reinitialization.
The [small-exposure measurements](../benchmark/measurements/cuda_bath_birth_2026_12_28/README.md#thermal-variance-marker-precision-and-published-transfers)
cover the coefficient and the live-state checks.
The self Coulomb stage uses schemas 5 and 6. Schemas 7 and 8 add the cross
policy and separate per-population receipts. Stochastic weights use 9 and
10 for self only, or 11 and 12 with a matched cross channel. Reuse uses
schemas 15 and 16 with equal weights or 19 and 20 with stochastic weights.
Pair supply uses schemas 21 and 22 for CIC and TSC. These records bind the
reservoir settings, original count and ID range, and latest accepted birth
phase. Restore checks the represented stencil charge within its native
atomic-roundoff enclosure. It replays Poisson from the saved charge and
regenerates the latest batch on the device before publishing. Exact electric
replay requires matching native FFT and arithmetic results.
Local physical rates reserve 25/26 for equal-weight self, 27/28 with a
cross channel, 29/30 for stochastic self and 31/32 with a stochastic
cross channel, CIC first. Restore binds the active constants, scaled
rates and policies as well as the preceding particle velocities.
Photoionization uses schemas 23 and 24 for CIC and TSC. These schemas
bind the full represented optical table and verify its device regeneration,
the accepted optical counts, and the latest recoil and birth rows before
publication. Ordinary rate-supply payloads keep their schemas 21 and 22.
For both sources, save and restore check `birth_limit` at every represented
step, including intervals before the reservoir ran out. The check groups
consecutive equal clock increments to skip long intervals without births.

A collision checkpoint carries
the pre-collision velocities and latest event and transfer history. Before
writing or restoring a collision checkpoint, the solver rebuilds the latest
permutations and replays the configured stages on the device. It checks the
accepted velocities and the signed receipts of each stage.

For specialized D1 files made with the earlier contraction of the
self rotation, add `self_rotation=:longitudinal_fma` inside `coulomb`.
That order rounds the polar product, then fuses the longitudinal
term and the azimuthal term in turn. This setting recovered the
[earlier trajectory and the exact continuation](../benchmark/measurements/cartesian_coulomb_2026_12_28/README.md#earlier-d1-rotation)
at `d37f5607` on both tested CUDA versions. The choice applies to
every subsequent self event. Newly written files record it. Untagged
files still require the original source settings and an exact replay
under the selected arithmetic. The reader never tries alternate
orders on a failed velocity check.

Saved state includes actual integer positions and velocities, signed species
configuration, all provenance leaves, raw charge, electric field, represented
Poisson multiplier and fixed step history. The archive seed records run
provenance. The bath uses its own configured seed. Atomic summation order,
cuFFT rounding and device math may vary across GPU environments.

`load_checkpoint!(st, path)` and `load_archive!(st, path)` prepare complete
replacements on the bound device, validate and synchronize them, then
publish the saved field and velocity values. Matching shape, geometry,
background, timestep, species order and charge/mass are required, along
with the same configured source policy when used.
The saved counts can differ from the current counts. The run archive
verifies its checksum before restoration.

For the nonrelativistic policies, writing or restoring either file
checks the electric field against a fresh device Poisson solve with
the saved charge. This comparison is bitwise. Different cuFFT arithmetic
can prevent a restart, even if the geometry and physical parameters
agree. Ordinary host snapshots and time steps do not run this check.

Bare, bath and Coulomb checkpoints also replay the charge deposit on
the device. Each species has a nonnegative raw sum at each node.
At most k terms contribute there, with k equal to its marker count
times the maximum number of visits to a node by its periodic stencil.
One or two terms have a unique rounded sum. For larger sums the two
atomic orders may differ. If u is half the Float64 spacing at one,
each sum has relative error at most γ = ku/(1 − ku) against the sum
of the represented contributions. The ratio between orders is bounded
by (1 + γ)/(1 − γ), which fits inside 1 + 4ku at the admitted counts.
Replay propagates both endpoints through division by the cell width,
the signed charge product and the ordered species sum. Both the default
Cartesian and D1 paths intersect the range after each operation with the values
admitted by the forward kernel. Nonempty positive scatter requires
normal density and normal charged increments. A partial sum may also be
zero by cancellation. These checks catch an illegal intermediate value
even if the next addition would round it away. A valid result on the
normal boundary is retained when only one end of the envelope would
underflow. The [device regression](../test/device/cuda_electrostatic_replay.jl)
covers both charge signs, intermediate sums and unchanged files after
rejection. The enclosure allows cancellation between species while
detecting a charge offset that
the periodic Poisson operator cannot see. The check uses the resident
candidate fields and deposit buffer. Paired births keep the separate
coincident-row check described above.

This source requires real NVIDIA qualification for kernel lowering,
independent deposit and orbit references, even and odd grids, half-cell
ties, wrapped and two-node support, changed-count raw and archive restart,
failure and rollback, and resident transfer and allocation costs. Bath
qualification includes the predicted drift and variance of a force-free
population, cold drag, signed energy and momentum, restart of the next draws and rollback
after an invalid candidate.
Coulomb qualification covers cell isolation, empty and odd occupancy, elastic
energy and impulse defects, weak/strong angular statistics, rollback, and
same-runtime raw/archive continuation.
The cross channel also needs qualification of unequal occupancy and physical
masses, common-weight rejection, signed exchanges between populations, long
reuse chains, and replay with self scattering active. Stochastic weights also require acceptance
frequency, conditional conservation and interrupted-run replay checks.
Pair supply qualification requires neutral insertion with existing charged
rows, moving pairs with unequal masses, integer endpoint velocity and
next-kick phase, capacity and ID range rejection, rollback, and changed-count
raw and archive replay. Photoionization additionally needs qualification
of the survival distribution, exact clock thresholds, the recoil and photon
ledger, late failure before publication, and changed-count continuation.
Both sources currently run on one CUDA device.

## Physical test coverage

The [oblique Landau study](../benchmark/measurements/cuda_pcs_2026_12_29/README.md)
fits both the field maximum and the fundamental mode at kλD = 0.5.
With one centered position per cell and speed, additional grid maxima
spoiled the fits in 12 of 14 cases on each CUDA.jl release. With four
equal offsets, both diagnostics met the same 2% frequency and 10% damping
bounds in 16 cases per release including Float32 and Float64 on a 24³
grid. This result applies to that spatial loading and longitudinal
velocity distribution. A separate plane reduction reproduces the
extra maxima of the coarser loading.

The [hardware suite](../test/device/cuda_electrostatic.jl) passed 659
assertions with scalar indexing disabled on an RTX PRO 4000 Blackwell
with Julia 1.13.5 and each of CUDA.jl 6.4.1 and 6.6.0. It covers both
particle shapes, proper velocities, the Fourier field, Philox bath,
self and cross collisions including stochastic weights and repeat
pairing, pair creation, recoil, refusal and restart. The separate [statistics campaign](CUDA_COLLISION_STATISTICS.md)
measures the ensemble rates. Scaling across devices remains open.

## Sorting and growth at block boundaries

The [physical tests](../test/device/cuda_electrostatic.jl) compare the
resident Coulomb sort and cell offsets with a host permutation and
histogram on 257 cells. Eight populations from 0 through 1,025 rows
include repeated positions, empty segments, singletons and coordinates
adjacent to the periodic seam. Every shuffled row must stay in its
cell, with the same multiset of keys. The expected pair and triplet
counts follow from the histogram.

A separate test starts the ID namespace three units below 2³² and
adds 0, 1, 255, 256, 257 or 513 pairs for both CIC and TSC. An independent
integer evaluation of all ten Philox rounds predicts every birth
position from its full ID and seed. The checks also cover weight, tag,
velocity, the exact neutral field, kinetic transfer, zero interval and
rejection when the birth budget is short by one pair. The caller's CUDA
context and stream must survive success and rejection. All 64 sorting
and 222 growth checks passed on CUDA.jl 6.4.1 and 6.6.0 as part of 515
checks on each version.
