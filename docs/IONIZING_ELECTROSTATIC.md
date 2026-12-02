# Cold-neutral ionization in periodic electrostatic PIC

`IonizingElectrostaticPIC` composes the existing electron-impact MCC reaction
with the real serial CIC Poisson and particle advance. The two ordered
populations must use ordinary CPU `Vector` storage and Float32 or Float64.
The electron and ion charges are exactly opposite and initially neutral in
total. Masses and charges remain fixed. Particle weights are positive and count
particles in the same normalized units as the neutral inventory. Assign
positive, globally distinct initial ids across both populations before
construction. Every ionized pair gets two consecutive ids from one monotone
namespace, with the electron first. There is no external particle deletion,
weight change, injection, or reinitialization after a phase is established.

```julia
using HybridPlasmaPIC, Random

g = FourierGrid((8,), (1.0,))
e = ParticleSet{1,Float64}(2; q = -1, m = 1)
i = ParticleSet{1,Float64}(2; q = 1, m = 4)
e.x[1] .= i.x[1] .= [0.125, 0.625]
e.v[1] .= 1.0
e.weight .= i.weight .= 1.0
e.id .= UInt64[1, 2]
i.id .= UInt64[3, 4]
species = [e, i]
st = IonizingElectrostaticPIC(g, species;
    neutral_inventory = 4.0, cross_section = 10.0, E_iz = 0.125, rng = Xoshiro(42))
init!(st, species)
step!(st, species, 0.01)
d = electrostatic_diagnostics(st, species)
```

## Source, charge and carried velocity

Start each batch with homogeneous neutral density equal to the actual
remaining neutral weight divided by the periodic box volume `prod(L)`. Multiply
by the constant cross section to form the represented rate coefficient
`nσ_iz`. Neither the target density nor its temperature is a kinetic particle
population. Collisions use `1-exp(-nσ_iz*|v|*dt)` and the existing strict stored
kinetic-energy threshold. The primitive cools the sampled primary electron and
creates the co-located, equal-weight secondary electron and ion. The neutral
inventory debit is the exact sum of those birth weights. If the sampled batch
cannot fit, it rejects without consuming neutral inventory or RNG state.
Shorten the interval or use a resolved macroparticle representation. The
stepper does not split macro weights or silently reduce the requested batch.
Zero stock, zero cross section or an empty electron population skips rate
conversion, the sampler and its draws.

Each step first privately advances the existing electrostatic particle and field
candidate. Positions and charge are at its new integer endpoint. The reaction
samples the carried half-time primary velocities at those new positions.
This field-then-reaction split is first order. It does not reconstruct a
synchronous primary velocity by altering an existing half-phase history.

The newborn pair changes the exact charge source by zero at its common
position. The code nevertheless redeposits all actual new rows and solves
Poisson again after a successful birth batch, so stored E and charge reflect
represented deposition, including rounding. It then gathers that field on the
newborns and back-primes their physically stationary birth velocities by
`-dt*q*E/(2*m)` to join the existing carried half level. Their positions stay
at the actual birth coordinates. The next normal kick uses that half interval
and half of the next actual duration. There is no electromagnetic current
snapshot in this solver, and this phase rule does not implement an EM charge
continuity contract.

## Work, momentum and transaction

`last_ionization` and `total_ionization` preserve the event count and exact
represented sums. `binding` is neutral debit times `E_iz`. `kinetic_loss`
measures how much stored kinetic energy the primary electrons lose during the
reaction, before newborn priming. Their difference measures represented
cooling error. The cold neutrals are assumed to supply zero newborn kinetic
energy and to exchange recoil with a stationary, unresolved bath. `recoil`
reports the opposite of the represented primary momentum change without
assigning a fictitious recoil kinetic energy to any neutral population. This
approximation does not model a finite-mass neutral bulk velocity or preserve
kinetic plus binding energy to exact continuous arithmetic.

`birth_phase_energy` and `birth_phase_momentum` report the numerical difference
between physically stationary newborns and their stored half-step velocities.
`field_rounding` is the represented Poisson energy change from redepositing
those neutral pairs. Physical cooling, phase offsets and field representation
have distinct meanings. Ordinary electrostatic stepping retains its existing
energy error. The wrapper does not subtract that error from reaction work.

Particles, field, source time, id high-water mark, per-step and cumulative
receipts, and the advanced Xoshiro state all stage privately. The wrapper
reserves both destination mappings before publication. Expected arithmetic,
birth, id or depletion errors preserve the old live simulation and stream.
The same owner must drive all steps. A direct bare-inner step bypasses the
source and can retain the same inner phase metadata. Use isolated grids and
populations for concurrent simulations. Direct mutation or concurrent changes
to owned state are outside the API contract.

## Restart

`save_checkpoint` and `archive_run` store the distinct `:ionizing_espic`
schema 1, `:cold_post_drift_backprime` policy, canonical live electrostatic
phase, initial and consumed neutral inventory, birth pairs and both id counters,
completed clock, last and cumulative exchanges, and complete same-runtime
Xoshiro state. The archive uses the regular checksum container. Construct a
fresh wrapper with matching grid, particle charges and masses, and fixed source
settings, then load with `load_checkpoint!` or `load_archive!`. Destination
particle counts may differ. Restoration writes the carried fields and phase
verbatim and resumes the saved stream. Before publication it verifies the
last newborn velocities by replaying their cold half-step on private vectors
with the saved electric field and interval.

This slice leaves moving and warm neutral reservoirs, differential secondary
energy and recoil, recombination, particle removal, electromagnetic current,
multirate integration, accelerators and MPI for later work.
