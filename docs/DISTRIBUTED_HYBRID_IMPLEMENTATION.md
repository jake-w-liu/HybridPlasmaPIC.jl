# Rank-owned kinetic-ion hybrid

`distributed_hybrid(g, species, physics; shape=CIC())` source-implements periodic 3D CPU
Float32/64 kinetic ions with isothermal, evolving adiabatic, conducting,
Ohmic transport or evolving gyrotropic electron pressure on actual PencilFFTs
physical pencils. It shares the
canonical ion prime/Boris/joint midpoint drift,
Ohm scalar rows, Faraday sign and RK4 affine owners. It does not wrap a serial
`HybridStepper`, construct a substitute `FourierGrid`, or replicate global fields
or populations. This bounded model is one CAP-003 family, not CAP-003 completion.

The [checkpoint](DISTRIBUTED_HYBRID_CHECKPOINT.md) retains the complete carried
hybrid state. Restore defaults to matching layouts and supports opt-in
repartition. The [audit tracker](DEEP_DEBUG_TRACKER.md#current-progress) records
actual-rank verification and the remaining science and resource gates.
The [collisional wrapper](DISTRIBUTED_COLLISIONAL_HYBRID.md) adds a fixed-step
ion–ion Coulomb source to any closure, shape and antenna this model admits.

## Construction and state

Load PencilArrays/PencilFFTs and HybridPlasmaPIC, construct a
`distributed_fourier_grid`, then collectively call
`distributed_hybrid(g,species,HybridModel(IsothermalElectrons(Te);nfloor))`.
Use `EvolvingElectrons{T}(gamma)` for stored adiabatic pressure,
`TransportElectrons{T}(gamma)` for stored pressure with Ohmic transport, or
`ConductingElectrons{T}(gamma; κ)` for constant isotropic heat transport.
Use `EvolvingCGLElectrons{T}(minimum_B)` for two heat-flux-free gyrotropic
pressures. The magnetic floor is finite and positive. Temperature, adiabatic
index, conductivity and the magnetic floor use grid precision. Temperature and
conductivity must be finite and nonnegative, and gamma must be finite and
greater than one. Transport and conducting closures admit finite nonnegative
`η` that remains represented at grid precision. Isothermal, adiabatic and
gyrotropic models require `η=0`. All variants require `ηH=de2=0`.
Original nfloor and its converted grid value
must be finite and positive. Nonzero coefficients are not allowed to disappear
through conversion. The original ion q/m factors feed the canonical mover.

Every rank supplies the same nonempty ordered Vector of species slots and q/m,
including locally empty populations. Leaves are independent ordinary Vectors:
positive finite q/m, finite x/v and nonnegative finite weights. All populations
are mobile and nonrelativistic. The same `shape` must be supplied on every rank.
The default `CIC()` uses the linear tensor stencil. `TSC()` uses the quadratic
tensor stencil for the ion force and magnetic gathers and for all charge-weighted
moment deposits. At every moment stage, represented deposited `n` below
`nfloor` rejects the step.

`model.fields` exposes B/E/n/ui/pe/J/gradp/ninv, eighteen owned real pencil arrays.
`TransportElectrons` and conducting models with positive `η` retain three
additional components in `model.fields.E_force`. Gyrotropic models use
`pe` for perpendicular pressure, add `cgl_dp` for parallel pressure, and
retain three components of `pforce` for the divergence of the pressure tensor.
Seed finite B and, for scalar evolving electrons, nonnegative finite
`model.fields.pe` through their `PencilArrays.global_view`. For gyrotropic
electrons, seed both pressure pencils to finite positive values and satisfy
the magnetic floor. Call `init!(model,species)` with physical full-time velocities. Init privately wraps,
migrates, forms moments and Ohm fields, then publishes fields/particles/reset
phase together. Old E and other derived fields may be stale. Reinit never infers
or undoes a previous velocity half-phase. Initial B should be solenoidal; no
implicit projection or filter is applied, and diagnostics report represented
magnetic divergence.

Particle ownership follows the physical-pencil owner of the wrapped lower-cell
node for either shape. The stencil visits eight terms for CIC or twenty-seven
for TSC. Repeated periodic nodes on tiny axes retain all their weighted terms.
Electric and magnetic gathers share the request for remote nodes. Each moment
stage evaluates the stencil once for all four channels and routes one exact
charge-and-momentum row per remote node in a single exchange. Each channel is
rounded after its own global sum and volume division.
Local counts can change through migration. Owner objects remain stable.
Component leaves may be replaced, so
references to old leaves do not track migration. IDs/tags persist without ID
renumbering or a uniqueness certificate.

Ready step, diagnostics and save enforce cached owner order/q/m/local lengths.
Explicit init can bind new counts and factors with reset phase. Same-count
replacement and source/velocity/weight/field edits cannot all be detected and
are unsupported between ready operations. The count cache is not a content or
identity certificate.

Calls are collective and nonconcurrent, nearest rounding and gradual underflow
only. Grid metadata is read-only. The communicator/FFT plan remains caller-owned.
Base alias reporting is the supported overlap contract; fields, particle leaves,
bindings and private work must be independent and disjoint from FFT workspace.
There is no raw-pointer overlap framework or device/replicated fallback.

## Normalization and numerical map

The model always uses positive-ion **collection** semantics, even one species:

```text
n  = sum(q*w*S(x))/stored_cell_volume
Ji = sum(q*w*v*S(x))/stored_cell_volume
ui = Ji/n
J  = curl(B)
pe = Te*n  # isothermal closure only
E  = -ui×B + (J×B)*ninv - grad(pe)*ninv, ninv=round_T(1/n)
dB = -curl(E)
```

The deposit combines exact original q/weight/stencil terms across ranks before
volume division and one T rounding. This differs from serial intermediate
summation, so bitwise serial/distributed trajectories are not promised. The
isothermal pressure product, derivative and stored reciprocal remain in canonical order;
there is no `Te*grad(log n)` or product-rule rewrite. Normalization/clipping
owners are reused only after strict density validation proves clipping inactive.

At an unstepped ready boundary x/B/E and v are full-time, step/time/history are
zero, and primed is false. At an advanced boundary x/B/E and exposed predictor
moments are nominal integer-time; v has offset `-last_dt/2`. The last accepted
interval controls the next kick. Clock need not equal step times current dt.
B has no Maxwell half-phase or retained CAMCL pair.

`step!(model,species,dt;NB=1)` uses positive integer NB magnetic subcycles:

1. Validate ready state, original/configuration agreement, converted nonnegative
   dt, resolved nonzero duration, ownership and finite advancing clock. Stored
   zero dt validates and leaves private work/phase unchanged, without consuming
   initial priming.
2. Gather old carried E/integer B to detached ions. On first use back velocity
   up by the canonical h/2 Euler prime. Boris spans h initially and
   `last_dt/2+h/2` thereafter. The shared joint kick/coordinate admission records
   midpoint and endpoint positions, then wraps both periodically.
3. Route midpoint q-weighted n/Ji, normalize, and prepare ninv once.
   Ion moments stay frozen through every RK stage and subcycle.
   Isothermal pe/gradp also stay frozen. Evolving and conducting pe/gradp
   follow the RK stage.
4. Perform the same four-stage RK4 map for represented `hb=h/NB`, using existing
   original-h affine completion owners. Each local affine stage is validated
   collectively before the following RHS communication.
5. Form preliminary endpoint E from actual half-time velocities and Bnew.
   Gather that same preliminary E/B for every species, predict v at integer
   time into private buffers, redeposit predicted moments and recompute carried
   E. Actual stored v remains at its half-time level.
6. Migrate endpoints and prepare all replacements/count bindings/final fields
   before one final all-rank barrier. Then publish the complete fields,
   particle leaves, bindings and phase with ordinary stores only.

Finite raw moments, normalized velocity, pressure, reciprocal, gradient, J/E,
Faraday rates and completed RK stages must be representable. A completed local
Ohm E can be finite while its original product source needs special Faraday
handling. The serial original-source recovery is tied to its own Fourier/dyadic
owner. This distributed family **rejects a canonical source-risk event before
curl(E) in every differentiated RK RHS**. It does not silently discard that
route or copy serial FFT physics. Init/carried/predictor E may use canonical
completed scalar rows when their physical outputs are finite. Full actual-pencil
original-source Faraday overflow/underflow recovery remains open. Likewise a
nonfinite materialized curl/rate rejects at its boundary, without asserting that
a later duration-scaled complete expression is impossible.

All output candidates remain private until complete success. Recoverable local
errors agree before the next collective and preserve public fields, particles,
counts and clocks. Private work may change. Communicator/transport failures,
fatal-resource failures and concurrent mutation are outside that transaction.

`recommended_dt(model;NB,safety,d_i,Ω_ci)` shares the existing magnetic RK4
advisory on the actual spacings and includes active resistivity. The two
diffusion channels also cap this recommendation individually. The conduction
advisory uses the configured density floor. The nonlinear hybrid, particle,
ion-acoustic and pressure-positivity limits depend on the coupled problem.
NB may change because RK stages have no retained subcycle phase.

## Evolving adiabatic pressure

In the evolving closure the stored pressure and B share all four RK stages.
At each abscissa the distributed gradient evaluates current stage pressure
for Ohm's law. The stage current and the same frozen midpoint ion moments
form the represented electron velocity, and the distributed divergence
supplies its compression:

```text
J = curl(B)
u_e = u_i - J/n
∂p/∂t = -u_e · grad(p) - gamma*p*div(u_e)
```

The local pressure rate combines the original represented factors before
rounding. Affine updates use the existing represented-duration RK4 owner.
An invalid or negative stage pressure rejects collectively before the next
FFT and leaves the public particles, fields and receipts at the completed
boundary. The advanced pressure participates in both endpoint Ohm builds.

The exact internal energy integrates `p/(gamma-1)` with the stored cell
volume. The accepted work receipt compares `-integral(p*div(u_e))` with the
quadrature of the represented pressure rates and the actual stored energy
change. These comparisons distinguish spatial and RK defects. Four exact
scalar contributions cross ranks per macro step. The pressure and
derivative arrays remain on their physical pencils. Matching and changed-layout
restore preserve the completed pressure and receipts in CIC schema 2 or TSC
schema 6.

## Constant isotropic conduction

With `ConductingElectrons{T}(gamma; κ)`, every pressure RK stage adds
`(gamma-1)*κ*Laplacian(pe/n)` to the full adiabatic pressure rate. `n` is the
actual deposited midpoint density frozen across those subcycles. Each pencil
forms the quotient from the exact represented pressure and density. Exact
global extrema determine a common center and binary scale. Each centered
quotient is then rounded once to a normalized pencil in grid precision.
The stage rejects a nonzero centered entry that would disappear on conversion.
A globally constant quotient has zero conductive rate.

The existing distributed Fourier Laplacian uses full wavenumbers including
Nyquist. An exact scalar reduction of the represented normalized Laplacian
determines its global mean. Each local pressure row subtracts that mean,
undoes the scale and combines the full signed thermal and adiabatic rates
before one final materialization. One native pencil holds the normalized
input and then its Laplacian output. Only small exact scalar contributions
cross ranks outside the pencil transforms. Quotient range reduction uses one
materialized term per node. Remaining quotient dispersion, FFT roundoff and
partition-dependent rounding require numerical qualification. The normalized
Laplacian and complete pressure rate must fit grid precision.

The conduction stability gate uses the actual global minimum midpoint `n`.
In the pure frozen-density equation `Laplacian*diag(1/n)` is similar to a
symmetric nonpositive operator. Its spectral radius is bounded by
`max(sum(k_full^2))/min(n)`. The code requires the actual subcycle length
times this bound and `(gamma-1)*κ` to be strictly below the RK4 real-axis
limit used by the package. The advisory substitutes `nfloor` for `min(n)`
and preserves the strict cap after represented division by `NB`. The full
step still checks every stage and endpoint pressure for nonnegativity.

The thermal ledger records integrated `conduction_work` from the projected
rows, whose global sum is exactly zero before final pressure-rate rounding.
`conduction_projection_removed` records the signed mean contribution removed
from the represented FFT result. `pressure_rate_rounding` records the signed
change from rounding the complete rate. The existing `spatial_defect`
compares the stored rate work with compression work and still includes all
such differences. The RK defect compares the final stored pressure change
with the quadrature of the materialized rates.

`κ=0` uses the existing adiabatic pressure stage arithmetic and needs no
conduction pencil, transforms or added collectives. The extra ledger terms
are zero in that case. With `η=0`, both conductivity choices use CIC schema 3
or TSC schema 6. Matching and changed-layout restore retain the physical
pressure and full thermal history.

## Constant directional conduction

Use `ConductingElectrons{T}(gamma; κ=0)` and pass
`electron_conductivity_axes=(κx, κy, κz)` to `distributed_hybrid`.
Each coefficient must be finite, nonnegative and representable in
grid precision. At each pressure RK stage the operator applies

```text
(gamma-1) * Σ_d κ_d * ∂²(pe/n)/∂x_d² .
```

The stage forms and centers the exact represented temperature using the
same midpoint density and scale as the scalar closure. Construction
caches the owned real Fourier multiplier on the actual spectral pencil.
Its magnitude is `Σ_d κ_d k_full,d² / G`, where
`G = Σ_d κ_d max(k_full,d²)` is accumulated exactly. A single forward and
inverse transform apply the signed multiplier including the full Nyquist
modes. Inactive axes contribute zero. A fully inactive operator uses no
conduction transform. Nonzero normalized modes and their active products
must fit the represented spectral path.

The pressure row removes the exact global mean of the represented result
and restores `G` and the temperature scale before its final rounding.
The scalar ledger checks the same signed compression, diffusion projection
and optional Ohmic work. The pure-conduction subcycle uses the strict RK4
bound from `(gamma-1)*G/min(n)`. The advisory uses `nfloor` in that bound.
Matching and changed-layout restart bind the diagonal coefficients and
gain and reconstruct the multiplier on the destination spectral
ownership. Schemas 14–17, 19–20 and 22 encode the directional variants of
the supported scalar pressure, Ohmic, TSC and antenna layouts.

## Constant Ohmic transport

For `HybridModel(TransportElectrons{T}(gamma); η, nfloor)` or
`HybridModel(ConductingElectrons{T}(gamma; κ); η, nfloor)`, the physical
equations are

```text
J       = curl(B)
E_force = -ui×B + (J×B)/n - grad(pe)/n
E       = E_force + ηJ
dB/dt   = -curl(E)
dpe/dt  = -ue·grad(pe) - gamma*pe*div(ue) + (gamma-1)*η*|J|²
```

The conducting closure also adds its thermal diffusion term to this pressure
rate. First priming, Boris kicks, and the endpoint predictor use the ideal
`E_force`. The prepared endpoint retains both fields and the represented
current. Stage Faraday uses the materialized full field, and each pressure
row forms Joule heat from the original factors of that same stored `J`.
It combines the exact Joule, adiabatic and optional conductive terms before
rounding the complete pressure rate. The field and source-risk checks reject
unresolved differentiated products collectively, before publication.

The two curls use the same odd derivative symbols. In that operator algebra,
constant `η` damps each resolved transverse mode at `η*sum(k_resolved²)`.
DC and fully derivative-null Nyquist combinations have zero resistive rate.
The actual RK4 substep must satisfy
`(dt/NB)*η*max(sum(k_resolved²)) < C_RK4`, where `C_RK4` is the package's
strict real-axis bound. Conduction uses full Nyquist independently. These
bounds cover the separate diffusion operators.

For active `η`, `electron_thermal` reports the four-stage quadrature of
`joule_heating = integral(η*|J|²)` and its paired `magnetic_joule_work` with
opposite sign. It also reports the signed `induction_defect` from each actual
stored magnetic rate, `integral(B·dB/dt + J·E_force + η*|J|²)`. That defect
captures field materialization and derivative effects on the pairing. The
pressure `spatial_defect` compares stored rate work with compression plus
Joule heating. Complete rate rounding and the RK energy defect remain
separate. A closed discrete total energy law still requires verification.

`TransportElectrons` with zero resistivity carries identical `E_force` and `E`
and zero Joule and resistive induction receipts. CIC schema 4 and TSC schema 6
store the separate force and exact transport ledger. Conducting models with
`η=0` use CIC schema 3 or TSC schema 6. Actual-rank acceptance remains open for
a force-free helical mode, DC and fully unresolved Nyquist modes, coupled
conduction, collective rollback and matching/repartitioned restart.

## Evolving gyrotropic electrons

`gyrotropic_electron_pressures(model)` returns the owned `perpendicular` and
`parallel` pencils. For example, on a Float64 grid with uniform initial
pressures and a uniform magnetic guide field:

```julia
physics = HybridModel(EvolvingCGLElectrons(1e-6); nfloor)
model = distributed_hybrid(g, species, physics; shape)
pressure = gyrotropic_electron_pressures(model)
fill!(parent(pressure.perpendicular), 0.2)
fill!(parent(pressure.parallel), 0.3)
fill!(parent(model.fields.B[3]), 1.0)
init!(model, species)
```

Every pressure stage uses the frozen deposited ion moments, the current
`J = curl(B)` of that stage and the stored reciprocal density. Let `b` be
the magnetic unit vector, `u_e = u_i - J*ninv` and `s = b*b:∇u_e`.

```text
P      = p⊥ I + (p∥ - p⊥) b b
E      = -u_i × B + (J × B)*ninv - div(P)*ninv
∂t p⊥  = -div(p⊥ u_e) - p⊥ (div(u_e) - s)
∂t p∥  = -div(p∥ u_e) - 2 p∥ s
ε_e    = p⊥ + p∥/2
```

The native odd-derivative pencil operators act on each represented stress row
and each represented advective flux. Exact local arithmetic forms their
pointwise products, the aligned contraction and the work sums. B and both
pressures use the coupled RK4 stages. Both pressures and the magnetic magnitude
are checked against their bounds before accepting a step. The endpoint Ohm
law uses the full pressure force in `pforce`, while `gradp` carries the
perpendicular-pressure gradient. For a prescribed drive, the endpoint uses
the updated magnetic field for both the force and the magnetic floor check.

`gyrotropic_electron_diagnostics(model)` returns exact electron internal
energy and signed stage work against the analytic strain, represented stress,
and represented pressure force. It also reports the integrated represented
pressure rate and RK completion defect through its last and cumulative ledgers.
The sums combine rank-local exact reductions. The pressure fields, force and
ledgers persist in base checkpoint schema 7. Actual-rank manufactured-solution,
range and rollback, restart and resource measurements remain open.

## Prescribed magnetic antenna

An optional [periodic antenna](DISTRIBUTED_HYBRID_ANTENNA.md) uses a single
globally specified electric mode and an optional signed time envelope. The
native source applies after the magnetic and pressure subcycles and before
the driven endpoint Ohm and velocity-predictor refresh. Its exact signed
magnetic work and cached native curl persist in the antenna checkpoint.

## Diagnostics and persistence

`hybrid_diagnostics(model,species)` reports original-factor count, charge,
momentum and kinetic energy, magnetic energy, the selected electron reservoir,
and their complete global total. It also reports density extrema and represented divB. No E² reservoir is
included. It reports physical ion charge and represented electron charge
separately, with deposition/rounding and stored-cell-volume/declared-volume
ledgers. There is no Poisson solve, physical-neutrality rejection, background or
DC neutralizer: electron density is the represented deposited positive charge.
No exact discrete energy, Gauss or continuity guarantee is implied.

Exact kinetic and magnetic partials are combined before final rounding. The
isothermal free energy `Te*integral(n*log(n))` keeps each rank's canonical log-coefficient dictionary local. Only exact
rational lower/upper endpoints cross ranks per common precision. Global any-odd
and log(2)-coefficient bookkeeping identifies the zero-log case; positive endpoint
odd coefficients preserve the canonical noncancellation premise. This is not an
endpoint-difference or mixed-sign-odd evaluator. Total energy adds the exact
mechanical offset before interval rounding. Complete diagnostic outputs outside
T may report Inf through canonical rounding, without changing physical state.

Local dictionary size can be O(owned cells), exact scalar bit length and precision
rounds vary, and cost is unmeasured. No full dictionary/field is globally gathered.
The diagnostic retains nominal particle `-last_dt/2` and integer-time field/moment
offsets; it does not time-center ion kinetic energy. Private diagnostic scratch
may change, public state does not.

A separate checkpoint retains all public fields,
complete ordered particles and initialized/primed/time/step/last_dt verbatim.
Carried E and predictor ui cannot be rebuilt by depositing half-time velocities.
Restore requires the saved shape, including on a changed layout. Counts are
derived on restore. RNG, RK stage, midpoint, gather, plan, communicator and
layout lookup are omitted. Stale destination physical/qm/count/
clock values are replaceable after representation/configuration checks. Restore
performs no moment/Ohm/FFT reconstruction. See the
[checkpoint guide](DISTRIBUTED_HYBRID_CHECKPOINT.md);
numerical/compiler/rollback/resource acceptance remains deferred.

The current scope excludes CAMCL, field-aligned or flux-limited heat transport,
hyperresistivity, electron inertia, collisions, stochastic sources,
relativistic ions, NGP, shape and species schedules, boundaries and accelerators.
Those and the remaining distributed original-source range work keep CAP-003 open.
