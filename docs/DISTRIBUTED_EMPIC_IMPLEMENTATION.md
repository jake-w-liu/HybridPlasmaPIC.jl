# Rank-owned periodic electromagnetic PIC

`distributed_empic(g,species; grid_dc=:project,...)` source-implements coupled
3D CPU Float32/64 EM PIC on actual PencilFFTs physical pencils. It advances
nonrelativistic or relativistic CIC or TSC species with one common
particle/field step; any species may be a fixed charge-only row. It builds
on actual-pencil ownership/transport and the canonical vector Boris, midpoint,
current-projection and Maxwell expressions. It does not wrap a serial EMPIC or
replicate global fields/populations.

The [checkpoint](DISTRIBUTED_EMPIC_CHECKPOINT.md) retains actual particles,
eleven fields and phase. Matching-layout restore is the default, with opt-in
repartition. The [audit tracker](DEEP_DEBUG_TRACKER.md#current-progress) records
actual-rank checks and the remaining CAP-003 gates.

## Construction, ownership and phase

Load PencilArrays/PencilFFTs with HybridPlasmaPIC and collectively construct a
`distributed_fourier_grid`. Every rank supplies an ordinary Vector with the same
ordered species count and q/m; local populations may be empty or have different
lengths. All particle leaves are independent ordinary Vectors with finite x/v,
nonnegative finite weights, finite signed q and positive finite m. Original
q/m factors feed the canonical mover. The default `relativistic=false` preserves
the nonrelativistic velocity domain. Use `distributed_empic(g, species;
grid_dc=:project, c, relativistic=true)` to select the relativistic Boris mover.
This mode uses the same represented `c` for Maxwell and particle dynamics,
with the canonical supported subluminal guard on every population. The local
[Coulomb composition](DISTRIBUTED_COLLISIONAL_EMPIC.md) uses the
nonrelativistic mover and accepts both field shapes. All populations share
the selected mover, shape and field interval. Select `shape=TSC()` for
triangular-shaped cloud coupling. The default is `CIC()`.

## Fixed charge-only populations

`mobile=[true, false, ...]` gives one Bool per ordered species (default all
`true`); every rank passes the same vector. A fixed row is the zero-stride row
of serial `EMPIC(...; mobile)`: every admission (construction, init, step,
diagnostics, save, restore) requires stored zero velocity (`+0` or `-0`) on
every fixed marker. Fixed rows are never primed, kicked or drifted. Their
midpoint equals their wrapped staged position, so they keep their lower-cell
owner and never migrate. They still enter both density endpoints and physical
neutrality, while each current term is exactly `q*w*0*S = 0` in the exact
route. A fixed row therefore acts as a nonuniform immobile background:

```text
rho(node) = background + sum_mobile q*w*S/dV + sum_fixed q*w*S/dV
```

Both sums are exact before the single rounding. Fixed rows contribute zero
kinetic energy and momentum (also in relativistic mode). They absorb field force
without moving, so total particle momentum is not conserved; serial EMPIC
behaves the same way. The distributed Coulomb composition rejects fixed rows.

The new extension-owned `DistributedEMPIC` carries E/B/J three-tuples and both
rho endpoints on its actual physical pencil. Seed owned E/B with
`PencilArrays.global_view`, then call `init_empic!(model,species)` with physical
full-time velocities. Init privately wraps/migrates, forms rho, corrects only
resolved longitudinal E, retains seed transverse/null E and seed B, zeros J,
copies the density endpoints and resets time/phase. B divergence is not projected.

Each particle belongs to the rank owning its wrapped lower-cell node, using
actual pencil ranges and topology. Both shapes use that ownership rule. The
eight CIC or twenty-seven TSC terms retain repeated nodes on short axes. Only
field node requests are deduplicated. The actual node owner supplies remote
field values and accumulates exact moment contributions.
Migration can cross any number of domains and retains x/v/weight/id/tag/q/m.
Owner objects remain stable, but all component arrays can be replaced. References
to old leaves do not follow migration; IDs are not renumbered or certified unique.

A private per-species local count cache records the last published lengths.
Ready step, diagnostics and save reject changed local counts as well as changed
owner order/q/m. Cache values are local, not rank-equality configuration. Explicit
init may bind new counts and reset phase; migration updates the prepared cache.
Same-count replacement or source/velocity/weight edits cannot be detected and are
unsupported between ready operations. This is not a content/identity certificate.
There is no silent advanced-phase source-refresh API in this bounded EM slice.

Nearest rounding and gradual underflow are required. Converted dt is nonnegative
and either true stored zero or at least 2floatmin(T). A zero step validates and
returns without work/phase changes. Positive dt must advance the finite clock and
be strictly below the downward-rounded spectral `maxwell_cfl(model)`. The cached
bound is checked against its grid/speed derivation. It is a constant-step vacuum
spectral bound, not a plasma timestep prescription or variable-step stability law.

## Staggered common update

E and positions are full-time; after a positive step, velocity and B carry the
same negative preceding-half interval. First use primes velocity with the
existing physical acceleration backup and B by a backward magnetic half stage.
In relativistic mode the first backup and every Boris kick work in `u=gamma*v`
and store the resulting physical `v`. A failed subluminal narrowing rejects
before the private drift or current construction can use that velocity.
For preceding interval p and new h:

```text
Bc        = Bcarried - (p/2)*curl(Eold)
vnew      = canonical_Boris(vcarried, gather(Eold), gather(Bc), p/2+h/2)
xnew, mid = canonical_midpoint_drift(xold,vnew,h)
Jraw      = sum(q*w*vnew*S(mid))/cell_volume
J         = canonical longitudinal correction of Jraw and both rho endpoints
Bnew      = Bcarried - ((p+h)/2)*curl(Eold)
Enew      = Eold + h*(c²*curl(Bnew) - J)
```

These equations identify the existing native/range-completed local owners; they
are not a new synchronized vacuum KDK formula or exact-arithmetic trajectory.
The first prime and center remain distinct rounded stages. E gathers are reused
between first priming/kick when unchanged; B0 and Bc are separate samples. Each
mobile species kicks, drifts and contributes current on every step. Positive phase
history is resolved and strictly sub-CFL; the unstepped boundary requires stored
zero J and identical rho endpoints. No time=step*h relation is imposed.

The relativistic drift and midpoint current both use the stored physical
velocity. The routed source `q*w*v` and endpoint continuity correction have
the same definitions in both mover modes.

## Represented source map and limits

CIC and TSC charge/current use the existing exact moment callback. Original q,
weight, velocity and represented stencil coefficients add on node owners before
division by the exact product of stored dx and one final T rounding. The same
shape supplies every force gather, both endpoint densities, and the midpoint
current. The exact routed moment map can round differently from the serial
normal path.
One scalar route owner handles charge and each current component; current uses
three routed passes, with the private midpoint borrow restored before communication.
No duplicate native deposition or full-population assembly is used.

Initial Gauss and current share a four-spectrum orchestration around the existing
modal projection. Current is corrected to the represented normalized endpoint
source; source preparation retains both original finite rho endpoints through
exact subtraction/division before its T rounding, rather than materializing an
overflowing T difference. All input spectra are consumed before any inverse/output
store. Common scaling has an upward-rounded finite conservative multiplier bound;
unsupported headroom, lost nonzero normalization, coefficients, modes or output
ranges reject. FFT/source rounding and general conditioning remain qualified.

The effective odd-Nyquist-zeroed wavevector is shared by both shapes. Current
keeps true DC from raw deposition and zeros all three components at every other all-zero
DC/Nyquist combination. Mixed axis-Nyquist modes with another resolved axis remain
resolved/transverse under the canonical policy. Initial Gauss keeps seed null E;
no operator can enforce arbitrary charge outside its derivative range. rho is
retained rather than erased to make a full Gauss claim.

`neutrality=:require` uses original represented physical particle/background
charge with the declared tolerance. `:neutralize` declares its physical uniform
compensator. Required explicit `grid_dc=:project` separately chooses how represented
grid DC enters the constraint; standalone strict Poisson admission is unchanged.
Physical neutrality does not imply exact rounded grid neutrality. Diagnostics
separate physical residual/policy compensator, deposited-grid charge/DC compensator,
old/new grid-DC change, declared/stored volume and deposition discrepancies. These
are representations of one projection, not two added backgrounds. A grid-DC change
cannot be removed by a periodic divergence and remains visible.

Local magnetic/electric rows reuse canonical native order and exact range repair
on the finite represented curl. A nonfinite materialized curl rejects even if a
later timestep could rescue the completed field; the error identifies that boundary.
No original-field scaled-curl recovery, complete gather range closure, exact DFT,
cancellation-relative FFT, exact continuity/Gauss or discrete energy theorem is
claimed. Native gather/Boris/drift/local-field expressions retain their order for
equal inputs; the complete distributed map has different moment/FFT rounding.

## Collective publication, diagnostics and remaining work

Every rank calls the same collective APIs in the same order, including empty
populations. Grid metadata are read-only, grid/communicator remain caller-owned,
and concurrent use is unsupported. Storage must use exact CPU physical/spectral
pencils, expose overlap to Base.mightalias, and keep public/private fields,
particles, caches/midpoints, Fourier work and metadata independent.

Local validation, allocations, packet encoding/decoding, receive assembly,
source/field arithmetic and publication preparation agree before the next
communication. All physical fields, complete same-type replacement leaves,
count/scalar rows and phase/clock are ready before the first public store.
Commit performs fixed Array/Vector copies, typed leaf rebinding and Ref stores;
it does not resize, decode or revalidate. Recoverable earlier failure preserves
public state on every rank; scratch may change. MPI/transport loss, fatal resources
and storage that hides overlap retain the existing exclusions.

`electromagnetic_diagnostics(model,species)` reduces original-factor charge/count,
kinetic, three momentum components and field energy. Field energy uses original
c² and stored cell volume. It reports
nominal velocity/magnetic offsets -last_dt/2. Stored staggered energy is not a
synchronized or exactly conserved total. Absolute Gauss and continuity residuals
use represented filtered sources and materialized divergences, with source size
and unresolved density reported separately. Continuity retains DC and excludes
non-DC derivative-null combinations. The unresolved-density remainder also
contains filter roundoff. Unrepresentable scalar maxima/energies can return Inf;
no Inf/Inf relative residual is manufactured. At step0 continuity is `nothing`.
Diagnostics alter private work only and retain finite FFT/derivative boundaries.

In relativistic mode the particle diagnostics use `Σ w*m*c²*(gamma-1)`
and `Σ w*m*gamma*v` at the stored velocity phase. Local Lorentz-radical
coefficients supply exact dyadic lower and upper bounds. The communicator
combines those bounds before rounding kinetic energy, signed momentum and
kinetic-plus-field total. If a value still straddles a rounding boundary,
the canonical radical reduction combines coefficient tables on one rank and
broadcasts the final scalars. That fallback can hold coefficient storage
proportional to the number of distinct global speeds. Particle records and
fields remain distributed.

The model owns 11 physical and 20 private real arrays plus one extra complex
spectrum, existing grid work, local staged particles/midpoints and temporary exact
moment packets. A normal positive step uses two curls and one four-spectrum
constraint: ten forward and nine inverse transforms, plus two charge and three
current routed moment passes, gathers and migration. First priming adds a B0
gather. Exact arithmetic, repeated routes, source normalization, derived-bound
checks and scalar reductions have unmeasured cost. No zero-allocation, speedup or
cluster scaling claim is made.

The [complete checkpoint source](DISTRIBUTED_EMPIC_CHECKPOINT.md) preserves
particles, E/B/J/rho_n/rho_np1 and phase/clocks verbatim through a distinct
checksummed schema with opt-in repartition. Count cache derives from admitted incoming
leaves; stale destination values/counts can be replaced without reading them as
phase evidence. Restore performs no field regeneration or migration. Its actual
continuation/liveness/compiler/resource acceptance remains deferred.
Relativistic actual-rank acceptance needs an original-factor prime and kick
reference, physical-velocity current/continuity, cross-rank momentum
cancellation and kinetic-plus-field rounding, late subluminal rejection with
rollback, and matching/repartitioned continuation. TSC needs actual-rank
controls for independent tensor weights, cross-rank force and source routing,
short periodic axes, represented continuity, and matching/repartitioned
schema-3 continuation with either mover. Fixed rows have a focused
background-equivalence control (`test/test_distributed_empic_fixed_populations.jl`);
hosted MPI acceptance is pending. Other shapes, nonzero-stride
schedules/subcycling, relativistic collisions, nonperiodic
fields/particles, and GPU remain separate work.
