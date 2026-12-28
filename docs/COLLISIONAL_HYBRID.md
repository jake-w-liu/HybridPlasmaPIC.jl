# Collisional hybrid runs

`CollisionalHybridStepper` composes the hybrid field step (`HybridStepper`)
with cell-local ion–ion and interspecies Coulomb collisions
([`collide_coulomb!`](LOCAL_COULOMB.md)). Optional
[electron–ion thermal exchange](ELECTRON_ION_THERMAL_EXCHANGE.md) adds a
reduced two-way source between stored electron pressure and ion thermal
energy. The default split is first order (Lie). Three
[two-sided splits](#two-sided-synchronized-split) differ in their Boris kicks.

```julia
st = CollisionalHybridStepper(inner, species;
    dt, rng, coulomb_log, epsilon0, weight_to_number, u_floor=1e-3,
    angle_law=:takizuka_abe,         # or :exact_mean
    electron_ion=nothing,            # or ElectronIonThermalExchange(...)
    variable_intervals=false,
    split=:field_then_coulomb)       # see the two-sided splits below
init!(st, species)
step!(st, species, h; NB=1)
```

## Scope

- CPU, Float32/Float64, D = 1–3, periodic Fourier grids, positive ions,
  ordinary `Vector` particle storage, NGP/CIC/TSC/PCS.
- Ideal closures with `eta = etaH = de2 = 0`: `IsothermalElectrons`,
  `EvolvingElectrons` and algebraic `CGLElectrons`
  ([collisional CGL](COLLISIONAL_CGL.md)).
- Transport closures with constant `eta ≥ 0`, `etaH ≥ 0` and `de2 = 0`:
  `TransportElectrons`, `ConductingElectrons`,
  `FieldAlignedConductingElectrons`, `FluxLimitedConductingElectrons`,
  `FieldAlignedFluxLimitedConductingElectrons` and
  `FieldAlignedSpitzerConductingElectrons`.
- Rejected: electron inertia (`de2 ≠ 0`), the face flux-limited closures
  (`FaceFluxLimitedConductingElectrons`,
  `JointFaceFluxLimitedConductingElectrons`), and resistivity with the ideal
  closures.
- Thermal exchange requires grid γ = 5/3 and is not available with CGL.

The ordered populations, counts, charges, masses, model and normalization are
fixed for the wrapper's lifetime. Model comparisons use the concrete closure
type and its original scalar values (including `BigFloat` coefficients).

## Step order and time levels

Positions and fields are at integer time; stored velocity is at
`time - last_dt/2`, and the first loaded velocity is the physical initial
velocity (the `HybridStepper` convention). One nonzero step of size `h`
from `t` to `t+h`:

1. The canonical `HybridStepper` push: Boris kick to `t+h/2` (priming on the
   first step), drift to `t+h`, and B to `t+h` with frozen midpoint moments.
   Stored-pressure closures advance pressure with B through the RK4 stages;
   transport adds its Ohmic and hyperresistive heat and conduction there.
2. `collide_coulomb!` over `h` at the new positions with the half-level
   velocities. The ion–ion subflow leaves stored electron pressure unchanged.
3. With `electron_ion` enabled, the thermal source exchanges ion kinetic
   energy with stored electron pressure (NGP: nodal star; CIC/TSC/PCS: ordered
   frame/node overlap edges).
4. Integer-time moments, Ohm's law and the carried-E recentering are formed
   from the collided velocities, giving E at `t+h`. Transport also refreshes
   its carried ion force.

With thermal exchange disabled this equals `step!(inner, ...)`, then
`collide_coulomb!(..., h; ...)`, then recomputing moments and the carried
field, bitwise; E is formed once instead of twice. The final refresh matters:
reusing the pre-collision E would drop `h (q/m) dE` from the next kick, where
`dE` is the change of `-u_i×B` from the collisional change of the
charge-weighted bulk velocity.

For stored-pressure closures, set finite nonnegative `inner.fields.pe` before
`init!`. Pressure keeps the canonical positivity checks and is never clipped.
Transport keeps `E = E_force + eta*J - etaH*laplacian(J)` with force-based ion
kicks. `eta`, `etaH`, conduction coefficients and the Coulomb logarithms are
independent inputs; the wrapper derives none from another, and the transport
terms are not reinterpreted as electron–ion Coulomb equilibration. Deposited
density must stay finite and at least `nfloor` at every deposit. See
[evolving electrons](EVOLVING_ELECTRONS.md) for the closure models.

## Timestep, RNG and failures

Collision scratch, live fields and particle arrays, the Fourier
metadata, endpoint gathers, phase backups and RNG caches must be
independent wherever a write could damage another role. The
[storage and retry tests](../benchmark/measurements/source_moments_2026_12_28/README.md#keeping-the-accepted-state-through-a-failed-step)
include an axial field that must remain constant and a late density
failure after the opening half scatter. Both raw and archived states
repeated the next four steps under all three synchronized policies.

Zero `dt` leaves the state, RNG and priming intact. By default every other
`dt` must equal the configured step. Both clocks must match the result
of repeatedly adding this step in storage precision. The live check
uses the same replay as the checkpoint reader. For example, six
Float64 additions of 0.1 give 0.6, one representable value below the
product. All closures check that the live and rollback random streams
have independent mutable storage before drawing. The [clock, RNG and
wave tests](../benchmark/measurements/collisional_hybrid_clock_2026_12_27/README.md)
include repairs of damaged live state and fresh-process restarts.

With `variable_intervals=true`, each call may use a different positive
interval `h`. For the default split, after a previous interval `p` the Boris kick spans `p/2 + h/2`;
the first step primes backward by `h/2` and kicks over `h`. The collision and
thermal sources act over the full `h` on the new midpoint velocities. An exact
rational source clock sums accepted intervals: from source time `S` it closes
at `S+h`, and the carried velocity moves from `S-p/2` to `S+h/2`. The public
field clock keeps each rounded addition and must advance.
`collisional_hybrid_phase(st, species)` returns both clocks, the velocity
phase and the field kick of the last interval (or `nothing` before the first
step); it requires `variable_intervals=true`.

Supply an explicit `Xoshiro` or `MersenneTwister`; it is deep-copied, so the
caller's stream is not consumed. `init!` resets the physical clock and keeps
the current RNG stream. The wrapper borrows the inner stepper and populations
exclusively; independent wrappers need independent inner states and storage.

A failed step restores particle x/v, every public field (including pressure
and the transport force), the friction of each ion species, clock, source ledger and RNG in place, so a retry
draws the same numbers. Before a new start, step or restore, the wrapper
checks that the [friction and force backups](../benchmark/measurements/collisional_hybrid_opening_2026_12_27/friction/README.md)
remain separate from live fields, particle buffers and each other.
Private scratch may change. The standalone
`collide_coulomb!` is weaker: it publishes no velocities on failure but may
advance its RNG.

`coulomb_log` is a scalar or symmetric channel matrix; zero entries disable
channels. With thermal exchange disabled, all-zero logarithms run exactly the
plain `HybridStepper` step and leave the RNG unchanged. `epsilon0` and
`weight_to_number` are explicit because macro-weights are not automatically
real-particle counts; use `coulomb_normalization` with your `PlasmaUnits` for
a physical conversion. `u_floor` is a velocity in particle-velocity units, and
`angle_law` selects one of two [angle laws](LOCAL_COULOMB.md#angle-laws).

## Two-sided synchronized split

`split=:coulomb_field_coulomb` requires `variable_intervals=true` (constant
intervals are allowed) and `electron_ion=nothing`. Every admitted closure is
supported. The two Coulomb halves act on integer-time velocities, as in the
EMPIC integer-endpoint split. For interval `h` after a previous interval `p`:

1. **Opening half at `t^n`.** Gather the particle force (E, or `E_force` for
   transport) and B at `x^n` and map `v^n = K_{p/2}(v^{n-1/2})`, where `K_s` is
   the frozen-field Boris map of duration `s` (no map on the first step).
   Scatter for `h/2` at `x^n`. Form E^n again from the scattered velocities, and
   map all markers back with `K_{-p/2}` in this new field.
2. **Canonical field step** using that E^n.
3. **Endpoint half at `t^{n+1}`.** Form a predictor E^{n+1} from the
   uncollided `v^{n+1/2}`, map with `K_{h/2}`, scatter for `h/2` at `x^{n+1}`,
   form E^{n+1} from the scattered velocities, and map all markers back with
   `K_{-h/2}` in this field. The canonical tail then rebuilds moments and E.

The ions feel `-u_e×B`, which changes when they collide. The way back and the next
kick must therefore use the same new field. With the old field on the way back,
the split would be of first order only. If no velocity changes in a half, all
markers keep their carried bits.

### Direct Boris half kick

`split=:coulomb_boris_coulomb` also requires `variable_intervals=true`
and `electron_ion=nothing`. It uses the same two scatters, force refresh
and endpoint predictor. The opening scatter leaves the velocities at
`t^n`. Advance them by `K_{h/2}` before drifting for `h`. Even with a
frozen magnetic field, the Boris rotation angle is twice the arctangent
of half the gyrofrequency times the interval. Joining kicks therefore
changes the angle. The direct method also avoids the first Euler prime.

With active logarithms, `collisional_hybrid_phase` records zero
`backward_prime` and a `field_kick` of `h/2` on every step. The opening
carried-work diagnostic evaluates the inverse map for comparison with
the incoming velocities while leaving the synchronized velocities intact.
If no collision changes a velocity, that work is zero. Even when no pair
can scatter, the direct opening keeps the synchronized velocities for its
forward half kick. If all logarithms are zero, all policies reproduce the
plain hybrid step and its phase.

In the [seeded case 48 comparison](../validation/48_collision_split_order/README.md#results),
the direct kick passed all ten checks. At mean step 1/4 its unequal-step
error was 0.936%. The joined kick gave 2.050% against the same 1.5% limit.
These measurements apply to the serial hybrid wave.

### Initial Boris half kick followed by joined kicks

`split=:coulomb_joined_boris_coulomb` requires `variable_intervals=true` and
`electron_ion=nothing`. With active logarithms the first opening scatter
already acts on integer-time velocities. A single `K_{h/2}` takes these
velocities to the midpoint. On every later interval the model uses the same
inverse map and joined kick as `:coulomb_field_coulomb`. The phase records
zero `backward_prime` and a `field_kick` of `h/2` on the first interval,
then `p/2 + h/2`. A zero step or a refused step leaves the opening available.

For a perpendicular stream in a uniform magnetic field with zero electric
field, the original Euler prime followed by a full Boris rotation multiplies
the first kinetic energy by `1 + (Ω h/2)^2`. A Boris half kick preserves
that energy. The [same seeded wave](../benchmark/measurements/collisional_hybrid_opening_2026_12_27/README.md)
passed all ten checks with this option. Its error was 1.091% at mean
step 1/4 with alternating intervals. The comparison isolates the opening
and keeps the original 1.5% limit.

### Work and restart

Both halves draw from the live RNG in order, opening first. A failure
restores everything, including interval history and receipts. Source clock
and velocity phase match the Lie policy. Extra cost per step: one predictor
E, one more E in each half, and three Boris maps per marker in each half.
On 16×16 cells a step takes [41 ms, and 13 ms with one-sided
collisions](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51488865509).

`HybridPlasmaPIC.collisional_hybrid_collision_work(st, species)` returns exact
`Rational{BigInt}` receipts for the last opening half, the last endpoint half
and their cumulative sum since `init!`. Each receipt is the change of
`sum(m*w*|v|^2/2)`. The `synchronous` values use the
scattered integer-time velocities; the `carried` values use the stored
velocities after the inverse map. With equal weights the synchronous values
vanish to pair roundoff; the carried values differ by the work of the maps and of
the change of E. Products and sums of stored binary values give receipts
whose denominators are powers of two. Restart checks that property, but
the earlier particle velocities are unavailable for recomputing the work.

No order is claimed. The variance of the scattering angle is proportional to
`h/g^3`, so pairs with a small relative velocity `g` scatter by large angles in
a step of any length `h`. [Bobylev and Potapenko (2013)](https://www.osti.gov/biblio/22230777)
prove for this law and similar ones only that the error falls at least like
`sqrt(h)`. A gain over the Lie split can therefore appear only where field
rotation dominates (`Omega*h >> nu*h`).

## Example and restart

```julia
using HybridPlasmaPIC, Random, Test

function make_run()
    g = FourierGrid((8,), (2pi,))
    ions = [ParticleSet{1,Float64}(16; q=q, m=m) for (q,m) in ((1.0,1.0),(2.0,4.0))]
    for (a,p) in enumerate(ions), j in eachindex(p.weight)
        p.x[1][j] = (j - 0.5) * g.L[1] / length(p.weight)
        p.weight[j] = g.L[1] / length(p.weight)
        p.v[2][j] = 0.02 * sin(p.x[1][j] + a)
    end
    inner = HybridStepper(g, HybridModel(IsothermalElectrons(0.02)), CIC(), 32)
    fill!(inner.fields.B[1], 0.2)
    st = CollisionalHybridStepper(inner, ions;
        dt=0.001, rng=Xoshiro(42), coulomb_log=0.05,
        epsilon0=1.0, weight_to_number=1.0)
    return st, ions
end

st, ions = make_run()
init!(st, ions)
for _ in 1:10
    step!(st, ions, st.dt)
end
mktempdir() do directory
    checkpoint = joinpath(directory, "collisional-state.bin")
    save_checkpoint(checkpoint, st, ions)
    resumed, resumed_ions = make_run()
    load_checkpoint!(resumed, resumed_ions, checkpoint)  # no init! afterward
    for _ in 1:5
        step!(st, ions, st.dt)
        step!(resumed, resumed_ions, resumed.dt)
    end
    @test all(p.x == q.x && p.v == q.v for (p,q) in zip(ions,resumed_ions))
    @test st.inner.fields.B == resumed.inner.fields.B
    @test st.source_count == resumed.source_count
end
```

Only initialized, completed boundaries save. The checkpoint stores the full
advanced RNG, all public hybrid fields, particle state, collision
configuration and source ledger. The destination must match grid, precision,
model and shape, population order/counts/charges/masses, RNG algorithm and
interval/split policy. Arrays are restored in place; particles are not
resized. Invalid or incompatible payloads are rejected before publication.

| Outer schema | Used for |
|---|---|
| 1 | scalar closures, thermal exchange disabled |
| 2 | NGP thermal exchange |
| 3 | CIC/TSC/PCS thermal exchange |
| 4 | CGL |
| 5 | `variable_intervals=true`, Lie split: the applicable 1–4 payload plus runs of equal intervals, the exact elapsed source time and the last interval receipt |
| 6 | Two-sided splits add `split_policy` and work receipts. The original uses `:field_interval_two_sided_synchronized_v2`, the direct Boris split uses `:field_interval_synchronous_half_kick_v1` and the initial Boris half kick with joined kicks uses `:field_interval_initial_half_kick_joined_v1`. Each reader requires its matching policy. |

Fixed-step checkpoints must reproduce the field clock by adding the
configured interval once per accepted step. They cannot contain a two-sided
policy or work receipts. Schemas 5 and 6 require their matching split and
replay the saved interval runs. When the inner record stores a density
for ion friction, it must agree with the public density.

Inner records carry the closure's policy tags. Transport requires
`transport_policy_version=1` and its `Eforce`; conducting closures require
`conduction_policy_version` 2 (`ConductingElectrons`), 3 (field-aligned),
4 (flux-limited), 5 (field-aligned flux-limited) or 6 (field-aligned
Spitzer). Missing or mismatched versions are rejected; derived scratch is not
persisted.

With several ion species and constant `η > 0`, the inner transport record
also keeps the [drift correction and its current](EVOLVING_ELECTRONS.md#constant-ohmic-transport).
The current, when present, must agree with the public field copy. Both
collision halves and the field step share the same rollback boundary for
this correction. Older records can continue with the wrapper's fixed
populations and acquire the correction at the next accepted step.

`archive_run(path, st, ions; rng_seed=42)` writes the same state in the
checksummed archive; the seed is metadata only. Bitwise stochastic restart
requires the same Julia version, platform and environment.

## Verification status

Tests: `test/integrators/collisional_hybrid.jl` and
`test/electrons/thermal_exchange.jl`. They compare each step with the
hybrid model and the collision operator applied one after the other, and cover
steps without collisions, failed steps and restarts with the advanced random
stream. [Case 47](../validation/47_collisional_relaxation/README.md#results) follows protons, He++ and
electrons to equilibrium. Temperatures, drifts and fourth moments agree with a separate solution of
the kinetic equations within 1.8%. The order of the splits is tracked under P37 in
[package status](OPENCODE_PACKAGE_STATUS.md).

The resistivity of the inner model includes the friction between electrons and each ion
species. Not supported: a separate electron–ion drag, electron inertia, higher-order splitting,
evolving or dissipative anisotropic composition, CAM-CL, neutral/BGK sources,
ionization, radiation and GPU execution. Related families:
[collisional ES](COLLISIONAL_ELECTROSTATIC.md),
[collisional EM](COLLISIONAL_EMPIC.md) and
[distributed collisional hybrid](DISTRIBUTED_COLLISIONAL_HYBRID.md).

## Package gates

Record of P35 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers this model on one CPU process, with isothermal, evolving, conducting and
[gyrotropic](COLLISIONAL_CGL.md) electrons and the
[exchange of heat](ELECTRON_ION_THERMAL_EXCHANGE.md) between electrons and ions. The order of the
splits belongs to P37, several ranks to P10 and devices to P12–P15.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | Equations, units, time levels, exchanged energy and momentum, precision and limits are in the three guides. |
| G2 architecture | pass | The model calls the hybrid step and the cell-local collisions, and both splits share one half step. The distributed model uses the same velocity maps. |
| G3 discriminators | pass | Seeded faults change one operation at a time. The tests noticed 38 of 60 in the [model](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51493671256) and 49 of 60 in the [exchange of heat](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51493675673). All others were read. Reports for other species, a new start, an extra field in a file and filled receipts of an exchange that is switched off now have tests. The rest reach the same result on another path, repeat a check or change the margin of an error bound. |
| G4 independent result | pass | Case [47](../validation/47_collisional_relaxation/README.md#results) follows protons, He++ and electrons to equilibrium. Temperatures, fourth moments and drifts agree with a separate solution of the kinetic equations within 1.8%, with a limit of 2%. The tests repeat every step from the hybrid model and the collisions, and check the exchanged heat, momentum and entropy of each cell with exact sums. They include cold plasma, empty logarithms and single precision. |
| G5 failure | pass | A step that fails late leaves particles, fields, clocks, receipts and random numbers unchanged. |
| G6 persistence | pass | Restarts of every option continue with the same bits, and damaged or older files are refused. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51498032466) passed at `ebe701de`. |
| G8 backends | not applicable | This model is serial. |
| G9 resources and review | pass | COLL-COST-001 in the [cost record](DEEP_DEBUG_TRACKER.md) gives times before and after with equal bits, and the memory that each kind of step allocates. |
| G10 documentation | pass | The three guides, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
