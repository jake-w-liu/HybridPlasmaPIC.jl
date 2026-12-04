# Synchronous coupled implicit hybrid

`ImplicitHybridStepper` advances every ion velocity, magnetic field and optional
independent electron pressure in one bounded nonlinear solve. This is a separate
integer-time state. Load full-time particle velocities, seed `st.fields.B` and,
for evolving or transport electrons, finite nonnegative `st.fields.pe`. Call `init!(st, species)` before
`step!(st, species, dt)`. `init!` wraps positions and computes the initial moments
and Ohm fields privately before replacing the public state.

The admitted model is periodic Fourier/CIC in 1D3V, 2D3V or 3D3V, CPU Float32 or
Float64 with nearest rounding and gradual underflow, and an ordinary `Vector` of
ordinary Vector-backed populations. Ion charges and masses must be finite and
positive; weights finite and nonnegative. Every population is mobile. The
isothermal electron temperature uses the grid precision and is finite and
nonnegative; the density floor must remain positive at that precision.
`EvolvingElectrons` instead supplies independent stored pressure and a gamma
that remains finite and greater than one at grid precision. Exact zero pressure
is admitted. Original gamma type/value remains fixed restart configuration.
`TransportElectrons` permits constant `η ≥ 0`. The isothermal and ideal pressure
closures use `η = 0`, and all three use `ηH = de2 = 0`. Power-of-two particle
subcycles with orbit-averaged moments are available through `subcycles=N`.
Sources, collisions, device and distributed execution remain open.

The stored normalization is the existing hybrid ion/Alfvén convention:
`n = sum(q_s*n_s)`, `ui = sum(q_s*n_s*u_s)/n`, `J = curl(B)`, and
`E = -ui × B + (J × B)/n - grad(pe)/n`. Isothermal pressure is `Te*n`; evolving
pressure is an independent unknown. Magnetic energy has coefficient 1/2.
Species use the canonical Boris map with their original charge and mass. No
Maxwell speed or collision permittivity/count conversion is introduced.

Constructor species count/order, owner object identities and cached charge/mass
are fixed. Ready calls reject changed charge/mass or local particle counts.
Construct a new stepper to change the binding. Reinitialization resets the clock
and solve history while retaining that binding. Same-count external physical
mutation cannot be detected; initialize explicitly at the intended common time
level. Use a separate state/grid for concurrent work. The busy guard rejects
reentry under this nonconcurrent-access premise; it is not a thread-safe lock.

## Represented coupled equations

The unknown contains all new particle velocities `v1` and every component of
`B1`, in population/component/particle order followed by component/grid order.
Evolving runs append `p1` in grid order; their size is `3*Nparticles+4*Ncells`.
For each residual evaluation, form complete stored-input means
`vbar = RN((v0+v1)/2)` and `Bbar = RN((B0+B1)/2)`. Construct both physical lifts
`ellmid = x0 + (h/2)*vbar` and `ell1 = x0 + h*vbar` with the canonical guarded
coordinate operation. Both must remain finite and representable. Wrap `ellmid`
for the common deposition/gather stencil; publish wrapped `ell1` only after
success. Wrapped endpoints are never averaged, and no minimum-image path is
chosen. Multicell lifts are admitted. The default `subcycles=1` described here
has no orbit average; see [orbit-averaged subcycles](#orbit-averaged-subcycles).

Deposit midpoint charge density and raw charge momentum `Mbar` with the canonical
collection moments and `vbar`. Require every actual midpoint density to be finite
and at least `nfloor` before normalization. The same strict condition applies to
initial and completed endpoint moments. Denominator clipping is therefore
inactive. Evolving `pbar = RN((p0+p1)/2)` is installed before Ohm so the pressure
unknown changes the same electric field and ion residual. Canonical Ohm uses
`nbar`, `ubar`, `Bbar` and private zero inactive
`lapJ` inputs. Gather its finite `Emid` and `Bbar` at the same midpoint positions.
Let `vstar` be the guarded canonical Boris map of `v0` under these fields for `h`,
and `Fmid = faraday_rhs!(Emid) = -curl(Emid)`.

Freeze `Sv = max(1,maxabs(v0))` and `SB = max(1,maxabs(B0))` for the attempt.
The reference 1 is the normalized velocity/field unit. With `Q` denoting the
existing exact rational conversion, define

```
Gv = RN_T((Q(v1) - Q(vstar)) / Q(Sv))
GB = RN_T((Q(B1) - Q(B0) - Q(h)*Q(Fmid)) / Q(SB))
rho = max(maxabs(Gv), maxabs(GB), maxabs(Gp) when pressure is active)
tau = RN_T(Q(atol) + Q(rtol)*Q(rho0))
```

The residual arithmetic retains the original stored operands and rounds once,
including ordinary cases. It does not undo upstream FFT, scatter, normalization,
gather or Boris rounding. It has no measured cost claim. Scales remain fixed;
component errors are never divided by a population or grid count. `rho0` is a
fresh residual at `(v0,B0)` or `(v0,B0,p0)`; nonzero `rho0` requires positive
finite `tau`.

The velocity equation is equality to the represented Boris map. A small residual
is not an exact-arithmetic Lorentz equation, physical-energy certificate,
unconditional stability guarantee or accuracy estimate for a multicell orbit.
The represented odd Fourier derivatives retain their canonical zero-Nyquist
policy. No new divergence projection or exact discrete continuity law is added.

## Orbit-averaged subcycles

`ImplicitHybridStepper(...; subcycles=N)` splits every particle orbit of the
interval into `N` Boris substeps of duration `tau = h/N` inside the same joint
solve. `N` must be a positive power-of-two Int-sized integer (`Bool` and
non-integers are rejected). A power of two keeps `tau` exact while it is
normal, so `N*tau = h` exactly. `step!` rejects `tau < 2*floatmin(T)` before
staging; history and saved reports must satisfy the same bound.

The unknown holds `v^1 ... v^N` for every particle, followed by `B1` and, when
active, `p1`. Its size is `3*N*Nparticles + 3*Ncells` (+`Ncells`). Velocities
are population-major: population `s` with `n_s` particles after `o_s` earlier
particles owns index `3N*o_s + (k-1)*3n_s + (c-1)*n_s + p` for substep `k`,
component `c` and particle `p`. Each substep block starts at `v0`, and `Sv`
uses `v0` only. With `x_0 = x0` and `v^0 = v0`, each substep forms

```text
vbar_k = RN((v^(k-1) + v^k)/2)
xmid_k = wrap(x_(k-1) + (tau/2)*vbar_k)
x_k    = wrap(x_(k-1) + tau*vbar_k)
```

with the guarded coordinate operation; both lifts must be finite. Every
substep midpoint is deposited into one raw charge-density/momentum sum, which
is then divided by `N` (exact for a power of two unless the quotient
underflows). Only these orbit-averaged `nbar` and `Mbar` are checked against
`nfloor`, normalized and passed to Ohm, the electron velocity, the pressure row
and the reports. Individual substep densities never enter Ohm and are not
checked. `Emid` (the ion force for Ohmic transport) and `Bbar` are gathered at
every `xmid_k`, and the velocity rows become

```text
Gv_k = RN_T((Q(v^k) - Q(Boris_tau(v^(k-1); Emid(xmid_k), Bbar(xmid_k)))) / Q(Sv))
```

The Faraday and pressure rows keep the full `h`. The endpoint publishes `v^N`
and the wrapped `x_N`, both recomputed from the accepted unknown. With `N = 1`
every index, rounding and operation order is that of the single-midpoint
method, so results are bitwise identical by construction. The pinned-revision
schema1 continuation is the only independent check of that identity, and it
covers only the isothermal `:identity` path; the other paths are unchecked.

The work receipt sums the particle work over substeps,
`Wp = sum_(k,markers) tau*q*w*((Q(v^(k-1))+Q(v^k))/2) dot Q(Egather_k)`, while `Wi`
uses the orbit-averaged raw `Mbar`. Since `sum_k tau*sum_p q*w*vbar*S(xmid_k)
= h*V*Mbar` cellwise, CIC deposit/gather duality leaves only deposit, gather and
mean rounding in `Wp-Wi`. The Boris identity
`|v^k|^2-|v^(k-1)|^2 = 2*(q/m)*tau*vbar dot E` leaves only the velocity
residual and Boris rounding in `deltaK-Wp`. The six-term identities, the
continuity defect and the isothermal report keep their definitions.

Each residual evaluation costs about `N` times the single-midpoint particle work,
because a second pass recomputes the substep chain for gathering. Krylov
vectors grow by the same factor in the particle block. GMRES must also resolve
the lower block-bidiagonal substep chain, which can need about `N` extra Arnoldi
iterations per solve; large `N` may need larger `max_linear` and `memory`. No
chain preconditioner exists; the Hall and Hall-advection inverses act only on
the magnetic and pressure blocks.

## Joint evolving pressure and physical work

For `EvolvingElectrons`, freeze `Sp=max(1,maxabs(p0))` for the attempt, alongside
Sv/SB. The reference one is the normalized pressure unit. Compute canonical
`ue=ui-J/n`, its divergence and the completed ideal rate at the same midpoint:

```text
Fp = -ue dot grad(pbar) - gamma_grid*pbar*div(ue)
Gp_exact = (Q(p1)-Q(p0)-Q(h)*Q(Fp))/Q(Sp)
Gp = RN_T(Gp_exact)
```

The ordinary and range-complete scalar pressure owners are shared with explicit
evolution. Explicit heating/completion ordering is preserved; this ideal caller
adds no heat. The rounded third norm participates in the same bounded solve.
A fresh final exact pressure norm must also fit Q(tau), so rounded zero alone
cannot accept an out-of-budget equation. Endpoint pressure is copied directly
from the accepted p1 before endpoint moments and Ohm completion.

Initial, old, candidate, midpoint, endpoint and saved pressure must be finite
and nonnegative. No clipping, log transform, post-solve advance, timestep retry
or lagged-pressure predictor exists. The standalone stored Fp must be finite;
a later h factor does not rescue an unrepresentable rate. Nonnegative admission
is not a positivity-preservation theorem. At a partially zero pressure boundary,
a mixed-sign forward-Jv direction can have no admissible positive perturbation;
the bounded solver may reject. The all-cold block has an invariant zero equation,
with actual solver execution still requiring remote acceptance.

The isothermal last_report remains the existing exported 19-field report. Evolving
runs use `(solver=that_common_report, pressure=private_numeric_receipt)`.
The pressure receipt records rounded/exact pressure norms, Sp and gamma_grid,
original stored-operand K/B/Ue changes and six signed measured work defects.
With V=prod(Q(dx)), gamma=Q(gamma_grid), define

```text
Wp = h*sum_markers(q*w*((Q(v0)+Q(v1))/2) dot Q(Egather_mid))
Wi = h*V*sum(Q(raw midpoint M) dot Q(Emid))
WJ = h*V*sum(Q(Jmid) dot Q(Emid))
P  = -h*V*sum(Q(ue) dot Q(gradpbar))
H  = h*V*sum(Q(Fp))/(gamma-1)
R  = V*sum(Q(p1)-Q(p0)-h*Q(Fp))/(gamma-1)
```

Here h denotes the exact represented stored duration. The exact thermal change
obeys deltaUe-H=R. The six terms are
`(deltaK-Wp, Wp-Wi, deltaB+WJ, Wi-WJ-P, R, H+P)` and sum exactly to
`deltaK+deltaB+deltaUe`. R measures pressure solve work; H+P separately retains
advection/compression/force and native derivative/mean/rounding mismatch. These
are actual calculated values, not zero conservation placeholders. Gamma and
energy use the same converted grid coefficient as canonical pressure evolution.
No continuum energy/momentum theorem is transferred to this represented method.

### Ohmic induction and electron heating

Use `HybridModel(TransportElectrons(γ); η)` to advance Ohmic induction in the
same nonlinear midpoint solve. The ion Boris map gathers the ideal electric
force. The magnetic row curls the ideal field and the separate `η*Jmid`
contribution. The pressure row adds `(γ−1)*η*|Jmid|²` from that same current.
This follows the [transport closure](EVOLVING_ELECTRONS.md) force and heating
convention. The timestep advice includes the Ohmic time scale.

The exact report includes `joule_work = h*V*η*sum(abs2,Jmid)`. `Wi` uses the
ideal ion force and `WJ` includes this Joule work. The fourth work defect is
`Wi-WJ-P+joule_work` and the sixth is `H+P-joule_work`. Their sum with the
other four retains the represented total change. The checkpoint and run archive
bind the resistivity and preconditioner in schemas 7, 8 and 9
for `:identity`, `:hall` and `:hall_advection`, respectively. Restore checks
the report identities and retained endpoint state.

## Bounded Newton and GMRES policy

The constructor controls and defaults are:

| Keyword | Default | Meaning |
|---|---:|---|
| `nonlinear_rtol` | `sqrt(eps(T))` | Relative part of fixed dimensionless outer tolerance; below 1 |
| `nonlinear_atol` | `64eps(T)` | Absolute part of outer tolerance |
| `max_newton` | 20 | Maximum accepted Newton updates; zero allows initial-only acceptance |
| `max_linear` | 200 | Maximum Arnoldi iterations per GMRES call |
| `memory` | 20 | Restart basis limit, capped at the actual system dimension |
| `max_backtrack` | 12 | Maximum halvings after alpha=1 |
| `max_jv_shrink` | 8 | Maximum halvings of an inadmissible difference probe |
| `preconditioner` | `:identity` | `:hall` uses old-state Hall coefficients. `:hall_advection` uses current Newton midpoint Hall and transport coefficients. |

These dimensionless defaults are engineering policy without calibration or a
convergence guarantee. Tolerances must be finite, nonnegative and not both zero;
positive supplied tolerances must survive conversion. Linear/memory limits are
positive Int-sized integers. The other limits may be zero.

Directions are scaled by the fixed block scales. The concrete forward-difference
action is `A(p) = [G(z + epsilon*S*p) - G(z)]/epsilon`, initially using
`epsilon = sqrt(eps(T))*max(1,maxabs(z/S))/norm2(p)`. Physical perturbations and
finite-difference components retain their complete stored operands. `A(0)` is
explicitly zero. A nonzero direction must change at least one represented
physical component. Only the owned expected trial-domain error permits bounded
probe shrink. Unresolved, nonfinite or exhausted probes fail visibly.

Restarted Krylov GMRES uses reorthogonalization and an explicit zero
correction. The zero-correction residual is checked first. The
fixed inexact target is `norm2(Gbase)/2`; the internal estimate uses half that
target, which must remain positive. After GMRES, a fresh application of the
actual defined finite-difference action must satisfy
`norm2(A(delta)+Gbase) <= norm2(Gbase)/2`. Krylov status is not acceptance. This
checks the defined action, not its approximation error to a mathematical
Jacobian. CIC stencil transitions provide no differentiability guarantee.

With `preconditioner=:hall`, GMRES applies a right inverse to the magnetic
part of its dimensionless search directions. Freeze the cell means of the
old magnetic field `Bbar` and deposited charge density `nbar` for the interval.
For uniform coefficients and frozen ions, linearizing Hall Faraday about
`Bbar` gives `d(delta B)/dt = -(Bbar⋅grad)curl(delta B)/nbar`.
Using the represented odd Fourier wavevector `k`, the midpoint magnetic
Jacobian is `I - [t×]`, where `t = (dt/(2*nbar))*(Bbar⋅k)*k`. The inverse
uses `(I + [t×] + t*t')/(1 + t⋅t)`. Coefficient setup uses exact stored
operands, then rounds the bounded real matrix to the grid precision. If
`maxabs(t) > inv(sqrt(eps(T)))`, scale `t` to that bound for the
preconditioner. This keeps the inverse's smallest transverse singular value
well above rounding precision while retaining the axis. The matrices are
prepared once when the first Krylov call needs them.

The even, real multiplier preserves Fourier conjugacy. A mode with
`Bbar⋅k=0`, including all mean and odd-derivative-null modes, has the identity
matrix. A purely constant or represented parity-null magnetic input is
copied exactly, and a zero guide field skips FFTs entirely. General magnetic
directions use three forward and three inverse transforms with the existing
Fourier scaling and scratch checks. Their real-space values include FFT
roundoff. Particle velocity and scalar pressure
directions are copied unchanged. GMRES returns the correction in the original
coordinates, so the fresh linear and nonlinear residual checks use the
same physical rows and tolerances for both options. The frozen block
approximates only homogeneous Hall propagation. Its iteration count and
cost on inhomogeneous states remain to be measured.

With `preconditioner=:hall_advection`, the cell means `Bbar`, `nbar`
and `Ubar` of the current Newton base's represented midpoint magnetic
field, charge density and normalized ion flow define a constant-coefficient
approximation. These means are rebuilt before each Krylov solve and stay
fixed throughout that solve. The represented odd Fourier wavevector is
`k`. Set `u = (h/2)*Ubar`, `a = u⋅k` and
`t = (h/(2*nbar))*(Bbar⋅k)*k`. The magnetic midpoint row is

```text
M_B = I + i*(a*I - u*k') - [t×].
```

The term `-i*u*k'` accounts for the divergence part of the linearized
motional Faraday row. For general Krylov directions, the projection
`P = k*k'/|k|²` gives `P*M_B = P`. The transverse solve retains the
resulting shear from the longitudinal component. On that plane, with
`S = I-P` and `z = 1+i*a`, the inverse is
`(z*S+[t×])/(z²+|t|²)`. The denominator has imaginary part `2a` and
is positive real when `a=0`. The independently evolving pressure row
uses `1/(1+i*a)` for homogeneous advection. Ohmic transport adds the bounded
`h*η*|k|²/2` factor to the real transverse diagonal of the magnetic symbol.
Frozen uniform density
makes the pressure-gradient term curl-free and the perturbed Hall
current divergence-free. Particle velocity directions pass through.
Particle orbit response, density feedback and inhomogeneous pressure
compression remain in the full residual.

Before forming the inverse, each mode bounds `|t|∞` and
`sum(abs,u)*sum(abs,k)` by `eps(T)^(-1/4)`. This scaling preserves
the respective directions and bounds the shear and rotation in the
preconditioner. The inverse coefficients use exact arithmetic on the
stored means and derivative symbols, followed by rounding to grid
precision. Opposite modes receive conjugate coefficients. Mean and
represented odd-null modes are identity, with no FFT for an entirely
odd-null input block. General active blocks use the checked resident
Fourier work arrays. The magnetic block uses three forward and inverse
transforms. The pressure block adds one of each and reuses one spectrum
after magnetic output is materialized. The original linear and final
nonlinear residual admission still uses the physical equations.

Backtracking tries `alpha = 1, 1/2, ...` within its limit. A fresh admissible trial
must meet `rho_trial <= (1-alpha/4)*rho_base` or already satisfy `tau`. An unchanged
represented iterate fails. There is no hidden timestep retry or explicit
fallback. After apparent convergence, the complete residual is reconstructed
again from the old snapshots and final unknowns. Only then are endpoint moments,
endpoint Ohm fields and the report prepared; endpoint density/range or canonical
report-derivative failure can still reject the attempt.

`ImplicitHybridConvergenceError` records the reason, most recently completed
attempted block norms (an incomplete block is Inf), tolerance, iteration/call
counts and captured expected-domain cause when available. Evolving failures also
carry a separate optional pressure_residual; old isothermal constructor/display
behavior is retained. Initialization failures
before any residual attempt have zero solve counters/metrics. The internal callback
counts completed Arnoldi iterations. The solver accepts the two built-in
preconditioning modes. Only owned `_ImplicitHybridTrialError` is caught for shrink or
translated into a typed convergence failure. Other canonical exceptions and
cancellation propagate. Counter overflow also propagates before publication.

## Timestep advice

Use `recommended_dt(st; safety=0.25, max_dt=...)` after initialization, with
velocities, moments, `B` and active pressure at the same stored integer time.
The dimensionless `safety` is both a fraction of a cell for particle travel and
a phase budget in radians for the estimated rates. It must be in `(0, 1]` and
remain positive as Float64. The optional `max_dt` is a positive finite cap at
grid precision and defaults to `floatmax(T)`.

For periodic axes `d`, let `K_d` be the largest absolute stored odd-derivative
Fourier symbol and `K = sqrt(sum(K_d^2))`. Even-axis Nyquist modes are omitted.
Use the minimum stored density `nmin`, the norm `Bmax` of the three componentwise
maxima of `abs(B)`, and `a = max(q/m)` across nonempty bound populations. Let
`c_p = Te` for isothermal electrons and `c_p = gamma_grid * max(p) / nmin` for
evolving pressure. The estimate takes the largest of these four rates:

```text
particle travel  max_(s,i,d) abs(v[s,i,d]) / dx[d]
particle gyro    a * Bmax
electron flow    sum_d K_d * (max(abs(ui[d])) + max(abs(J[d])) / nmin)
coupled waves    H/2 + hypot(H/2, F), with H = K^2 * Bmax / nmin
                 and F = K * sqrt(a * (Bmax^2/nmin + c_p))
```

With `subcycles=N`, the particle travel and gyro rates apply to the substep
`dt/N`, so both are divided by `N`; the electron flow, wave and Ohmic rates
are unchanged. The returned interval must also resolve a half substep.

The electron rate uses the triangle bound on `ui - J/n`. The wave model
recovers the upper parallel Hall branch for a uniform cold single-ion state
with the field along the wavevector, and the acoustic estimate for unmagnetized
ions. In spatially varying kinetic states these are frozen-state resolution
scales. The advice is `safety / max(rate)` limited by `max_dt` and the finite
clock range. If all rates vanish, the supplied cap and clock range set the
interval. If the resulting interval cannot resolve a positive half step or
advance the stored clock and count, the method returns zero. It reads the
current state without an FFT, particle advance, residual evaluation or change
to the prior solve report.

These scales omit changes during the coupled interval, including acceleration,
nonuniform compression and kinetic mode coupling. Check interval refinement for
the observables of interest. The advice provides no guarantee of nonlinear
convergence, positivity, or stability. `step!` independently applies all domain,
iteration and residual checks, and each failure preserves the prior state.

## Physical phase, publication and diagnostics

Accepted positions, velocities, B, E, moments and active pe are all integer-time values.
There is no priming or half-velocity conversion. Count zero has stored-zero time
and timestep history and no successful report. An advanced state has positive
finite time and positive resolved `last_dt <= time`; time advances by actual stored
additions, never `count*h`. Positive `dt` requires a resolved half step and strict
stored clock progress. An originally nonzero timestep that converts to stored
zero is rejected, including a tiny negative value that becomes -0. An originally zero timestep validates the
ready state and returns without staging or changing the report.

All calculations use private state. Same-type particle replacement leaves,
endpoint fields, counts, clock and report are prepared before the first public
store. Publication preserves the public `ParticleSet` objects and field arrays;
particle leaf arrays are replaced. No resize, validation, deposition, solve or
report calculation follows the first store. Recoverable failure leaves public
state and the previous report unchanged; private work may change. Fatal resource
failure, protected memory and concurrent mutation are outside this boundary.

`implicit_hybrid_diagnostics(st, species)` returns the synchronous energy and
momentum budgets, clock, zero velocity-time offset and last accepted report.
The common solver report retains velocity/B residual blocks, scales, costs and
canonical endpoint
electron free energies, pressure work and a density-continuity defect. With the
actual canonical `ue = ui - J/n`, represented midpoint `gradp` and raw `Mbar`,

```
pressure_work = RN_T(-h * sum(ue · gradp_mid) * cell_volume)
continuity_defect = RN_T(maxabs(Q(n1)-Q(n0)+Q(h)*Q(div(Mbar))))
free_energy_defect = RN_T(Q(F1_T)-Q(F0_T)+pressure_work_exact-joule_work)
```

Work and the continuity combination accumulate stored factors exactly before
final rounding. The standalone canonical `div(Mbar)` must complete first; this
family does not fuse its range with a later h factor. `F0_T` and `F1_T` come from
the canonical closure energy owner (with explicit pe for evolving runs). NaN
endpoints reject; if either endpoint is infinite, the report uses `:unresolved_free_energy_range` and
`free_energy_defect = nothing`. Finite endpoints use `:represented_reservoir`;
the resulting work/defect may themselves exceed T's range. The separate canonical
[complete-budget source](HYBRID_DIAGNOSTIC_RANGE_PLAN.md#current-complete-budget-source-2026-11-02)
retains original reservoir expressions for range-sensitive totals; it does not
change this report's represented F0_T/F1_T boundary or its unresolved policy.

The common report is a represented-reservoir diagnostic, not an exact electron-work theorem.
For evolving runs the separate exact pressure receipt above supplies the full
K/B/Ue split even when a displayed endpoint energy is infinite.
The isothermal free-energy secant leaves continuity and nonlinear chain-rule/work
defects, in addition to the actual normalization, quadrature, FFT, moment and
Boris rounding. The [Stanier–Chacón–Chen reference](https://arxiv.org/abs/1803.07158)
advances electron pressure and uses its own compatible discretization and orbit
averages. Its energy/momentum theorem is not transferred to this spectral/CIC,
single-midpoint represented-map method.

## Checkpoint and archive

`save_checkpoint(path, st, species)`, `load_checkpoint!(st, species, path)` and
`archive_run(path, st, species; rng_seed, ...)` and
`load_archive!(st, species, path)` share `:implicit_hybrid_midpoint`, with unchanged
identity schemas 1 and 2 for isothermal and evolving pressure, respectively.
The Hall option uses schemas 3 and 4 for those respective closures.
Hall advection uses schemas 5 and 6. Ohmic transport uses schemas 7–9 and
binds its coefficient and matching preconditioner. A stepper with
`subcycles > 1` uses the corresponding schema plus nine (10–18), and its
configuration adds `subcycles = N` and
`quadrature_policy = :orbit_averaged_power_two_substep_midpoint_v1`.
`subcycles = 1` keeps schemas 1–9 and their configurations unchanged, so
restore across different subcycle counts is rejected. Archive restore verifies the `load_run`
checksum and delegates to the same guarded prepared restore.
The existing atomic writer and schema-4 archive
checksum remain the file owners. The seed is provenance; this family has no RNG.

The exact payload keys are `integrator`, `schema`, `configuration`, `phase`,
`initialized`, `species`, `fields`, `floor_count`, `time`, `step`, `last_dt` and
`last_report`. Configuration includes D/T/grid n/L/dx, the exact fixed normalized
model/CIC/charge-mass binding, all resolved controls, and residual/quadrature/
phase/moment/derivative/density/field/norm/solver policy tags. Unknown keys,
other families/versions and mismatched fixed policy are rejected. The
evolving-pressure schemas also bind pressure mean/residual/norm/work policy
and the original model/closure/gamma type, effective grid gamma,
original gamma exact numerator/denominator
strings and original Float64 model scalars. This lossless fixed signature retains
no mutable BigFloat backing; it never replaces or parses a destination model.
Different original gammas that round to the same grid gamma still mismatch.
Identity schemas keep their original tuples and report layouts. The matching
destination owns its FFT and GMRES scratch. Each preconditioner's coefficients are rebuilt from the next solve's
duration and physical state. The original checkpoint stores no coefficients. Known
exact numeric pressure receipts have explicit type/norm/gamma/signed-identity
checks. The fixed configuration goes through the canonical graph validator.

Only initialized completed states can be saved. Ordered x/v/weight/ID/tag/q/m
and every public `_hybrid_field_state` array are saved verbatim: n/ui/B/E/J/pe/
gradp/ninv/lapJ and the correctly empty scalar CGL roles. Public inactive lapJ
values are exposed state and survive restoration; residual Ohm inputs are
separate private zero arrays. Floor count must be zero. The typed last report
must match clock/history and fixed-control metadata bounds. Saved reports are
history metadata, not proof of the unavailable preceding solve.

Restore validates destination storage, owner identity and cached immutable
binding while allowing stale destination physical values, particle q/m, counts,
clock, initialization and report. Incoming ordinary arrays must be finite,
independent and detached from destination public/private/grid storage; incoming
strict density and complete phase/report policy validate. All incoming state is
detached again, complete same-type replacement leaves and counts are prepared,
and solver capacity is reserved for the incoming local counts before any public
store. The species count/order and cached q/m must match; local particle counts
may change. No initialization, redeposition, Ohm recomputation, solve, projection
or leapfrog migration is performed. No midpoint/initial guess/Jv/Krylov/FFT work,
plans or other scratch is persisted.

## Acceptance status

`test_implicit_hybrid.jl` exercises this family end to end on Julia 1.12.7 and
1.13.3, Float32 and Float64: construction on a uniform lattice with two ion
species, `init!`, `step!`, diagnostics and a zero-`dt` no-op; a fixed-point
oracle solving the represented coupled equations by exact `Rational{BigInt}`
Picard iteration (independent of the Newton/GMRES owner) matching accepted
velocities, wrapped endpoint coordinates, the unchanged uniform `B` and the
endpoint Ohm field within a bounded multiple of the stored solve tolerance;
`step!`-before-`init!`, nonpositive/nonfinite `dt` and public-field corruption
rejections leaving state and prior report bitwise intact; a bounded-solver
exhaustion (`max_newton = 0`) failing as `ImplicitHybridConvergenceError` with
untouched state and report; and checkpoint save/restore into a separately
constructed destination continuing bitwise through further steps.

The spatial amplification control in `test_implicit_hybrid.jl` seeds each
fundamental circular polarization separately in 1D. With a single positive-ion
population and a marker at every grid node, the helical mode has zero
longitudinal velocity, constant density `n` and fixed guide field `Bx`. Write
`U = vy + i*vz` and `W = By + i*Bz` for the ion and magnetic mode amplitudes,
and let `k` be the signed wavenumber. At midpoint, the nodal Boris velocity
satisfies the centered Lorentz equation. The motional electric force cancels
its ion magnetic force, and the transverse current is `-k*W`. The resulting
independent linear operator is

```text
A = i*Bx * [0          (q/m)*k/n;
            k          k^2/n    ]
```

The test compares all accepted velocity and magnetic samples to
`(I-h*A/2)^(-1)*(I+h*A/2)` applied to the initial amplitudes. The two step sizes
sample a small Hall phase and a Hall phase of order one, in both Float32 and
Float64. This gives a spatial oracle for one closed physical subspace.
The timestep controls exercise the cold uniform Hall/gyro and pressure-wave
scales, zero Nyquist and zero-rate caps. Resolution and nonlinear convergence
across nonuniform kinetic states still require independent measurements.

Still open for 005B/C acceptance: general non-uniform residual oracles,
temporal-order and dispersion measurements, continuous/discrete work
and momentum error ledgers, compiler/JET coverage of the package-located frames,
resource/performance budgets, and orbit-average and dissipative extensions.
The Hall right preconditioner still needs an independent Fourier-mode inverse
check, cold Hall and coupled-pressure convergence comparisons, null-mode and
range cases on both precisions, and matching-schema raw/archive replay.
Hall advection also needs an independent non-solenoidal magnetic inverse
check, translated Hall and pressure wave cases, opposite and null Fourier
mode checks, fixed-control restart, and matched-residual whole-call cost.
Evolving-pressure source is now implemented; its new actual spatial,
independent four-node pressure-row, two-way coupling, cold/positivity/failure,
full schema2 raw/archive and original BigFloat coefficient controls remain
unexecuted pending exact-revision GitHub. The focused workflow also generates
advanced schema1 raw/archive files at pinned pre-pressure b8a5e7d in a separate
process and requires new-code restore/further continuation on both Julia lines;
that compatibility execution is pending. `test_implicit_hybrid_subcycle.jl`
covers `subcycles` (explicit N=1 equals the default, BigFloat substep oracle, momentum invariant,
work duality, schemas 10/11 and admission); its hosted execution is pending.
