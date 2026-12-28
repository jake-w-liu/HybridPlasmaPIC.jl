# Synchronous coupled implicit hybrid

`ImplicitHybridStepper` advances every ion velocity, the magnetic field and
any independent electron pressures in one bounded nonlinear solve
(Newton with restarted GMRES). All state lives at integer time levels.

```julia
st = ImplicitHybridStepper(g, model, CIC(), species;
    preconditioner = :identity, subcycles = 1)
# Load full-time velocities, seed st.fields.B (and st.fields.pe for
# evolving or transport electrons), then:
init!(st, species)
dt = recommended_dt(st)
step!(st, species, dt)
d = implicit_hybrid_diagnostics(st, species)
```

`init!` wraps positions and computes the initial moments and Ohm fields.

## Supported model

- Periodic `FourierGrid` in 1D3V, 2D3V or 3D3V. Pass `CIC()`, `TSC()` or
  `PCS()` as the third constructor argument. The same spline deposits density
  and momentum and gathers electric and magnetic fields at every lifted
  orbit midpoint. It also deposits the initial and final moments.
- Serial CPU, Float32 or Float64, nearest rounding with gradual underflow.
- An ordinary `Vector` of Vector-backed populations. Every population is
  mobile, with finite positive charge and mass and finite nonnegative weights.
- Electron closures:
  - `IsothermalElectrons(Te)`: finite nonnegative `Te`; pressure `Te*n`.
  - `EvolvingElectrons(γ)`: an independent pressure unknown; `γ` finite and
    greater than one at grid precision; exact zero pressure is admitted.
  - `TransportElectrons(γ)` with constant `η ≥ 0`: evolving pressure plus
    Ohmic induction and Joule heating ([below](#ohmic-induction-and-electron-heating)).
  - `ConductingElectrons(γ; κ)`: Ohmic transport with isotropic electron
    heat conduction.
  - `FieldAlignedConductingElectrons(γ; κ_parallel, κ_perpendicular)`:
    Ohmic transport with anisotropic conduction at the coupled midpoint.
  - `FluxLimitedConductingElectrons`, `FieldAlignedFluxLimitedConductingElectrons`
    and `FieldAlignedSpitzerConductingElectrons` apply a harmonic flux cap.
    See [heat conduction](#electron-heat-conduction).
  - `EvolvingCGLElectrons(minimum_B)` advances perpendicular and parallel
    pressure with a heat-flux-free gyrotropic stress. See [evolving gyrotropic
    electrons](#evolving-gyrotropic-electrons).
- `η > 0` requires a transport or conducting closure. All closures require
  `ηH = de2 = 0`.
- The density floor `nfloor` must stay positive at grid precision.

Evolving scalar pressure closures support [prescribed electron heating](#prescribed-electron-heating).
This stepper runs on the serial CPU with mobile collisionless ions.

The normalization is the hybrid ion/Alfvén convention:
`n = sum(q_s*n_s)`, `ui = sum(q_s*n_s*u_s)/n`, `J = curl(B)`, and

```text
E = -ui × B + (J × B)/n - grad(pe)/n
```

Magnetic energy has coefficient 1/2. Species use the canonical Boris map with
their own charge and mass.

The species count, order, owner objects and cached charge/mass are fixed at
construction; a ready call rejects changed charge, mass or particle counts.
Construct a new stepper to change them. Re-running `init!` resets the clock
and solve history. The busy guard rejects reentry; it is not a thread-safe
lock, so use a separate state and grid for concurrent work.

## Represented coupled equations

The unknown is all new particle velocities `v1` and every component of `B1`
(plus `p1` for evolving pressure), giving size `3*Nparticles + 3*Ncells`
(`+Ncells` with pressure). Each residual evaluation forms

```text
vbar   = RN((v0+v1)/2),   Bbar = RN((B0+B1)/2)
ellmid = x0 + (h/2)*vbar,  ell1 = x0 + h*vbar
```

with the guarded coordinate operation; both lifts must be finite. Wrapped
`ellmid` is the common deposition/gather point; wrapped `ell1` is published
only after success. Multicell lifts are admitted.

Midpoint charge density and raw charge momentum `Mbar` are deposited with
`vbar`. Every midpoint, initial and endpoint density must be finite and at
least `nfloor`, so denominator clipping never activates. Ohm uses `nbar`,
`ubar`, `Bbar` and (when evolving) `pbar = RN((p0+p1)/2)`; `Emid` and `Bbar`
are gathered at the midpoint positions. With `vstar` the Boris map of `v0`
under those fields and `Fmid = -curl(Emid)`, the residual blocks are

```text
Gv  = RN_T((Q(v1) - Q(vstar)) / Q(Sv))
GB  = RN_T((Q(B1) - Q(B0) - Q(h)*Q(Fmid)) / Q(SB))
rho = max(maxabs(Gv), maxabs(GB), maxabs(Gp) when pressure is active)
tau = RN_T(Q(atol) + Q(rtol)*Q(rho0))
```

`Q` is exact rational conversion; each block rounds once.
`Sv = max(1, maxabs(v0))` and `SB = max(1, maxabs(B0))` are frozen for the
attempt. `rho0` is the residual at the old state. A small residual means
equality to the represented Boris map, not an exact Lorentz equation, an
energy certificate or a stability guarantee. Odd Fourier derivatives keep
their zero-Nyquist policy; there is no divergence projection.

## Orbit-averaged subcycles

`subcycles=N` splits each particle orbit into `N` Boris substeps of
`tau = h/N` inside the same joint solve. `N` must be a positive power of two
(`Bool` is rejected), which keeps `tau` exact while it is normal.
`step!` rejects `tau < 2*floatmin(T)` before staging.

The unknown holds `v^1 ... v^N` per particle, then `B1` (and `p1`); its size
is `3*N*Nparticles + 3*Ncells` (`+Ncells`). Each substep forms

```text
vbar_k = RN((v^(k-1) + v^k)/2)
xmid_k = wrap(x_(k-1) + (tau/2)*vbar_k)
x_k    = wrap(x_(k-1) + tau*vbar_k)
Gv_k   = RN_T((Q(v^k) - Q(Boris_tau(v^(k-1); Emid(xmid_k), Bbar(xmid_k)))) / Q(Sv))
```

All substep midpoints are deposited into one raw sum and divided by `N`.
Only these orbit-averaged `nbar` and `Mbar` are checked against `nfloor` and
feed Ohm, the pressure row and the reports. `Emid` and `Bbar` are gathered at
every `xmid_k`. The Faraday and pressure rows keep the full `h`. The step
publishes `v^N` and wrapped `x_N`. With `N = 1` every operation is identical
to the single-midpoint method, so results match bitwise.

Particle work sums over substeps,
`Wp = sum_(k,markers) tau*q*w*((Q(v^(k-1))+Q(v^k))/2)·Q(Egather_k)`, while
`Wi` uses the orbit-averaged `Mbar`. The matched spline weights make these
expressions equal in exact arithmetic. `Wp-Wi` measures the rounding defect.

Cost: each residual is about `N` times the particle work, Krylov vectors grow
by `N` in the particle block, and GMRES may need about `N` extra iterations to
resolve the substep chain. Large `N` may need larger `max_linear` and
`memory`. The optional Boris-chain preconditioner targets the dependence
on the preceding substep velocity, with an option to include the Fourier
field blocks.

## Joint evolving pressure and physical work

For `EvolvingElectrons`, `Sp = max(1, maxabs(p0))` is frozen with `Sv`/`SB`.
With `ue = ui - J/n` at the midpoint:

```text
Fp = -ue·grad(pbar) - gamma_grid*pbar*div(ue)
Gp = RN_T((Q(p1) - Q(p0) - Q(h)*Q(Fp)) / Q(Sp))
```

A fresh exact pressure norm must also fit `Q(tau)`, so a residual that rounds
to zero cannot accept an out-of-budget equation. Initial, candidate, midpoint,
endpoint and saved pressure must be finite and nonnegative. There is no
clipping, log transform, retry or lagged predictor; nonnegative admission is
not a positivity theorem, and the solver may reject near a zero-pressure
boundary.

Isothermal runs report the exported 19-field `ImplicitHybridSolveReport`.
Evolving runs report `(solver, pressure)`, where `pressure` holds the exact
pressure norms, `Sp`, `gamma_grid`, the K/B/Ue changes and six work defects.
With `V = prod(Q(dx))` and `gamma = Q(gamma_grid)`:

```text
Wp = h*sum_markers(q*w*((Q(v0)+Q(v1))/2)·Q(Egather_mid))
Wi = h*V*sum(Q(raw midpoint M)·Q(Emid))
WJ = h*V*sum(Q(Jmid)·Q(Emid))
P  = -h*V*sum(Q(ue)·Q(gradpbar))
H  = h*V*sum(Q(Fp))/(gamma-1)
R  = V*sum(Q(p1)-Q(p0)-h*Q(Fp))/(gamma-1)
```

The six terms `(deltaK-Wp, Wp-Wi, deltaB+WJ, Wi-WJ-P, R, H+P)` sum exactly to
`deltaK+deltaB+deltaUe`. `R` measures pressure-solve error; `H+P` holds
advection/compression and derivative/rounding mismatch. No continuum
energy/momentum theorem is claimed.

### Ohmic induction and electron heating

`HybridModel(TransportElectrons(γ); η)` adds Ohmic induction to the same
midpoint solve. The ion Boris map gathers the ideal electric force; the
magnetic row curls the ideal field plus `η*Jmid`; the pressure row adds
`(γ-1)*η*|Jmid|²`. This follows the [transport closure](EVOLVING_ELECTRONS.md)
convention. Several ion species have the
[friction of each species](EVOLVING_ELECTRONS.md#friction-with-several-ion-species), taken from the
midpoint moments: each is pushed by its own field, and the electrons get the heat of all.
The report adds this heat as `joule_work`, which is `h*V*η*sum(abs2, Jmid)` for one species; the fourth
defect becomes `Wi-WJ-P+joule_work` and the sixth `H+P-joule_work`, keeping
the exact total.

### Prescribed electron heating

```julia
st = ImplicitHybridStepper(g, model, CIC(), species;
    electron_heat_power_density = 0.02,
    electron_heat_envelope = (times = (0.0, 1.0, 2.0), gains = (0.0, 1.0, 0.0)),
    electron_heat_energy_limit = 0.01)
```

With any evolving pressure closure, `electron_heat_power_density` is a
nonnegative energy per unit physical volume and simulation time. Supply a
scalar or a one-based array with the same shape and indexing as `fields.pe`.
The constructor owns a copy of the array. A uniform grid profile reduces to
the scalar policy. Omit the envelope for constant power. An envelope is
piecewise linear with nonnegative gains and strictly increasing nonnegative
times. Its gain is zero outside the knot interval. Power, knots and capacity
round to grid precision, and nonzero settings must survive conversion.

The heat clock records an exact sum of step durations. The reader
checks its binary spacing against the minimum supported interval of
`2floatmin(T)`. It checks the sum of the first two durations by an
exact split into representable parts. For longer histories it bounds
the accumulated rounding error relative to the published time.
The same checks apply to the opening of the latest step.

Let `s` be the exact sum of the represented durations of accepted steps and
`Pᵢ` the prescribed power density at cell `i`. The total power at unit gain
is `Ptotal = V*sum(Pᵢ)`. With an unbounded source the delivered exposure
`D(s)` equals the envelope integral from zero to `s`. With initial energy
limit `E0` and positive `Ptotal`, `D(s)` is that integral capped at
`E0/Ptotal`. Zero capacity gives zero dose. Zero power without a capacity
uses the source-free policy. A zero-power reservoir retains its full energy.
Every step uses the following exact dose.

```text
A     = D(s+Q(h)) - D(s)
Δpeᵢ  = (gamma-1)*Pᵢ*A
Wheat = Ptotal*A
Gpᵢ   = RN_T((Q(p1ᵢ)-Q(p0ᵢ)-Q(h)*Q(Fpᵢ)-Δpeᵢ)/Q(Sp))
```

The dose is fixed for all residual evaluations in that interval, including
Newton probes, backtracking and the final pressure check. The intrinsic rate
`Fp` retains advection, compression, and any enabled Joule and conduction
terms. Independent particle subcycles share the one pressure dose over `h`.
If the intrinsic rate vanishes, each pressure rises by `Δpeᵢ` up to the
represented solve tolerance. A step that reaches depletion preserves the
profile's spatial proportions and spends only the remaining energy. A
rejected solve leaves the heat phase and reservoir at the last accepted state.

The heated report adds `external_heat_work = Wheat` and records `joule_work`
for all heated closures, with zero Joule work in the adiabatic closure.
The pressure residual energy is `R = deltaUe - H - Wheat`, where `H` is the
represented intrinsic pressure-rate work. The six signed pressure defects
sum to `deltaK + deltaB + deltaUe - Wheat`. The diagnostics expose the profile,
unit-gain total power, exact elapsed clock, recent and cumulative heat supply
under `external_heat`. For a finite reservoir, its remaining energy is
`E0 - cumulative_work`.

### Electron heat conduction

`HybridModel(ConductingElectrons(γ; κ); η)` adds constant isotropic heat
conduction to the joint pressure row. Each nonlinear evaluation, including
the accepted midpoint, takes the temperature `Θ = pbar/nbar` from its
current pressure and deposited density.
It adds `RN_T(γ-1)*κ*L(Θ)` to the signed pressure rate using the same
[full Fourier Laplacian and removal of the mean](EVOLVING_ELECTRONS.md#constant-isotropic-conduction)
as the explicit closure. Conductive heat has exactly zero global sum
before the complete pressure rate is rounded. The existing pressure
work receipt includes the final represented rate and its rounding.

Conduction enters the pressure equation. The ideal ion force and Ohmic
work still use their paired midpoint fields. Orbit subcycling keeps one
pressure solve over the full interval. Finite nonnegative pressures are
required at every accepted phase. The Fourier operator and midpoint
time discretization do not give a positivity theorem. A nonzero
conductivity must survive grid conversion. `κ = 0` uses the existing
Ohmic transport arithmetic without conduction scratch.

For `FieldAlignedConductingElectrons`, the tensor at each grid point is
`κ_perpendicular*I + (κ_parallel-κ_perpendicular)*Bbar*Bbar'/dot(Bbar,Bbar)`.
It is rebuilt from the current trial midpoint. The existing real odd-gradient
operator supplies cross terms and separate diagonal Nyquist complements.
Unequal grid coefficients require a nonzero magnetic field at every node of
the midpoint and both endpoints. Equal coefficients reduce to the isotropic
map. Both zero coefficients skip conduction entirely. The exact mean-zero
transport source enters the same combined pressure balance.

The [limited closures](FLUX_LIMITED_ELECTRON_CONDUCTION.md) recompute the
classical flux and the cap `α*pbar*sqrt(Θ/electron_mass)` at each trial
midpoint. The Spitzer law multiplies the reference conductivity by
`(Θ/reference_temperature)^(5/2)`. The complete odd and Nyquist flux shares
one cap per node. Unequal reference coefficients require a magnetic direction
even if they round to the same grid value. With active limiting the pressure
must be strictly positive everywhere or zero everywhere at each accepted
state and trial midpoint. Probes with mixed cold and warm nodes are inadmissible.
The solver reuses its arrays for the heat flux and the pressure rate.

## Bounded Newton and GMRES policy

| Keyword | Default | Meaning |
|---|---:|---|
| `nonlinear_rtol` | `sqrt(eps(T))` | Relative part of the outer tolerance; below 1 |
| `nonlinear_atol` | `64eps(T)` | Absolute part of the outer tolerance |
| `max_newton` | 20 | Maximum Newton updates; 0 allows initial-only acceptance |
| `max_linear` | 200 | Maximum Arnoldi iterations per GMRES call |
| `memory` | 20 | Restart basis size, capped at the system dimension |
| `max_backtrack` | 12 | Maximum halvings after `alpha = 1` |
| `max_jv_shrink` | 8 | Maximum halvings of an inadmissible difference probe |
| `preconditioner` | `:identity` | `:identity`, `:hall`, `:hall_advection`, `:boris_chain` or `:hall_advection_chain` |
| `subcycles` | 1 | Power-of-two particle substeps |

The defaults are engineering policy, not calibrated. Tolerances must be
finite, nonnegative and not both zero.

The Jacobian action is a forward difference,
`A(p) = [G(z + epsilon*S*p) - G(z)]/epsilon` with
`epsilon = sqrt(eps(T))*max(1, maxabs(z/S))/norm2(p)`.

Each GMRES solution leaves a part of the residual. The first one may leave a quarter.
A later one may leave the part by which the last linearization missed the new residual,
between `eps(T)^(1/4)` and a quarter. This is choice 1 of
[Eisenstat and Walker (1996)](https://doi.org/10.1137/0917003): a better solution of a
worse linear model gains nothing. No solution has to be better than half of the outer
tolerance.

After GMRES, a fresh application must satisfy `norm2(A(delta)+Gbase) <= norm2(Gbase)/2`; Krylov
status alone is not acceptance. Backtracking tries `alpha = 1, 1/2, ...` and
requires `rho_trial <= (1-alpha/4)*rho_base` or `rho_trial <= tau`.
The solver compares the represented residuals against the exact
Armijo bound so that rounding cannot admit a larger trial.
After apparent convergence the residual is rebuilt from the old state and final
unknowns before endpoint moments and the report are formed. There is no
hidden timestep retry.

The hybrid, spectral EM and Yee EM steppers check the reported solver counts
at restart. Acceptance without a Newton update takes exactly two residual
evaluations. Each update requires at least one Arnoldi iteration, a fresh
Jacobian action on the correction and an accepted trial. The upper bound
includes the allowed probe halvings, GMRES restarts and reported backtracks.
These checks verify that counts fit the solver policy. They cannot replay
the individual iterations from a completed state.

**`:hall`** and **`:hall_advection`** solve the magnetic rows of the linear
equations for fixed ion orbits. A change `b` of the new magnetic field then
changes the current at the midpoint by `curl(b)/2`, and its rows are

```text
b + curl(b × w + curl(b) × g + r*curl(b))
w = (h/2)*u_e,   g = (h/2)*B/n,   r = (h/2)*η
```

The electron velocity `u_e`, `B` and `n` belong to the midpoint of the last
Newton iterate and differ from cell to cell. An inner GMRES of at most 8 steps
solves these rows and stops at a tenth of their residual. Each of its steps needs
only transforms, while a product with the whole Jacobian moves every particle.
This inverse is an iteration and no fixed matrix, so the outer GMRES keeps the
preconditioned field rows of every basis vector
([Saad 1993](https://doi.org/10.1137/0914028)).

The inner iteration is itself preconditioned with the exact inverse for uniform
coefficients. The two choices differ only there and in the pressure row.

`:hall` uses the Hall term with the cell means of the old `B` and `n`. For odd
Fourier wavevector `k`, its matrix is `I - [t×]` with
`t = (dt/(2*nbar))*(Bbar·k)*k`, inverted as `(I + [t×] + t*t')/(1 + t·t)`.
`t` is capped at `inv(sqrt(eps(T)))`.

`:hall_advection` rebuilds the cell means `Bbar`, `nbar`, `Ubar` at each
Newton base. With `u = (h/2)*Ubar`, `a = u·k`,
`t = (h/(2*nbar))*(Bbar·k)*k`:

```text
M_B = I + i*(a*I - u*k') - [t×]
```

On the transverse plane (`S = I - k*k'/|k|²`, `z = 1 + i*a`) the inverse is
`(z*S + [t×])/(z² + |t|²)`. The pressure row uses `1/(1 + i*a)`. Ohmic
transport adds `h*η*|k|²/2` to the transverse diagonal. Each mode bounds
`|t|∞` and `sum(abs,u)*sum(abs,k)` by `eps(T)^(-1/4)`.

With conduction, the pressure inverse is
`1/(1 + h*RN_T(γ-1)*κ*|k_full|²/(2*nbar) + i*a)`, with a cap
`eps(T)^(-1/4)` on its conductive diagonal addition. The pressure block
retains pure Nyquist conduction while the magnetic block and advection
use the odd symbols. For field-aligned transport, the preconditioner uses
`max(κ_parallel, κ_perpendicular)` as the isotropic spectral envelope while
the physical residual retains the midpoint tensor. Limited heat uses the
classical envelope before saturation. For Spitzer transport the solver scales
it using the maximum exact temperature at the accepted Newton base.
The mean mode and particle directions pass through
unchanged. Acceptance still uses the unpreconditioned physical residual.
Neither preconditioner models the response of the particle orbits, and the
pressure row keeps uniform coefficients.

[`implicit_hybrid_steps.jl`](../benchmark/implicit_hybrid_steps.jl) compares single steps with those
of an earlier revision. The solution of the rows with varying coefficients
[saved a half to three quarters of the products](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51502015284) in waves and fronts of finite size.

**`:boris_chain`** applies when `subcycles > 1`. At each accepted Newton
base it freezes the magnetic field gathered on each particle's substep
orbit. For substep `j`, let `R_j` be the Cartesian Boris Cayley rotation
at this field and `dt/subcycles`. In the normalized Jacobian the left-hand
particle block has unit diagonal and `-R_j` coupling to the preceding
substep. The inverse solves `z_1 = r_1` and
`z_j = r_j + R_j*z_(j-1)` in order. It retains the first substep and all
magnetic and pressure directions. **`:hall_advection_chain`** applies the
same recurrence together with the Fourier blocks above.

The chain holds nine rotation coefficients per particle and later substep.
Setup uses gathered fields from the existing base residual. It adds no
residual or finite-difference evaluations, reuses consecutive identical
gathers within a population, and keeps the original Newton,
GMRES, and backtracking budgets. The physical residual and line search still
include the displaced orbit, coupled fields, and pressure. Qualification
should compare the recurrence with direct triangular substitution, including
zero field and oblique rotations, and compare setup time, Arnoldi iterations
and time to the same unpreconditioned residual in a stiff orbit case.
Check that a rejected solve preserves the prior published report and state.
Compare uninterrupted continuation with raw and archive restart for both
chain modes.

Failure throws `ImplicitHybridConvergenceError` with the reason, the last
completed block norms (`Inf` for an incomplete block), tolerance, iteration
counts and the captured cause; evolving runs add `pressure_residual`. Other
exceptions propagate.

### Time to a given error

[`implicit_time_to_error.jl`](../benchmark/implicit_time_to_error.jl) runs waves of the length
of the box with the implicit model and with its explicit partner, and compares both with a
much finer explicit run. Without particle noise the implicit steps have
[the orders 1.95 to 2.00](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51504468637). With warm ions the errors stop near 6e-5, where the
noise of the ions excites the shortest waves, whose phase no long step follows. These are the
times in seconds of [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51504468637) on one thread:

| Relative error below | 0.1 | 0.01 | 0.001 |
|---|---:|---:|---:|
| explicit | 0.020 | 0.023 | 0.028 |
| implicit, `:hall_advection` | 0.15 | 0.35 | 0.65 |
| the same with `nonlinear_rtol = 1e-5` | 0.12 | 0.30 | 0.46 |
| implicit, `:identity` | 6.72 | 6.72 | 6.79 |

For these waves the explicit model is therefore faster at every error, because it divides
only the step of the magnetic field. The preconditioner is needed at every step size.

## Timestep advice

`recommended_dt(st; safety=0.25, max_dt=floatmax(T))` estimates a step from
the initialized state. `safety ∈ (0, 1]` is both a cell-crossing fraction and
a phase budget in radians; `max_dt` is a positive finite cap.

Let `K_d` be the largest odd-derivative Fourier symbol on axis `d`,
`K = sqrt(sum(K_d^2))`, `nmin` the minimum density, `Bmax` the norm of the
componentwise maxima of `|B|`, and `a = max(q/m)` over nonempty populations.
`c_p = Te` (isothermal) or `gamma_grid*max(p)/nmin` (evolving). The advice is
`safety / max(rate)` over:

```text
particle travel  max_(s,i,d) |v[s,i,d]| / dx[d]          (divided by N)
particle gyro    a * Bmax                               (divided by N)
electron flow    sum_d K_d * (max|ui[d]| + max|J[d]| / nmin)
coupled waves    H/2 + hypot(H/2, F),  H = K^2*Bmax/nmin,
                 F = K*sqrt(a*(Bmax^2/nmin + c_p))
Ohmic            η * K^2
ion friction     η * max(n) * max(q^2/m) / min(q)     (several resistive species)
conduction       RN_T(gamma_grid-1)*κ*sum_d max(k_full[d]^2)/nmin
```

For Spitzer heat, the advice scales the largest reference conductivity by
`(max(p)/(nmin*reference_temperature))^(5/2)` in log space.
`N = subcycles`. The wave model recovers the parallel Hall branch for a
uniform cold plasma and the acoustic speed for unmagnetized ions. The result
is capped by `max_dt` and the clock range, and is zero if it cannot resolve a
half substep or advance the clock. The call does no FFT, solve or state
change. These are frozen-state scales with no convergence, positivity or
stability guarantee; check refinement for the observables of interest.

## Physical phase, publication and diagnostics

Accepted positions, velocities, `B`, `E`, moments and `pe` are all at integer
time; there is no half-step priming. Time advances by stored additions.
Positive `dt` must resolve a half step and advance the stored clock; a nonzero
`dt` that rounds to zero is rejected. `dt = 0` validates the state and
returns without change.

All work is staged privately and published at once. A recoverable failure
leaves the public state and previous report unchanged.

`implicit_hybrid_diagnostics(st, species)` returns energy and momentum
budgets, the clock and the last report. The report includes residual blocks,
scales, iteration counts, endpoint electron free energies and:

```text
pressure_work      = RN_T(-h * sum(ue·gradp_mid) * cell_volume)
continuity_defect  = RN_T(maxabs(Q(n1) - Q(n0) + Q(h)*Q(div(Mbar))))
free_energy_defect = RN_T(Q(F1_T) - Q(F0_T) + pressure_work_exact - joule_work - external_heat_work)
```

Runs without prescribed heat use zero for `external_heat_work` in this formula.
If either endpoint free energy is infinite, the report records
`:unresolved_free_energy_range` and `free_energy_defect = nothing`. These are
represented diagnostics, not an exact electron-work theorem; for evolving runs
the exact pressure receipt gives the full K/B/Ue split. The
[Stanier–Chacón–Chen](https://arxiv.org/abs/1803.07158) energy theorem is not
transferred to this spectral method.

## Evolving gyrotropic electrons

Before `init!`, seed both arrays returned by
`gyrotropic_electron_pressures(st)` with strictly positive pressure and seed
`st.fields.B` with the divergence-free guide and perturbation. The same
pressure arrays remain exposed at each accepted integer time. This closure
uses ideal massless electrons with `η = ηH = de2 = 0`. It supports
`:identity`, `:hall` and the orbit `:boris_chain` preconditioner.

The nonlinear unknown contains both endpoint pressures. The trial midpoint
uses the actual orbit-averaged density and velocities, with
`u_e = ui - J/n`. For `b = B/|B|` and `A = bb:∇u_e`, the two
represented pressure rates use

```text
P_e   = p_perp I + (p_parallel - p_perp) bb
E     = -u_e × B - div(P_e)/n
F_perp     = -div(p_perp u_e) - p_perp (div(u_e) - A)
F_parallel = -div(p_parallel u_e) - 2 p_parallel A
```

Both pressure rows enforce `p1 - p0 - h F = 0` at the same midpoint used
by Faraday and Boris. They share one fixed normalization
`max(1, maxabs(p_perp0), maxabs(p_parallel0))`. Fresh endpoint acceptance
checks the exact residual of each pressure row. The solver checks strict
pressure positivity and the `minimum_B` bound at the physical midpoint
and endpoint. A failed interval leaves the previous accepted fields,
particles and report in place.

`last_solve.gyrotropic_pressure` records both exact pressure residuals and
the opening and closing trace energies `∫(p_perp + p_parallel/2) dV`.
Its signed pressure work uses all three components of the midpoint
`div(P_e)` in Ohm's law. Under periodic summation by parts the continuum
trace production equals `∫u_e · div(P_e) dV`. The report records the
represented rate integral and this force pairing separately, so their
discrete mismatch remains visible in the six-term energy defect and signed
total change. `recommended_dt` includes a gyrotropic pressure scale based on
the larger accepted pressure. Heat flux, dissipative transport and external
heat have no gyrotropic pressure partition in this model.

`test/models/implicit_hybrid.jl` compares one oblique step with an independent
solution of the coupled ion, field and pressure equations, including the ledger.
`test/models/implicit_hybrid_solver.jl` checks refused endpoints and restarts.
Dispersion with moving ions and resources remain open.

## Checkpoint and archive

`save_checkpoint`, `load_checkpoint!`, `archive_run(path, st, species;
rng_seed)` and `load_archive!` use integrator `:implicit_hybrid_midpoint`:

| Closure | `:identity` | `:hall` | `:hall_advection` |
|---|---:|---:|---:|
| Isothermal | 1 | 3 | 5 |
| Evolving | 2 | 4 | 6 |
| Transport (Ohmic) | 7 | 8 | 9 |
| Isotropic conducting | 19 | 20 | 21 |
| Field-aligned conducting | 27 | 28 | 29 |
| Spectral flux-limited | 35 | 36 | 37 |

`subcycles > 1` adds 9 for the original closures (schemas 10–18) and
3 for isotropic conduction (22–24), field-aligned conduction (30–32)
or limited heat (38–40). Restart requires the recorded
`subcycles = N` and
`quadrature_policy = :orbit_averaged_power_two_substep_midpoint_v1`.
The chain modes use schema 25 for `:boris_chain` and 26 for
`:hall_advection_chain` for the original closures. Field-aligned chain
modes use 33 and 34. Limited heat uses 41 and 42. The solver
configuration binds the particle policy. Rotation coefficients are rebuilt
from the new step's accepted Newton base on continuation.
Conducting schemas bind the coefficients and conduction policy. Limited
heat stores the complete typed closure including the electron mass, cap
parameter and any temperature reference. The payload keys are
`integrator`, `schema`, `configuration`, `phase`, `initialized`, `species`,
`fields`, `floor_count`, `time`, `step`, `last_dt` and `last_report`. The
configuration binds the grid, model, charge/mass, all controls and policy
tags; evolving schemas also bind the original gamma type and exact value.
Unknown keys or mismatched policy are rejected. The family has no RNG; the
archive seed is provenance only.

The [checkpoint reader](CHECKPOINT_MIGRATIONS.md#serial-files-from-earlier-writers)
also accepts the previous fixed GMRES target for identity and Boris-chain
solves. All other configuration entries must match. The next solve uses
the adaptive target. Earlier files with positive resistivity and multiple
ion species are excluded from this migration because the old tag covers
two different ion friction laws. The Hall preconditioners require their
current policy tags.

After a step, restore recomputes the scalar electron energy from the saved
pressure and checks the reported energy defect against the pressure work,
Joule heat and external heat. For each evolving closure, the magnitude of
the pressure residual energy must fit the volume integral of the reported
cellwise bounds. The scalar bound uses the pressure residual divided by
`γ - 1`. The CGL bound uses the perpendicular residual plus half the
parallel residual. Both bounds include the pressure scale.

Evolving CGL uses schema 211. It binds the field threshold, both pressure
arrays, complete represented stress-divergence fields, and, after a step,
the exact endpoint trace energy from the report. Raw and archive restore
rebuild the incoming density, Ohm field and stress divergence in detached
workspace for comparison before publishing the stored state.

Prescribed heat adds 42 to the otherwise applicable schema and appends the
`heat_phase` record. A nonuniform profile adds another 42 and stores the
detached `heat_power_profile`. A finite energy limit adds 84. Restore binds
the represented power, schedule and capacity, compares every saved grid
profile entry to the configured source, and re-integrates the latest dose
against the accepted report. The exact source clock and remaining capacity
carry into the next interval.

The schema numbers above apply to CIC. TSC adds 256 and PCS adds 512 to the
corresponding schema. Restore checks the spline both in that number and in
`configuration.shape`. The heat mode below covers one restart for each
spline.

Only initialized states can be saved. Particles and every public field array
are stored verbatim. Restore requires the same species count, order and q/m
(particle counts may change), validates the incoming state, and publishes it
without running a nonlinear solve. Preconditioner coefficients and solver
scratch are rebuilt on the next step.

## Coupled thermal damping

Run [the campaign](../benchmark/implicit_heat_mode.jl) with
`julia --startup-file=no --threads=1 --project=. benchmark/implicit_heat_mode.jl`.
On eight nodes in a box of length `2π`, set `n₀=p₀=q=m=κ=1`, `γ=2` and
`B=(1,0,0)`. Write the first harmonics of density, marker velocity and
pressure as `y cos(x)`, `u sin(x)` and `r cos(x)`. The linearized equations are

```text
y′ = -D u        u′ = A r        r′ = -2 A u - (r - y)
λ³ + λ² + 2 A² λ + D A = 0
```

`A` is the spline's gather multiplier. A sinusoidal marker displacement of
unit amplitude deposits a density cosine of amplitude `-D`. For spacing `d`,
half-cell CIC gives `(A,D) = (cos(d/2), 2 sin(d/2)/d)`. Nodal TSC and PCS
give `A=(3+cos(d))/4` and `A=(2+cos(d))/3` respectively, both with `D=sin(d)/d`.
The campaign seeds the negative real root at amplitude `2^-13` and compares
all three projected gains to midpoint amplification and `exp(λ)` at time one.
It requires second-order decay errors within 0.15 in order on 4, 8 and 16
steps. The eight-step run resumes from a raw checkpoint at half time.

A separate finite-amplitude alternating pressure with `B=(1,1,0)` has zero
ion force and decays at rate `(π/d)² (κ_parallel + κ_perpendicular)/2`. This
checks the field-aligned Nyquist term independently of the linearization.

[The Julia 1.13.5 run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49452427575/job/152228929735)
measured orders 2.0003–2.0032 for the three gains across CIC, TSC and PCS.
The maximum oblique Nyquist pressure error over eight steps was
1.11 × 10⁻¹⁶.

## Tests

- `test/models/implicit_hybrid.jl` compares single steps with an independent dense
  form of the midpoint equations. There the derivatives are matrices, each cloud is
  the sum over its periodic images, and orbits, moments, fields, pressures and work
  are formed again. The cases are isothermal, heated, conducting and gyrotropic
  electrons with one to four substeps. The file also covers the schedule and the
  energy limit of the heating, the recommended step and the schema numbers.
- `test/models/implicit_hybrid_solver.jl` applies each preconditioner and then the
  solver's own Jacobian to changes of a uniform plasma, which must return unchanged.
  In a plasma whose density, flow and field vary, at most a tenth of a change of the
  magnetic field may be left.
  It also covers failed solves, shortened probes, restarts, damaged checkpoints and
  refused arguments.

[`implicit_dispersion.jl`](../benchmark/implicit_dispersion.jl) follows single oblique waves
in a plane and the Landau damping of ion sound, and compares them with linear theory.

## Package gates

Record of P16 and P17 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
P16 is the solver that all implicit models share, with the
[Crank–Nicolson step of the 3-D shock](SHOCK_CN.md). P17 is the model of this guide on one
CPU process.

| Gate | P16 | P17 | Evidence |
| --- | --- | --- | --- |
| G1 model | pass | pass | Equations, scales, tolerances, budgets, precision and limits are in this guide and in the one of the shock step. |
| G2 architecture | pass | pass | One Newton and GMRES solver serves the hybrid model and both electromagnetic ones. |
| G3 discriminators | pass | pass | Seeded faults: [solver](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51374350704) 45 of 60 noticed, [hybrid model](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51380597873) 57 of 60. The two real gaps have tests. The others repeat a check, change the margin of an error bound, or belong to other tests. |
| G4 independent result | pass | pass | Tests compare single steps with equations that they assemble as matrices, and the shock step with a dense trapezoid. The [damping of heat modes](#coupled-thermal-damping) and the [order without particle noise](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51398092866) are of second order. [Waves in a plane and ion sound](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51466211807) agree with linear theory: the waves have orders of 1.996 to 1.998, and the damping of ion sound is 1.6% above the theory with a limit of 3%. |
| G5 failure | pass | pass | The tests named "A failed solve leaves the model unchanged" and "A failed step leaves the shock and its ions as they were" cover each budget and each invalid trial. |
| G6 persistence | not applicable | pass | Restarts continue every closure with the same bits, and damaged files are refused. The solver keeps no state between steps. |
| G7 compiler and CI | pass | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51505604915) passed at `0d0b00df`. |
| G8 backends | not applicable | not applicable | These models are serial. |
| G9 resources and review | pass | pass | The [times to a given error](#time-to-a-given-error) and IMPLICIT-COST-001, -003 and -004 in the [cost record](DEEP_DEBUG_TRACKER.md). |
| G10 documentation | pass | pass | This guide, the guide of the shock step, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
