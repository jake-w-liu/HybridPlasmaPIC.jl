# Evolving electron pressure

`EvolvingElectrons(γ = 5/3)` gives periodic hybrid runs an independent stored
scalar electron pressure `stepper.fields.pe`. Set it before `init!`;
initialization preserves it, and zero is a valid cold state. The closure
requires finite `γ > 1` and an ideal massless model, `η = ηH = de2 = 0`, after
conversion to grid precision.

This page also covers the two closures that add sources to the same stored
pressure:

- [`TransportElectrons`](#constant-ohmic-transport): constant Ohmic and
  [hyperresistive](#constant-hyperresistive-transport) friction with paired
  ion recoil and electron heating.
- [`ConductingElectrons`](#constant-isotropic-conduction): constant isotropic
  heat flux on top of `TransportElectrons`.

Related closures have their own guides: field-aligned and flux-limited
conduction ([flux-limited conduction](FLUX_LIMITED_ELECTRON_CONDUCTION.md)),
face-flux cold-front conduction
([face flux](FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md)), and evolving
anisotropic pressure ([gyrotropic electrons](EVOLVING_GYROTROPIC_ELECTRONS.md)).

| Stepper | Evolving | Transport | Conducting |
| --- | --- | --- | --- |
| Serial `HybridStepper` (CPU, Float32/64, D = 1–3) | yes | yes | yes |
| [`CollisionalHybridStepper`](COLLISIONAL_HYBRID.md) | yes | yes | yes |
| [`ImplicitHybridStepper`](IMPLICIT_HYBRID.md) | yes | `η` only (`ηH = 0`) | no |
| Replicated MPI (`mpi_step!`) | yes | rejected | rejected |
| [Native pencil hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md) | yes | `ηH = de2 = 0` | `ηH = de2 = 0` |
| CAM-CL, Hall-MHD | rejected | rejected | rejected |

## Initialize and advance

```julia
using HybridPlasmaPIC

g = FourierGrid((32,), (2pi,))
ions = ParticleSet{1,Float64}(128)
load_lattice_1d!(ions, 0.0, g.L[1])
set_density_weight!(ions, 1.0, g)

closure = EvolvingElectrons(5 / 3)
st = HybridStepper(g, HybridModel(closure), CIC(), nparticles(ions))
x = (0:g.n[1]-1) .* g.dx[1]
st.fields.pe .= 0.7 .+ 0.04 .* cos.(x)
init!(st, ions)
step!(st, ions, 0.001; NB = 2)

budget = energy_budget(ions, st.fields.B, st.fields.n, closure, g;
                       pe = st.fields.pe)
```

The timestep in this example suits this initial condition only. Choose and
refine it for the actual pressure, flow and magnetic scales: `recommended_dt`
estimates magnetic and gyro limits and does not bound pressure advection,
compression or ion-acoustic accuracy.

The pressure equation is

```
∂p_e/∂t = −u_e·∇p_e − γ p_e ∇·u_e,
u_e = u_i − J/max(n, nfloor).
```

Each magnetic subcycle advances B and pressure together through RK4. Every
stage uses its own B, current and pressure, with charge-weighted ion moments
held at the particle-step midpoint. The outer particle/field coupling is second
order; RK4's fourth order applies only to the subsystem with frozen moments.
Changing `dt` or `NB` preserves the pressure state.

After a step, B and pressure are at integer time and particle velocities keep
their half-time level. Recomputing the carried E, or calling `ohms_law!`
directly, reads the pressure without evolving it.
`electron_pressure!(pe, n, closure)` rejects these closures because density
alone cannot reconstruct the stored pressure. Populations can be one
`ParticleSet` or an ordered collection of positive ions.

## Rejected states and retries

Pressure must be finite and nonnegative on entry, at every RK4 stage and at the
end of each subcycle. Zero is accepted; any negative value, including roundoff,
is rejected. There is no clipping or pressure floor. The explicit spectral
scheme does not preserve positivity for all data and timesteps, so a smaller
timestep or a better-resolved positive profile may be needed.

A rejected serial `init!` or `step!` restores public field arrays, particle
positions and velocities, the density-floor counter and the clocks. Array
identities are preserved, so existing views stay valid; private workspaces are
scratch. A smaller-step retry can start from the restored state. A zero
timestep returns without validating or changing pressure.

Pressure must have independent storage. Public Ohm-law, stepping and
persistence entry points reject pressure that overlaps other state or work
arrays before mutation.

Under replicated MPI, ranks must start with identical replicated fields,
including pressure, and matching grid and model configuration. Scalar and
collection calls agree on population form before exchanging species metadata.
Every rank must agree on the interval, including a zero step, the subcycle
count and whether particles migrate. A stalled clock on one rank rejects the
step on all ranks before a push. Pressure validation failures are agreed
across ranks before further reductions or
migration, and each rank restores its local public state. MPI transport,
process and migration failures are outside this guarantee.

## Restart and energy diagnostics

`save_checkpoint`, `load_checkpoint!`, `archive_run` and distributed
checkpoints save pressure with the field and particle state. Restore validates
the saved pressure and does not rebuild it from density or call `init!`. Use
the same numerical environment and stepping inputs for bitwise continuation.

Pass `pe = st.fields.pe` to `electron_internal_energy` or `energy_budget`. The
electron reservoir is `∫ p_e/(γ−1) dV`. Omitting `pe` for a stored-pressure
closure is an error; algebraic closures reject an alternate `pe`. A collection
shares one electron reservoir.

Energy diagnostics use the supplied particle velocities without a hidden
time-centering kick. Compare reservoirs at a common time when studying energy
convergence.

## Energy balance and model limits

For smooth periodic scalar-pressure states with inactive density floors, write
`J_i = n u_i`, `u_e = u_i − J/n`, `R = ηJ − ηH∇²J` and `a = de2`. The ideal
Ohm kernel forms `E₀ = −u_e×B − ∇p/n + R`. The electron-inertia filter solves
`(I + a ∇×∇×)E = E₀`, so Faraday's law gives `E = E₀ + a ∂tJ`.

`R` is the friction of the electrons on the ions, per charge. It acts on both with
opposite signs, so ions that move together are pushed by `E − R`. Several species
[share the friction](#friction-with-several-ion-species), and each has its own `R_s`. The force
density on the plasma is then `J×B − ∇·P_e` plus the inertial term, without a
friction term `n R` whose integral would change the total momentum. With an
electron internal-energy source `Q`, the continuum balance is

```
d(K_i + W_B + U_e + a∫|J|²/2)/dt = −∫J·R + Q + a ∫J_i·∂tJ.
```

Consequences:

- **Closures with `R ≠ 0`.** The field loses `∫J·R = ∫(η|J|² + ηH|∇J|²)`, which is
  never negative. `TransportElectrons` adds it to the electron pressure as heat
  and closes the continuum balance. An algebraic closure has no reservoir for it,
  so the total energy falls by this amount.
- **Reduced electron inertia does not conserve energy with moving ions.** With
  `n = 1`, constant pressure, `B = (0, 0, −sin x)`, `R = 0` and
  `u_i = (1, sin x, 0)`, the total rate is `πa/(1+a)`, even with the
  `a∫|J|²/2` reservoir included. `test/electrons/ohms_law.jl` therefore tests
  the field equation with inertia, and no test claims a closed budget.
- **Continuum conservation is not discrete conservation.** The explicit
  particle/field integrator conserves the total only to its order of accuracy.

References: Stanier, Chacón and Chen,
[arXiv:1803.07158](https://arxiv.org/abs/1803.07158), equations 1–4 and
Appendix A (paired ion force and pressure source); Muñoz et al.,
[arXiv:1612.03818](https://arxiv.org/abs/1612.03818), section 2 (terms omitted
by reduced inertia schemes).

## Energy diagnostic range

`kinetic_energy`, `magnetic_energy`, `electron_internal_energy` (including the
stored-pressure integral) and the inertia reservoir keep their ordinary
floating-point evaluation order when the result is safely in range. When an
intermediate would overflow or lose range, they evaluate the complete
expression from the original finite factors and round once. Each function's
docstring gives its precision-specific rule.

`energy_budget` keeps the four component results and their ordinary sum when
outward bounds on the reservoirs certify the sum's sign and normal range.
Otherwise, for eligible finite Float32/64 inputs with a built-in closure, it
recomputes `total` from the original factors with one final rounding. The total
can therefore be finite while a reported component is `Inf`, or differ from the
rounded sum of the components. A total that is genuinely out of range stays a
signed `Inf`. Custom `ElectronClosure`s, nonfinite inputs and the CGL
zero-field/nonzero-parallel singularity keep the ordinary sum. None of this
changes a physical model, time centering or conservation law. The implicit
hybrid's free-energy report has its own range policy
(`:unresolved_free_energy_range`, see [implicit hybrid](IMPLICIT_HYBRID.md)).

### Energy budget measurements

The [energy campaign](../benchmark/energy_budget.jl) compares the public call
with [the parent of the complete-sum fix](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/af1cff8bd34cf3ca29ffbf2006bd0feb864c060c).
Both trees share one dependency environment and run serially. Each of 60
identical-call controls must fall between 2/3 and 1.5 for both the ratio of
elapsed medians and the median paired ratio. Four doubled-work controls must
exceed 1.5 on both measures. Each profile uses 48 alternating pairs after
five warmed batches of at least 50 ms of calling-thread CPU time.

Run it with `baseline small` in the [benchmark workflow](CI.md#benchmarks).
The small matrix covers 60 of the 324 ordinary profiles. The other matrices
cover 54 mixed-precision, 132 large-field, 88 large-particle and 16 signed
arithmetic profiles. For these compatibility cases, require identical values,
bytes and allocation counts, no measured compilation and both candidate time
ratios at most 1.5. These measurements do not qualify the accuracy or cost of
exceptional cancellation cases.

The [first hosted small matrix](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49435610950/job/152171650711)
passed all 64 controls and 24 of 60 candidate profiles. Each of the 36
polytropic and evolving-pressure cases allocated 304–448 bytes above the
baseline. The budget now accumulates pairs of bounds separately from
closure metadata. The small matrix checks allocations before timing and
prints allocation stacks on a discrepancy.

The [second hosted matrix](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49439400198/job/152184641031)
measured zero allocated bytes for all 60 profiles. Nine stored-pressure
profiles exceeded the latency limit, with paired ratios of 1.51–1.95.
The ordinary path now uses a symmetric reduction bound when the operation
count times unit roundoff is at most 1/8 and the value is far enough from
the range limits. Four nonnegative intervals can certify the total without
outward additions when each fits in a quarter of the range and at least
one is normal throughout. Signed or inconclusive cases retain the full
interval sum and exact fallback. The timing limits are unchanged.

At [`d4ca0854`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49443740535/job/152199437681)
all 205 regression checks, 64 controls and 60 small profiles passed.
Every measured candidate allocated zero bytes. Both time ratios across
the small matrix ranged from 0.990 to 1.288, with the twelve stored-pressure
profiles between 1.105 and 1.205.

Each run at `469ed1ca` passed 205 regression checks and 64 controls.
The last column spans both time ratios over all profiles. Nonzero
allocation counts include the spectral current buffers for inertia.

| Matrix | Profiles passed | Profiles with allocations | Time ratios |
| --- | ---: | ---: | ---: |
| [Ordinary](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49446544210/job/152209077309) | 324/324 | 144 | 0.976–1.282 |
| [Mixed precision](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49446548974/job/152209093923) | 54/54 | 54 | 0.989–1.099 |
| [Large fields](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49446553833/job/152209109313) | 131/132 | 48 | 0.976–1.255 |
| [Large populations](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49446558926/job/152209128687) | 88/88 | 32 | 0.997–1.007 |
| [Signed fields](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49446564050/job/152209140073) | 16/16 | 0 | 0.996–1.037 |

The [first large-field run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49446553833/job/152209109313)
passed 131 of 132 profiles. One initial 128³ Float32 inertia call used
25,178,136 bytes against 25,166,088 for the baseline. All 48 subsequent
pairs in that profile used 25,166,088 bytes and nine allocations on each
side. The results matched throughout.

Julia 1.13.5 [charges usable bytes and profiles requested bytes](https://github.com/JuliaLang/julia/blob/v1.13.5/src/gc-stock.c#L3931-L3960).
On Linux the [charged size](https://github.com/JuliaLang/julia/blob/v1.13.5/src/gc-common.c#L137-L149)
includes allocator padding. [Fixing the glibc mapping threshold at 128 KiB](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49453499026/job/152232595779)
passed every 80³ and 128³ profile, including the requested-size checks
at 128³, but 16 inertia profiles at 32³ still failed byte equality.
The [allocator preload attempt](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50433761278/job/155613297308)
stopped at the startup check before measuring any pairs. The hosted comparison
uses glibc in one process per grid size. Its 1 MiB mapping threshold falls
between the largest 32³ buffer (256 KiB) and the smallest 80³ buffer
(2,048,000 bytes). Both revisions use this setting. Every inertia profile
checks requested sizes alongside the charged byte, allocation, value,
compilation and timing gates.

At [`a1dc4db7`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50434439698)
all 132 large-field comparisons passed against `af1cff8b` on Julia 1.13.5,
FFTW 1.10.0 and SpectralOperators 0.1.9. Each job passed 205 regression
checks and 64 controls. Every inertia profile matched requested sizes.
Each time range spans both ratios across all 44 candidates.

| Grid | Passed | Inertia profiles | Time ratios |
| --- | ---: | ---: | ---: |
| [32³](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50434439698/job/155615526460) | 44/44 | 16 | 0.996–1.146 |
| [80³](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50434439698/job/155615526794) | 44/44 | 16 | 0.959–1.084 |
| [128³](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50434439698/job/155615526737) | 44/44 | 16 | 0.825–1.169 |

Together with the other four matrices at `469ed1ca`, all 614 distinct
profiles have passed. The reason for the earlier byte-count differences
remains unconfirmed. Repeat all five matrices on the release revision.

Range tests: `test/integrators/extrapolated_leapfrog_arithmetic.jl`,
`test/diagnostics/conservation.jl`, `test/diagnostics/relativistic_moments.jl`,
`test/electrons/isothermal_energy.jl` and `test/electrons/polytropic_energy.jl`.

## Workspace cost

The stored-pressure closures allocate pressure stages and rollback buffers;
algebraic closures allocate none. For D dimensions, Ncell grid cells and
Nparticle local particles, this is `(27 + D)*Ncell + (D + 3)*Nparticle`
grid-precision values plus array headers. Particle buffers resize with the
local particle count. Transport closures add six `Ncell` arrays for the carried
ion force and its rollback copy. For mixtures with constant `η > 0`, the
rollback copy of `ηG` adds three grids. A collisional wrapper keeps another
three for the state before its opening collisions. The closures with spectral heat conduction add
`2D` grids for the heat flux and one grid of three Float64 numbers per cell for
the pressure rate. Successful steps copy public state into the
rollback buffers; rejected steps also copy it back.

## Friction with several ion species

The cross section of Coulomb collisions grows with the square of the ion charge, so
electrons pull harder on ions of higher charge. In every hybrid model with resistivity they
act on species `s` with the force density

```
F_s = −κ q_s² n_s (u_s − u_e),     κ = η n²/P,     n = Σ q_s n_s,     P = Σ q_s² n_s.
```

This `κ` makes `η` the resistivity of ions that move together. With `Γ = Σ q_s n_s u_s` and
`u_e = (Γ − J)/n` the reaction on the electrons adds to Ohm's law the field

```
E_R = η (J + G),     G = (1/P) (n Σ q_s² n_s u_s) − Γ,
```

and species `s` is pushed by `E − R_s` with

```
R_s = (n q_s/P) η (J + n u_s − Γ),     Σ q_s n_s R_s = n E_R.
```

The friction therefore changes the total momentum in no cell, also where the density varies.
It brings the species to a common velocity, and the electrons gain the heat

```
Σ κ q_s² n_s |u_s − u_e|² = η (|J|² + 2 J·G + S),     S = Σ q_s² n_s |n u_s − Γ|²/P ≥ |G|².
```

Species with one charge have `G = 0`, and a single species has `R = ηJ`. The hyperresistive
field `−ηH∇²J` is no Coulomb friction. It is the same for all species, so its work on the
electrons keeps the form `ηH|∇J|²`.

The CPU mixture uses the same velocity differences in the heating and the ion
recoil. Write `d = q_s n_s` and `f = d u_s` for the deposited charge density and
flux of one species. Near cancellation the solver evaluates `(n f − d Γ)/d`
before rounding the slip. The sums `n` and `Γ` can themselves round. When
all the species have very small differences in one component and at least
one is nonzero, the solver revisits that component using
`Σ_j (d_j f_s − d_s f_j)/d_s`. Equal deposited velocities give zero in
each term, even when their common value needs rounding. A difference of
one spacing can still produce nonzero heat. One byte per cell tells the
carried force which components need this calculation, or whether all
drifts vanished. The extra work is quadratic in the number of species
in those cells. If only one species occupies a cell,
its share `n q_s/P` is one, including when an empty species sets the charge
scale. See the [original CPU checks](../benchmark/measurements/species_friction_2026_12_27/README.md)
and the [rounded totals and timing samples](../benchmark/measurements/species_friction_totals_2026_12_27/README.md).

A squared difference or its density-weighted sum can underflow or overflow
even when `ηS` is normal. In those cells the solver evaluates the weighted mean
with exact rational arithmetic. For constant resistivity it rounds after applying
`η`. For Coulomb collisions, if `S` itself is outside the normal range, it keeps
that value in scratch until each pressure stage supplies its own `η`.

For example, two uniform beams of unit charge and mass, each with density `d` and
velocities `±V`, have `J = Γ = G = 0` in zero magnetic field. At `η = 1/d` each
beam decelerates at twice its speed. For a first step of `1/8` the midpoint speed
is `7V/8`, giving a pressure increase of `(1/8) 4d (7V/8)²` for `γ = 2`.
The [beam tests](../test/models/hybrid_pic_friction.jl) check this result at both
ends of the density range and the RK4 heating with temperature-dependent resistivity.

A step that is longer than `2/ν_s`, with `ν_s = κ q_s²/m_s`, lets the difference between two
species grow. The `recommended_dt` of the steppers includes this limit. The heat exchange that
belongs to the same collisions is available as
[`ElectronIonThermalExchange(coulomb_log = :resistivity)`](ELECTRON_ION_THERMAL_EXCHANGE.md#heat-exchange-that-belongs-to-the-resistivity).

The markers of the adaptive Yee hybrid have no charge state of their own. Its path density
[names the species](ADAPTIVE_YEE_HYBRID_PIC.md#friction-of-several-ion-species) and exchanges their
momentum in each leaf. Without names it pushes all ions with `E − ηJ`, which is this law for ions of
one charge that move together.

## Coulomb resistivity

Collisions make a hot plasma a better conductor. `CoulombHybridModel` follows this law with
`κ = η₁ n/T_e^{3/2}` in the friction above, so the resistivity of a cell is

```
η = η₁ Z/T_e^{3/2},     Z = Σ q_s² n_s / Σ q_s n_s,     T_e = p_e/n.
```

```julia
model = CoulombHybridModel(TransportElectrons(5 / 3); resistivity = η₁, ηH)
```

`resistivity` is `η₁`, the value for ions of charge one at `T_e = 1` in the units of the run.
Its Coulomb logarithm is constant. In SI units `η₁` belongs to
`√(2 m_e) e² ln Λ / (12 π^{3/2} ε₀² T_e^{3/2})`, times about 0.51 for `Z = 1` when the current
distorts the electron distribution (Braginskii 1965). `T_e` is an energy there.

- Transport and conducting closures use the pressure of each stage. Their electrons gain the heat
  of the friction with this `η`, and a step that finds `T_e ≤ 0` is refused and changes nothing.
- `IsothermalElectrons` and `PolytropicElectrons` use the temperature of their law at the density,
  or at `nfloor` below it.
- `HybridStepper` and `CAMCLStepper` accept the model, also inside of `CollisionalHybridStepper` and
  `AntennaHybridStepper` and with `mpi_step!`. The implicit, distributed, open Hall and GPU models
  need a constant `η`.
- `recommended_dt` uses the largest `η` of the present state and the limits of the viscosity. Call
  it after `init!`, and again when the electrons cool.

The [cell calculation](../src/electrons/species_friction.jl) keeps the usual grid arithmetic
when its products and quotients are in range. At the limits of that range it forms
`(η₁ Z)² / T_e³` from exact ratios of the stored factors and rounds the square root once.
For example, with one proton species, `η₁ = 2^1023` and `T_e = 2^684` give `η = 1/8`
even though `T_e^(3/2)` overflows Float64. Transport uses the actual pressure and density
in that calculation. If a polytropic reference temperature, density ratio or power
falls outside the normal range, the solver evaluates `p₀ (n/n₀)^γ / n` with the
[scaled pressure calculation](../src/electrons/polytropic_pressure.jl) at the
floored density. A nonpositive temperature or an overflowing final resistivity
raises an error.

`viscosity = μ` adds the viscosity of the electrons with a constant coefficient. The stress
`τ = μ(∇u_e + (∇u_e)ᵀ − ⅔(∇·u_e)I)` gives the field `∇·τ/n`, and electrons that evolve their
pressure gain the heat `τ:∇u_e ≥ 0`. At uniform density and ion velocity the field is that of the
hyperresistivity `ηH = μ/n²`. The two differ in the force on the ions. The electrons pass a viscous
force on to the ions, as they do with their pressure, while `ηH` is a friction whose recoil cancels
it. The total momentum changes by a divergence with `μ` and not at all with `ηH`. With `μ > 0`
the `resistivity` can be zero.

A checkpoint or archive carries both coefficients. Restoring into an initialized
stepper enables or removes the stress and heating workspace to match the saved
viscosity. Reinitializing a model with only viscosity clears the previous cell
resistivities. If the saved Coulomb coefficient is zero, every stored cell
resistivity must also be zero, even with viscosity or hyperresistivity enabled.
If hyperresistivity is also zero, the stored recoil of every ion species must
vanish. The viscous force reaches the ions through the electric field.

The friction contains no thermal force, which is the part of the electron–ion friction that is
proportional to `∇T_e`. Both `η` and `μ` are the same along and across the magnetic field.

## Constant Ohmic transport

`TransportElectrons(γ = 5/3)` keeps the stored pressure and adds constant Ohmic
transport. Use `HybridModel(TransportElectrons(γ); η)` with constant finite
`η ≥ 0` and `ηH = de2 = 0`; a nonzero `η` that overflows or becomes zero at
grid precision is rejected. Ohm's law is split:

```
E_force = −u_i×B + (J×B)/n − ∇p_e/n,       E = E_force + ηJ,
∂B/∂t = −∇×E,
∂p_e/∂t = −u_e·∇p_e − γ p_e ∇·u_e + (γ−1) η|J|²,     u_e = u_i − J/n.
```

Faraday's law and `fields.E` use the full field. Ions are pushed by `E_force`
in the first-step priming, every Boris kick and the endpoint predictor, while the
electrons gain the heat `η|J|²`. Several species have the
[friction of each species](#friction-with-several-ion-species) in the force and in the heat.
The coefficient `η` is prescribed. For one that follows the electron temperature, see
[Coulomb resistivity](#coulomb-resistivity). `E_force` comes from the ideal
Ohm kernel before `ηJ` is added. With `η = 0`, on states whose density stays at
or above `nfloor`, every field, particle and clock value equals
`EvolvingElectrons` bitwise. Each RK4 stage heats with its own current.

```julia
using HybridPlasmaPIC

g = FourierGrid((32,), (2pi,))
ions = ParticleSet{1,Float64}(128)
load_lattice_1d!(ions, 0.0, g.L[1])
set_density_weight!(ions, 1.0, g)

closure = TransportElectrons(5 / 3)
st = HybridStepper(g, HybridModel(closure; η = 0.01), CIC(), nparticles(ions))
x = (0:g.n[1]-1) .* g.dx[1]
st.fields.B[2] .= 0.1 .* cos.(x)
st.fields.B[3] .= 0.1 .* sin.(x)
st.fields.pe .= 0.5
init!(st, ions)
step!(st, ions, 0.001; NB = 2)

budget = energy_budget(ions, st.fields.B, st.fields.n, closure, g;
                       pe = st.fields.pe)
```

Pass the same `η` to `recommended_dt` for its resistive limit; it still does
not bound pressure advection, compression or heating.

**Density.** The deposited density must be finite and at least `nfloor` in
every cell at initialization and at each midpoint, endpoint and predictor
deposition. Floor activation, empty populations and missing particles are
rejected with rollback; the floor never supplies an untracked source. A scalar
`ParticleSet` must have `q = 1`; use a one-element collection otherwise.

**Energy.** Kinetic, magnetic and `∫p_e/(γ−1) dV` energies are the only
reservoirs, and with periodic boundaries the continuum total is conserved. With
fixed ions the RK4 field/pressure update closes this total at fourth order;
coupled particle runs close the common-time total at second order. This is not exact discrete conservation.

**State, rollback and restart.** The stepper owns the carried force and its
rollback copy. Rejected `init!`/`step!` calls also restore the carried force;
zero `dt` is a true no-op. Checkpoints and archives require
`transport_policy_version = 1` and the force `Eforce`, which is validated and
restored verbatim, never rebuilt from half-time moments. The archive container
stays at schema 4, and its checksum covers the new fields.

For several ion populations with constant `η > 0`, serial transport also
retains `ηG` across a rejected step and restart. An appended population
starts with the common recoil `ηJ − ηH∇²J`. Its first kick therefore still
includes `ηG` from the ions present when the carried field was formed.
The record stores `friction_field_policy = 1`, `friction_field = ηG` and
`friction_current`. Restore repeats the transport Ohm law with that current
and `Eforce` and checks the resulting `E`. When the correction is zero and
all stored recoils equal `E − Eforce`, `friction_current` can be `nothing`.
This covers saving a newly added second population before its first deposit.
The individual recoils remain stored because half-time velocities do not
determine the integer-time species fluxes.
Periodic restarts retain previously computed recoils verbatim. The next
deposit uses the corrected slip calculation.

Older records with none of these three entries can resume the saved populations.
Advance them by one accepted nonzero step before appending more populations,
or call `init!` with the desired mixture to start a new run. The older
record lacks both the drift correction and the current that produced `E`.
The saved `B` can have changed since that calculation.

**Collisions.** [`CollisionalHybridStepper`](COLLISIONAL_HYBRID.md) composes
ion–ion collisions with `TransportElectrons` and `ConductingElectrons`
(`η ≥ 0`, `ηH ≥ 0`, `de2 = 0`). Ohmic/hyperresistive heat and conduction come
only from the field stages; ion–ion scattering leaves pressure fixed, then the
carried force and full E are refreshed. The wrapper supports fixed or
`variable_intervals=true` durations and optional electron–ion
[thermal exchange](ELECTRON_ION_THERMAL_EXCHANGE.md) through
`electron_ion=ElectronIonThermalExchange(...)`.

## Constant hyperresistive transport

`HybridModel(TransportElectrons(γ); η, ηH)` extends the same contract to
constant finite `η ≥ 0`, `ηH ≥ 0` and `de2 = 0`. Each nonzero coefficient must
stay finite and nonzero at grid precision. Each RK4 stage computes its own
current, and

```
R = ηJ − ηH∇²J,                         E = E_force + R,
∂B/∂t = −∇×E,
∂p_e/∂t = −u_e·∇p_e − γ p_e ∇·u_e + (γ−1)(η|J|² + H_H).
```

Ions keep the carried ideal force. The zero-`ηH` branch keeps the Ohmic
arithmetic, and `η = ηH = 0` reduces to `EvolvingElectrons`. The pressure,
density, rollback, carried-force and policy-1 restart rules above apply; no
persistent arrays are added. Pass both coefficients to `recommended_dt`; its
magnetic bound still does not bound pressure transport or heating.

**Continuum balance.** With `J = ∇×B` and periodic boundaries the magnetic
work is `−∫J·R = −η∫|J|² − ηH∫|∇J|²`, and the positive heat is
`H = η|J|² + ηH Σ_dc (∂_d J_c)²`. Because
`J·∇²J = ∇·Σ_c(J_c∇J_c) − Σ_dc(∂_d J_c)²`, the local total-energy flux is the
usual mechanical, enthalpy and Poynting flux **minus** `ηH Σ_c J_c∇J_c`. This
is a dissipative flux term, not an electron conduction closure.

**Discrete balance.** Let `D_d` be the real skew-adjoint first derivative
(multiplier `ik`, zero at Nyquist) and `P_d` the orthogonal projection onto
axis-`d` Nyquist modes (zero for odd axis lengths). The full Fourier Laplacian
satisfies `−L = Σ_d (D_dᵀD_d + k_{d,N}² P_d)`. With `N_d = k_{d,N} P_d`,

```
−⟨J, LJ⟩ = Σ_dc (‖D_d J_c‖² + ‖N_d J_c‖²),
H_H = ηH Σ_dc [(D_d J_c)² + (N_d J_c)²].
```

So `H_H` contains the ordinary current-gradient squares plus the even-axis
Nyquist projector squares, and its periodic sum matches the magnetic loss
exactly at the semidiscrete level. Nyquist heat is a collocation convention,
not a resolved continuum derivative. Time integration (RK4 for field and
pressure, second order overall with particles) is not exactly conservative.

For a mixed Nyquist magnetic mode, let `κ` be the real-curl wave vector (zero
on each Nyquist axis) and `k` the full-Laplacian vector. A transverse mode
damps at `ν = η|κ|² + ηH|κ|²|k|² ≤ η k_max² + ηH k_max⁴`. A pure curl-null
Nyquist mode has `J = 0` and no heat.

References: Stanier and Chacón, JCP 459 (2022) 111144,
[equations (1)–(5)](https://arxiv.org/pdf/2110.03886) (frictionless ion field,
dissipative Faraday field and electron energy reservoir); Stanier et al.,
Phys. Plasmas 20 (2013) 122302, equations (3) and (5) (`−ηH∇²J` paired with
positive `ηH(∇J)²` heating). The Fourier/Nyquist identity is derived here.

## Constant isotropic conduction

`ConductingElectrons(γ = 5/3; κ)` adds the constant isotropic heat flux
`q_e = −κ∇T_e` to `TransportElectrons`. Use
`HybridModel(ConductingElectrons(γ; κ); η, ηH, de2 = 0)`. κ must be finite and
nonnegative; a nonzero κ must stay finite and nonzero at grid precision. Active
conduction requires nearest rounding and gradual underflow. The pressure
equation is

```
∂p_e/∂t = −u_e·∇p_e − γ p_e ∇·u_e + (γ−1) [η|J|² + H_H + κ L(Θ)],
Θ = p_e/n.
```

`Θ` is the exact quotient of the stored pressure and the deposited density. It
is never stored, so it need not fit the grid's float type. `L` is the Fourier Laplacian with the stored full wavenumbers, including
even-grid Nyquist.

Numerical method, per axis `d`:

1. Subtract the value of `Θ` at index 1 along axis `d` from each quotient and
   round the difference `r_d` once, in units of a power of two. A small contrast
   of the temperature thus keeps all its digits. A temperature that is constant
   along the axis gives zero and needs no transform.
2. Scale the values to the size one, transform them, multiply by `−k_full[d]²`,
   transform back and take the real part.

The heat is the sum over the axes less its exact mean over all cells, so its
global sum is exactly zero before the final rounding. It is added to advection,
compression and the other heat. This complete rate is evaluated in certified
double-doubles, or in exact fractions where they cannot decide the rounding, and
is rounded once. It must be finite, and a nonzero rate that rounds wholly to
zero is rejected.

With `Λ_d = max(k_full[d]²)`, the rounding of step 1 changes the heat by at most
`κ u Σ_d Λ_d ‖r_d‖₂` in the l2 norm, `u = 2^(−precision(T))`. This has the size
of the rounding error of the transforms, for which FFTW gives no verified
constant. Severe cancellation can magnify the relative error of the final rate.
`κ = 0` skips these steps and keeps the transport arithmetic.

In the ideal semidiscrete operator, conduction has zero mean, so it
redistributes `∫p_e/(γ−1) dV`. At frozen positive density it dissipates
`∫p_e²/(2n) dV`. These are target properties, not guarantees for the rounded
RK map. The spectral Laplacian is not positivity preserving; every stage and
final candidate must stay nonnegative, and failure rolls back without
clipping.

**Timestep.** Each nonzero substep `h = dt/NB` must satisfy
`h (γ−1) κ K_max² / min(n) < 2.785`, where `K_max²` sums the largest squared
full mode on each axis and `n` is the frozen midpoint density. This is a
frozen-density pure-conduction RK4 guard, not a combined stability or
positivity theorem. `recommended_dt(stepper; NB, safety, d_i, Ω_ci)` adds this
cap using `nfloor` as the density lower bound and rounds down to grid
precision. It returns zero when the cap falls below `2*floatmin(T)` or the
substep underflows. The grid overload `recommended_dt(g; ...)` does not include
conduction.

**Restart.** Checkpoints and archives save κ in the closure, the pressure and
carried force, `transport_policy_version = 1`, the required integer
`conduction_policy_version = 2` and the tag `conduction_preparation` of the
method above, also when κ = 0. A missing or different version or tag is rejected
before mutation. Scratch arrays are not saved. A matching `ConductingElectrons` destination takes the
saved κ.

## Numerical range handling

The stored-pressure closures complete range-sensitive expressions from their
original finite operands instead of rejecting an overflowing or underflowing
intermediate. Ordinary arithmetic and its operation order are kept whenever no
range event is detected. Range checks are conservative routing conditions, not
proofs of a nonzero source or general FFT error bounds.

**Pointwise Ohm's law.** The scalar `_ohm_Efield!` and anisotropic
`_ohm_Efield_aniso!` (`src/electrons/ohms_law.jl`) evaluate each component in
the ordinary order. If the result is nonfinite, or a product of nonzero factors
overflows or becomes subnormal, the whole signed
motional/Hall/pressure/Ohmic/hyperresistive expression is evaluated exactly
and rounded once. Separately overflowing terms can therefore cancel. The inputs
are the represented `J`, `gradp` and stored rounded `ninv`, not the original
derivative or density factors. Raw nonfinite operands propagate as usual. The
Ohmic `E_force + ηJ` sum uses the same rule.

**Bounded original-product Faraday.** For scalar `HybridStepper` stages with
`de2 = ηH = 0`, a product-range event flagged by the scalar Ohm kernel (or by
`ηJ`) routes Faraday's law through the exact collocation source
`−u_i×B + (J×B) ninv − gradp ninv + ηJ`, differentiated with the dyadic FFT
(`_em_dyadic_transform`). This requires nearest rounding and gradual
underflow. A nonfinite rate, or a nonzero rate that rounds entirely to zero,
is rejected. Replicated MPI shares these kernels. Not covered: tiny normal-range
variation swallowed by a large constant, source-aware hyperresistivity,
inertia, CGL or CAM-CL, and general FFT conditioning.

**Pressure rate.** `_complete_transport_pressure_rhs!`
(`src/electrons/energy_equation.jl`) combines advection, compression, Ohmic
heat and, when active, hyperresistive heat and conduction. It rounds the complete
rate once, from certified double-doubles or else from exact fractions. It always
runs with active conduction, and otherwise when a derivative or rate is nonfinite, a
nonzero product loses range, the whole rate is tiny, or per-axis checks of the
original variation and stored gradient flag the differentiated axis. Exact zero
and complete signed cancellation are valid. The required physical `lapJ` and
E must be finite, and complete pressure and magnetic rates must fit their
storage type. A finite update that could only be rescued by multiplying an
unrepresentable rate by `dt` is not supported. Axis-null subtraction is
certified through SpectralOperators; general active-mode conditioning is not.
The standalone `advance_electron_pressure!` keeps its separate Euler contract.

**RK4 combinations.** `_RK4Affine` (`src/integrators/extrapolated_leapfrog.jl`),
shared by `_rk4_B!` and `_rk4_Bp!`, completes the original-`h` expression
before one rounding when a coefficient, product or sum is unresolved, for
example a subnormal `h/2` or `h/6` or an overflowing weighted sum. Nonfinite
operands follow IEEE propagation. `_validated_step_dt` rejects a nonzero `dt`
whose `dt/NB` rounds to zero.

Raw `ohms_law!` may leave partial work after a later error; `init!` and `step!`
roll back. None of these paths add persistent arrays, API or checkpoint
fields.

## Tests

- Equations of every closure in the explicit steps, damaged records and restarts:
  `test/integrators/extrapolated_leapfrog.jl`.
- Field and pressure in two dimensions with uneven density, compared with plain
  matrix equations: `test/integrators/extrapolated_leapfrog_waves.jl`.
- Kernels of the pressure equation: `test/electrons/energy_equation.jl`.
- Ranks: `test/mpi/replicated_hybrid.jl`.
- Range handling: `test/electrons/ohms_law.jl`,
  `test/integrators/extrapolated_leapfrog.jl`,
  `test/integrators/extrapolated_leapfrog_arithmetic.jl`.
- Parameters of the closures: `test/electrons/closures.jl`.
