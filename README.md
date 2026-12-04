# HybridPlasmaPIC.jl

Follow the [44-package implementation status](docs/OPENCODE_PACKAGE_STATUS.md), [verified results and CI](docs/DEEP_DEBUG_TRACKER.md#current-progress), and [acceptance criteria](docs/OPENCODE_IMPLEMENTATION_HANDOFF.md).

A research-grade **hybrid particle-in-cell (PIC) plasma solver** in Julia:
kinetic ions (Boris-pushed macroparticles), massless fluid electrons
(generalized Ohm's law), and spectral fields on periodic grids — plus a family
of companion solvers (Hall-MHD, electrostatic PIC, full electromagnetic PIC),
collision operators, shock drivers, geometric-optics ray tracing, and an
extensive analytic-oracle verification suite.

The periodic hybrid core supports 1D3V, 2D3V, and 3D3V: positions carry `D`
coordinates and velocities carry 3. Particle, field and integrator state lives
in the `ParticleSet`, `HybridFields` and `HybridStepper` objects you own.
Companion models have the dimensional and physical limits described below.

**Contents:**
[Install](#installation) ·
[Quickstart](#quickstart) ·
[Physics & units](#the-physics-model) ·
[Time integration](#time-integration) ·
[Other models](#beyond-the-hybrid-model) ·
[Collisions](#collisions-and-extra-particle-physics) ·
[Shocks](#shocks) ·
[Diagnostics](#diagnostics) ·
[Ray tracing](#ray-tracing) ·
[Boundaries, parallelism, I/O](#boundaries-parallelism-and-io) ·
[Verification](#verification) ·
[Examples](#examples) ·
[Layout](#package-layout) ·
[References](#references)

## Installation

Requires **Julia 1.12 or later**. `SpectralOperators.jl` (the sibling package
providing the Fourier/SBP operators) is in the General registry, so it resolves
automatically as a dependency:

```julia
using Pkg
Pkg.add(url = "https://github.com/jake-w-liu/HybridPlasmaPIC.jl.git")
```

## Quickstart

An ion-acoustic wave in the hybrid model — load a quiet lattice of ions, seed a
small velocity perturbation, and step. `examples/ion_acoustic.jl` is the full
version that also measures ω against k·c_s:

```julia
using HybridPlasmaPIC, Random

g  = FourierGrid((64,), (2π,))                 # 64 cells, box length 2π d_i
ps = ParticleSet{1,Float64}(64 * 400)          # 400 particles per cell
load_lattice_1d!(ps, 0.0, 2π)                  # quiet spatial load
set_density_weight!(ps, 1.0, g)                # weights so that n = n0 = 1
load_quiet_velocities!(ps, MersenneTwister(1), (0, 0, 0), (0, 0, 0))  # cold
for p in eachindex(ps.weight)                  # seed a small acoustic wave
    ps.v[1][p] += 0.01 * sin(ps.x[1][p])
end

st = HybridStepper(g, HybridModel(IsothermalElectrons(1.0)), CIC(), nparticles(ps))
init!(st, ps)
for _ = 1:1000
    step!(st, ps, 0.02)
end

b = energy_budget(ps, st.fields.B, st.fields.n, IsothermalElectrons(1.0), g)
println(b)   # (kinetic = ..., magnetic = ..., electron_internal = ..., electron_inertia = ..., total = ...)
```

Two things every setup needs:

- `set_density_weight!(ps, 1.0, g)`, so a uniform load deposits `n = n0 = 1`
  — otherwise every `1/n` term in Ohm's law is silently rescaled;
- a timestep from `recommended_dt(g; NB, integrator = :rk4)` (see
  [Time integration](#time-integration)) unless you know your whistler CFL.

For several positive ion populations, pass a vector of `ParticleSet`s to the
same initialization and stepping functions: `init!(st, species)` and
`step!(st, species, dt; NB)`, or the CAM-CL equivalents. Each population has its
own charge, mass, weights and particle count. They share one field update with
`n_e = sum(q_s*n_s)` and charge-weighted ion velocity; the density floor is
applied after summation. The single-population interface retains its proton
normalization. See [the proton/alpha example](examples/two_ion_hybrid.jl).

Populations need independent storage and a common velocity time level. Empty
populations and changing particle counts are supported; reinitialize when
adding particles loaded at a new physical velocity time level. Collection
stepping currently uses the serial periodic solvers. Its explicit predictor
has second-order momentum error in the uniform two-ion convergence test;
discrete momentum is not conserved exactly. Use `kinetic_energy(species)`,
`total_momentum(species)`, and the collection forms of `energy_budget` and
`momentum_budget` for totals; shared field energy is counted once.

A bounded [periodic shear hybrid](docs/SHEARED_PERIODIC_HYBRID.md) also has
complete source for logical-position/Cartesian-velocity ions, mapped magnetic
flux, collective RK4, physical diagnostics and synchronous checkpoint/archive
continuation. It is CPU 3D with odd grids and one fixed nonorthogonal map.
Runtime, scientific and resource acceptance remain open.

A separate [toroidal-annulus hybrid](docs/TOROIDAL_ANNULUS_HYBRID.md) now has
source for coupled logical-position/Cartesian-velocity ions, metric magnetic
flux and adiabatic electron pressure through all four RK4 stages. It accepts
tabulated axisymmetric magnetic seeds and tracks signed electrical and thermal
contact work in the synchronized state. The Cartesian drift supports stationary
specular and passive restitution walls, plus stationary or rotating diffuse
thermal walls. Hosted qualification of these wall modes, solid-axis regularity,
coupled equilibria, imported mesh geometry and backends remain open. [Completeness plan](docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md).

A separate [synchronous implicit EM family](docs/IMPLICIT_EM.md) now has complete
CPU D1–3 source for a joint particle-velocity/E/B solve, canonical continuity
current, actual constraint/work diagnostics and full physical restart. It admits
exact-neutral all-mobile CIC collections on odd periodic grids. Runtime,
scientific and resource acceptance remain open. The separate compatible
[periodic implicit Yee solver](docs/IMPLICIT_YEE_EM.md) supports 1D3V, 2D3V
and 3D3V cloud paths with signed periodic windings. The tensor solver checks
both Gauss constraints and uses schema 4 in 2D and schema 5 in 3D.

## The physics model

The core solver integrates the standard massless-electron hybrid model in
**Ω_ci-normalized units** (proton `q/m = 1`, `μ0 = 1`):

```
ions:      dx_s/dt = v_s,   dv_s/dt = (q_s/m_s)(E + v_s×B)
current:   J   = ∇×B
electrons: u_e = u_i − J/n
Ohm's law: E   = −u_i×B + (J×B)/n − ∇p_e/n + ηJ − ηH∇²J
Faraday:   ∂B/∂t = −∇×E,    ∇·B = 0  (spectrally enforced)
```

Scalar and CGL Ohm evaluation complete finite represented-factor expressions exactly
when intermediate products overflow or become subnormal, preserving the ordinary
arithmetic order otherwise. Scalar Hybrid Faraday with `de2=ηH=0` retains
original represented constitutive products on finite product-range events,
through the existing dyadic FFT owner. Broader source admission and FFT
conditioning remain open in the
[ideal-source implementation tracker](docs/IDEAL_FORCE_SOURCE_RANGE_WORK_ORDER.md).
Coupled ideal and Ohmic scalar pressure stages share complete signed source
recovery on derivative/product range events; see the
[pressure contract and pending verification](docs/SCALAR_PRESSURE_RATE_RANGE_PLAN.md).

| quantity | unit |
|---|---|
| length | ion inertial length `d_i = c/ω_pi` |
| time | inverse ion gyrofrequency `Ω_ci⁻¹` |
| velocity | Alfvén speed `v_A` |
| B, E | `B0`, `v_A B0` |
| density | `n0` |
| current | `B0/(μ0 d_i)` |
| pressure | `B0²/μ0` |

`PlasmaUnits(; n0, B0, mi)` plus `to_SI` / `to_normalized` convert the table's
quantities between this system and SI; `alfven_speed`, `gyrofrequency`, and
`inertial_length` give the reference scales. All six stored references, including
physical constants supplied to a positional constructor, must be finite and
positive. Ordinary conversions keep their arithmetic order. Range-sensitive
conversions evaluate the complete expression before rounding, recovering
representable results even when the scale itself cannot be represented.
`BigFloat` arithmetic uses the current working precision and rounding mode;
typed construction retains the precision of existing `BigFloat` references.

CUDA/Metal array conversion inspects ordinary results on the device and
synchronizes. Exceptional cases use host arithmetic, then return the original
backend and shape; zero-dimensional arrays return a scalar. Native Metal Float16/32
arrays and reference scales have been tested; native NVIDIA execution remains
unverified. See
[NORM-001](docs/NORMALIZATION_RANGE_PLAN.md) for coverage, costs and open gates.

### Electron closures

- `IsothermalElectrons(Te)` — `p_e = Te·n`
- `PolytropicElectrons(pe0, n0, γ)` — `p_e = pe0·(n/n0)^γ`
- `EvolvingElectrons(γ = 5/3)` — independent adiabatic scalar pressure,
  advanced with B by `HybridStepper`. Initialize `fields.pe` before `init!`;
  requires `γ > 1` and `η = ηH = de2 = 0`. Supports ion collections and MPI.
- `TransportElectrons(γ = 5/3)` — stored scalar pressure with constant Ohmic
  and hyperresistive transport (`η ≥ 0`, `ηH ≥ 0`, `de2 = 0`). Faraday uses
  `E = E_force + ηJ − ηH∇²J`; ions use `E_force`, with paired positive
  electron heating. Serial periodic CPU only; density must stay ≥ `nfloor`.
  The [S2 implementation and acceptance tracker](docs/TRANSPORT_SOURCE_RANGE_PLAN.md)
  records its finite-source domain and outstanding integration gates.
- `ConductingElectrons(γ = 5/3; κ)` — S3b source candidate: constant isotropic
  heat flux prepared from original `Q(pe)/Q(n)`, with bounded two-term
  preparation and projected full-Nyquist conduction in the complete pressure
  rate. Serial periodic CPU Float32/64 only; active κ requires nearest rounding
  and gradual underflow. FFTW accuracy remains qualified; policy-1 checkpoints
  are rejected under the required conduction policy 2.
  [Scope, timestep and pending verification](docs/EVOLVING_ELECTRONS.md#constant-isotropic-conduction-source-candidate).
- `FieldAlignedConductingElectrons(γ=5/3; κ_parallel, κ_perpendicular=0)` —
  varying-B tensor heat transport of scalar pressure, using the actual joint
  stage field, all three B components and separate diagonal Nyquist channels.
  Equal coefficients retain isotropic arithmetic; unequal coefficients require
  nonzero B. Serial periodic CPU and fixed-step ion-ion composition are the
  implemented scope, with complete policy-3 restart and fresh-density budgets.
  [Source contract and pending acceptance](docs/FIELD_ALIGNED_CONDUCTION.md).
- `FluxLimitedConductingElectrons(γ=5/3; kappa, electron_mass)` evolves scalar
  pressure with a joint vector heat-flux cap. Select constant conductivity or
  `conductivity=:spitzer`. The serial periodic CPU implementation checks the
  prepared flux and projected conductive entropy at each active stage and
  saves policy-4 state. [Model, admitted domain and validation status](docs/FLUX_LIMITED_ELECTRON_CONDUCTION.md).
- `FieldAlignedFluxLimitedConductingElectrons` uses constant parallel and
  perpendicular conductivities with one cap for the full physical heat flux
  and the diagonal Nyquist channels. Its tensor uses the current pressure-stage
  magnetic field and restarts under policy 5. [Tensor cap and scope](docs/FLUX_LIMITED_ELECTRON_CONDUCTION.md).
- `FieldAlignedSpitzerConductingElectrons` scales the same capped tensor by
  `(pe/ne/reference_temperature)^(5/2)` at each pressure stage. Its default is
  parallel-only conduction. Policy 6 retains the reference temperature and law.
  [Field-aligned Spitzer model](docs/FLUX_LIMITED_ELECTRON_CONDUCTION.md#field-aligned-spitzer-conductivity).
- `FaceFluxLimitedConductingElectrons(; kappa, electron_mass)` uses a
  hot-donor cap and conservative face heat flux through mixed cold and warm
  cells in the standalone periodic 1D–3D CPU hybrid stepper. Policies 7
  (1D) and 8 (2D/3D) retain accepted work and entropy receipts.
  [Scope and acceptance](docs/FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md).
- `JointFaceFluxLimitedConductingElectrons` uses a field-aligned tensor and
  one outgoing saturation bound across each donor's faces. It handles mixed
  cold and warm pressure with constant or capped Spitzer scaling. Policy 9
  retains the thermal receipts.
  [Joint face model](docs/FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md#joint-field-aligned-face-cap).
- `EvolvingCGLElectrons(minimum_B)` evolves separate perpendicular and
  parallel pressures with the periodic Hall stages and accounts for tensor
  work. [Evolving gyrotropic electrons](docs/EVOLVING_GYROTROPIC_ELECTRONS.md).
- `CGLElectrons(p⊥0, p∥0, n0, B0)` — anisotropic double-adiabatic
  (Chew–Goldberger–Low): `p_⊥ ∝ n·B`, `p_∥ ∝ n³/B²`, entering Ohm's law
  through the full gyrotropic pressure-tensor force `−(∇·P_e)/n`. (Note the
  fluid mirror mode has no short-wavelength cutoff, so strongly
  mirror-unstable CGL states blow up — a property of the CGL model itself.)

Evolving pressure must remain finite and nonnegative at every RK4 stage;
rejected steps restore public state without clipping pressure. See the
[initialization, timestep, restart, and energy guide](docs/EVOLVING_ELECTRONS.md).
`AntennaHybridStepper` drives the periodic evolving-pressure or scalar
transport solver with an owned spatial electric profile and an optional
signed time envelope. A finite reciprocal reservoir can supply magnetic
work or absorb it before the step refreshes the carried electric field and
ion force.
[Source phase and restart](docs/ANTENNA_HYBRID.md). On native MPI pencils,
`distributed_hybrid(...; antenna=...)` accepts a fixed or timed Fourier
mode with an optional finite reciprocal reservoir. Repartitioned restart
preserves the represented curl and replays the reservoir work. Both
reservoir implementations accept optional constant or piecewise-linear
power on the accepted source clock.
[Distributed antenna](docs/DISTRIBUTED_HYBRID_ANTENNA.md).
The standalone `advance_electron_pressure!` remains a forward-Euler building
block; it does not provide the coupled stepper's validation or rollback.

### Optional physics (off by default; `nfloor` is an always-on guard)

`HybridModel(closure; η = 0.0, ηH = 0.0, de2 = 0.0, nfloor = 1e-6)`:

- `η` — resistivity (`+ηJ` in Ohm's law),
- `ηH` — hyper-resistivity (`−ηH∇²J`),
- `de2` — electron inertia `d_e²`: keeps the leading finite-electron-mass term
  by filtering the **transverse** part of `E` with `1/(1 + d_e²k²)`, capping
  the whistler frequency at the `d_e` scale (the longitudinal/electrostatic
  field is untouched, as the physics requires); `de2 = 0` recovers the
  massless model exactly,
- `nfloor` — density floor protecting the `1/n` divisions.

## Time integration

`HybridStepper` and `CAMCLStepper` are explicit and second order. They subcycle
`B` through the stiff whistler branch with frozen midpoint ion moments. The
separate synchronous implicit family has the bounded solve contract below;
collisional composition has its stated first-order contract:

- **`HybridStepper`** (`init!`, `step!(st, ps, dt; NB)`) — the default.
  Boris leapfrog for particles; `B` advanced `n → n+1` by `NB` RK4 substeps;
  the carried `E` recomputed each step. Supports every closure, including CGL;
  `EvolvingElectrons` advances pressure through the same RK4 stages as B.
- **`CAMCLStepper`** (`init_camcl!`, `step_camcl!(st, ps, dt; NB ≥ 2)`) —
  Matthews' CAM-CL (J. Comput. Phys. 112, 102, 1994): current advance method
  plus a cyclic-leapfrog `B` subcycle whose two staggered field copies persist
  across particle steps (neutrally stable, non-dissipative, for whistler
  `ω·h < 2` per substep; two Ohm evaluations per substep instead of RK4's
  four). Algebraic scalar closures only.
- **`ImplicitHybridStepper(g, model, CIC(), species; ...)`** (`init!`, `step!`) —
  synchronous CPU Float32/64 periodic positive-ion collections with isothermal or
  independently evolving scalar electron pressure. All ion velocities, B and
  active pe enter one bounded Newton–GMRES Boris-map/Faraday/pressure solve.
  Strict density, fresh residual gates, endpoint/report staging and complete
  checkpoint/archive are source-implemented. Load full-time velocities; no
  leapfrog priming or hidden timestep retry occurs. Numerical convergence,
  temporal order, conservation error and cost remain untested; see the
  [represented equations and limitations](docs/IMPLICIT_HYBRID.md).
- **`CollisionalHybridStepper`** (`init!`, `step!(st, species, dt; NB)`) —
  `HybridStepper` composed with cell-local Coulomb collisions. Each step
  scatters half-level velocities at the new positions for the accepted interval,
  then forms the carried `E` from the scattered velocities. First order, CPU,
  ideal massless isothermal/evolving or algebraic CGL electrons, or constant
  Ohmic/hyperresistive transport (`de2=0`). The field substep advances stored
  scalar pressure with applicable heating; ion-ion collisions hold it fixed. Checkpoints
  carry pressure, the transport ion force and the advanced RNG. Optional
  [electron–ion thermal exchange](docs/ELECTRON_ION_THERMAL_EXCHANGE.md) couples
  NGP/CIC/TSC scalar pressure and actual ion thermal energy with accounted
  rounding and complete source/RNG restart. New stored-pressure/source extensions await CI;
  [scope and verified state](docs/COLLISIONAL_HYBRID.md).
  [CGL composition](docs/COLLISIONAL_CGL.md) retains trial-B tensor force,
  original invariant coefficients, full anisotropic rollback and schema4 restart;
  its scalar thermal option remains disabled and new acceptance is pending.

**Choosing dt.** `recommended_dt(g; NB = 1, integrator = :rk4, safety = 0.8,
η = 0.0, ηH = 0.0)` returns a conservative particle step from the whistler CFL
evaluated at the spectral-corner wavenumber `kmax = √Σ_d (π/Δx_d)²` (the
stiffest representable mode in 2D/3D — a single-axis Nyquist estimate is up to
`D×` too optimistic), additionally capped by Boris gyro-accuracy
(`Ω_ci·Δt ≤ 0.3`) and, when `η`/`ηH` are supplied, by damping stability.
Damped RK4 uses a [joint complex-rate bound](docs/RK4_MIXED_STABILITY_PLAN.md):
separate wave and decay limits do not ensure stability together. In 1D, in the fine-grid limit
`kmax·d_i ≫ 1`, it reduces to the familiar `Ω_ci Δt ≲ (1/π)(Δx/d_i)²`.
These limits do not bound evolving-pressure advection/compression or
ion-acoustic accuracy; choose and refine `dt` to resolve those dynamics too.

BigFloat-backed timestep parameters use [directed lower bounds](docs/BIGFLOAT_TIMESTEP_CONTEXT_PLAN.md)
at private precision and return at the caller's BigFloat precision. The helper
preserves numerical settings and rejects an exponent context that cannot
certify a finite positive step. Native fixed-width recommendations retain their
arithmetic; a CN call with otherwise native parameters ignores a BigInt
subcycle count and keeps its native result.
The enclosure assumes correct MPFR primitives; the separate
[concurrent MPFR runtime gap](docs/MPFR_CONCURRENCY_PLAN.md) remains open.

`run_whistler` is a separate linear Fourier reference for Crank–Nicolson versus
forward Euler. Its `cn_multiplier` preserves finite phase components across
extreme products, including near quadrature; the driver combines the complete
frequency before exceptional rounding. Frequencies beyond finite Float64 range
raise `ArgumentError`. Rational-only multiplier calls remain exact and widen
the integer type when needed. See the [linear CN contract](docs/LINEAR_CN_RANGE_PLAN.md)
for compatibility and validation. Hardware floating timesteps with fixed-width
counts or positive BigInt counts fitting Int reuse each mode's multiplier while
preserving its ordered history. The [packet allocation plan](docs/WHISTLER_PACKET_ALLOCATION_PLAN.md)
and [bounded-counter follow-up](docs/WHISTLER_BIGINT_COUNTER_PLAN.md) record the
compatibility and measured allocation gates. The separate coupled
[implicit hybrid solver](docs/IMPLICIT_HYBRID.md) has its own residual, phase and
work-defect contract. Its `recommended_dt` estimates particle and wave
resolution from the stored state. Nonlinear and resource qualification remain
in the [implementation plan](docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md).

## Beyond the hybrid model

| model | what it is | entry points |
|---|---|---|
| **Open Hall hybrid** | CPU D2/3 positive-ion numerical reservoirs, SBP-volume CIC or TSC and projected full-Hall RK4. Evolving pressure supports scalar, fixed-axis or capped field-aligned conductivity and Robin or prescribed heat at either face. Physical, source and RNG histories restart together. [Model](docs/OPEN_HALL_HYBRID.md) · [Thermal boundaries](docs/OPEN_HALL_THERMAL_BATH.md) | `OpenHallHybrid`, `OpenHallReservoir`, `init!`, `step!`, `open_hall_diagnostics` |
| **Distributed mixed Hall operators** | native D2/3 CPU pencils, local SBP x, transverse Fourier, Hall induction, tangential SAT, perpendicular projection, and projected RK4 with fixed ion moments, isothermal or evolving scalar electron pressure, and exact work reductions. [Operator scope](docs/DISTRIBUTED_MIXED_HALL_OPERATORS.md) | `distributed_mixed_shock_operators`, `distributed_mixed_hall_workspace`, `distributed_mixed_hall_sat_workspace`, `distributed_mixed_hall_projection_workspace`, `distributed_mixed_hall_step_workspace`, `advance_mixed_hall_field!` |
| **Distributed mixed Hall PIC** | native D2/3 CPU pencils with live ions, absorbing x faces and independently scheduled ion inflow, transverse migration, evolving or isothermal pressure, exact work and same- or changed-layout restart. MPI runtime qualification remains open. [Model and limits](docs/DISTRIBUTED_MIXED_HALL_PIC.md) | `distributed_mixed_hall_pic`, `step!`, `mixed_hall_pic_state`, `save_mpi_checkpoint`, `load_mpi_checkpoint!` |
| **Mixed Hall operators** | D2/3 CPU SBP-x/periodic-transverse raw isothermal full-Hall RHS, transpose, exact face-work ledger and constrained perpendicular field/rate projection; [source contract](docs/MIXED_HALL_OPERATORS.md). Runtime acceptance remains open; the separate coupled numerical-reservoir source is described above | `MixedShockOperators`, `MixedHallWorkspace`, `mixed_hall_rhs!`, `MixedHallProjectionWorkspace`, `project_mixed_field!`, `project_mixed_rate!` |
| **Hall-MHD** | periodic single-fluid Hall-MHD with algebraic electron closures; ion pressure `p_i = Ti·n`; the electron pressure force acts in both Ohm's law and the bulk momentum equation; explicit RK4 with divergence-free projection | `HallMHDModel`, `HallMHDState`, `step_hall_mhd!` |
| **Electrostatic PIC** | arbitrary kinetic species on periodic CPU grids, explicit charge/background policy, shared spectral Poisson field and synchronized leapfrog in 1D/2D/3D; scalar electron compatibility | `ElectrostaticPIC` (or `Electrostatic1D`), `init_espic!`, `step_espic!` |
| **Electromagnetic PIC** | periodic spectral current correction and Gauss initialization in D1–3; arbitrary-species CPU collections with dividing strides or persistent nondividing deadlines, optional sampled-state limits/relativity and mobile/fixed populations; [source contracts and pending acceptance](docs/EMPIC_SPECIES_IMPLEMENTATION.md) | `EMPIC`, `EMPIC1D`, `set_empic_schedule!`, `set_empic1d_schedule!`, `init_empic!`, `step_empic!`, `charge_conservation_residual`, `electromagnetic_diagnostics` |
| **Bounded Maxwell vacuum** | staggered Yee fields in 1D–3D with periodic or homogeneous conducting axes, synchronized second-order stepping, CFL rejection, compatible divergence and energy/Poynting diagnostics; native stencils under the normwise accuracy contract; [field-only checkpoint/archive source](docs/MAXWELL_VACUUM_CHECKPOINT.md), with restart acceptance deferred; particle coupling and absorbing layers remain separate models/work | `YeeGrid`, `MaxwellVacuum`, `step_maxwell!`, `yee_divergence!`, `yee_poynting_flux` |
| **Conductive Yee field layer** | graded scalar electric/magnetic conductivity in D1–3 CPU Float32/64, midpoint damping around canonical Yee KDK, exact loss/work/defect ledgers and optional per-face loss through restart; [source contract](docs/YEE_CONDUCTIVE_LAYER.md) | `YeeConductiveLayer`, `init!`, `step_maxwell!`, `absorber_diagnostics` |
| **Directional Yee PML** | source-free D1–3 CPU Float32/64 causal directional ADE memories, fixed-step midpoint KDK, signed exchange/field-defect budgets and full checkpoint/archive; [source contract](docs/YEE_PML.md); reflection/stability, runtime acceptance, general CPML and coupled PIC remain open | `YeePML`, `init!`, `step_maxwell!`, `pml_diagnostics` |
| **Distributed electrostatic PIC** | rank-owned periodic 3D CPU Float32/64 CIC or TSC collections, complete remote stencils, direct migration, shared leapfrog and exact charge/energy/momentum diagnostics, explicit `grid_dc=:project`. [Source scope](docs/DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md) · [Checkpoint and repartition](docs/DISTRIBUTED_ELECTROSTATIC_CHECKPOINT.md) | `distributed_electrostatic_pic`, `init_espic!`, `step_espic!`, `poisson_E!`, `electrostatic_diagnostics` |
| **Distributed collisional ES PIC** | fixed-step 3D CPU ES/local-Coulomb source composition, owned-cell bins and full physical restart with a rank RNG or a [global-cell seed](docs/DISTRIBUTED_COLLISION_GLOBAL_STREAM.md); zero background, required neutrality and equal positive permittivity/count conversion; [scope and deferred acceptance](docs/DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md) | `distributed_collisional_electrostatic_pic`, `init!`, `step!`, `electrostatic_diagnostics`, `save_mpi_checkpoint`, `load_mpi_checkpoint!` |
| **Distributed electromagnetic PIC** | rank-owned periodic 3D CPU Float32/64 all-mobile CIC or TSC, optional relativistic Boris, actual midpoint current and matching or repartitioned restart. [Scope](docs/DISTRIBUTED_EMPIC_IMPLEMENTATION.md) · [Checkpoint](docs/DISTRIBUTED_EMPIC_CHECKPOINT.md) | `distributed_empic`, `init_empic!`, `step_empic!`, `maxwell_cfl`, `electromagnetic_diagnostics` |
| **Distributed collisional EM PIC** | fixed-step actual-pencil EM/local-Coulomb source composition with owned cells, preserved eleven-field/current history and full physical restart with a rank RNG or a [global-cell seed](docs/DISTRIBUTED_COLLISION_GLOBAL_STREAM.md); [scope and deferred acceptance](docs/DISTRIBUTED_COLLISIONAL_EMPIC.md) | `distributed_collisional_empic`, `init!`, `step!`, `electromagnetic_diagnostics`, `save_mpi_checkpoint`, `load_mpi_checkpoint!` |
| **Distributed hybrid** | actual-pencil 3D CPU Float32/64 positive ions with CIC or TSC, evolving scalar or gyrotropic electron pressure, Hall RK4 and collective diagnostics. The scalar closures also support isotropic or fixed-axis diagonal conduction and paired Ohmic heating where applicable. [Source scope](docs/DISTRIBUTED_HYBRID_IMPLEMENTATION.md) · [Checkpoint and repartition](docs/DISTRIBUTED_HYBRID_CHECKPOINT.md) | `distributed_hybrid`, `init!`, `step!`, `hybrid_diagnostics`, `recommended_dt`, `save_mpi_checkpoint`, `load_mpi_checkpoint!` |
| **Distributed periodic Poisson field** | static rank-owned 3D CPU Float32/64 field solve, canonical mode arithmetic, exact represented neutrality or explicit uniform compensator, staged fields and exact charge ledger; [source scope and deferred acceptance](docs/DISTRIBUTED_POISSON_FIELD.md); composes with the distributed ES model | `distributed_poisson_field!` |
| **Distributed periodic Maxwell vacuum** | source implementation of rank-owned 3D CPU spectral KDK over physical PencilArrays, strict spectral CFL, staged fields and collective energy/divergence diagnostics; [scope and deferred acceptance](docs/DISTRIBUTED_MAXWELL_IMPLEMENTATION.md); [checkpoint and repartition](docs/DISTRIBUTED_MAXWELL_CHECKPOINT.md) | `distributed_maxwell_vacuum`, `step_maxwell!`, `maxwell_cfl`, `em_field_energy`, `distributed_maxwell_diagnostics` |
| **Prescribed-current Yee fields** | 1D current impulses on electric lattices, all-node charge including conducting surfaces, source work and fixed-step modified energy; [scope and example](docs/SOURCED_YEE_FIELDS.md) | `step_maxwell!(model, dt, impulse)`, `yee_electric_charge!`, `yee_source_work`, `yee_modified_energy` |
| **Closed Yee static particle coupling** | CPU 1D point/CIC charge, longitudinal endpoint impulse and path voltage; optional finite physical-width triangular-cloud family with stationary work-adjoint field ([contract and pending CI](docs/BOUNDED_PARTICLE_COUPLING_PLAN.md)); point/CIC wall-contact models remain open; finite-cloud reflection and capture use separate coupled source candidates | `YeeChargeWorkspace`, `YeeTriangularCloud`, `yee_particle_charge!`, `yee_longitudinal_impulse!`, `yee_longitudinal_voltage`, `yee_longitudinal_field` |
| **Static composite electrostatic PIC** | source-implemented CPU 1D nested 2:1 hierarchy, unique-leaf mixed Neumann field solve, fixed physical clouds, synchronous Verlet and real coarse/fine crossings, exact charge/work/rounding diagnostics and complete physical restart; [scope and pending acceptance](docs/STATIC_COMPOSITE_ELECTROSTATIC.md). The dynamic families below own regrids; interface self-force/convergence acceptance remains open | `StaticAMRHierarchy1D`, `StaticCompositeElectrostaticPIC`, `init!`, `step!`, `composite_electrostatic_diagnostics`, `patch_electric_field` |
| **Dynamic 1D composite electrostatic PIC** | CPU 1D completed-boundary refine/coarsen with canonical physical-cloud Neumann/KDK epochs, preserved particles/global phase, actual mesh-energy exchange and complete topology-aware restart; [source scope and pending acceptance](docs/DYNAMIC_COMPOSITE_ELECTROSTATIC.md). Automatic tagging is two-level; hybrid/EM, subcycling and backends remain open | `DynamicCompositeElectrostaticPIC`, `init!`, `step!`, `regrid!`, `adapt!`, `composite_electrostatic_diagnostics` |
| **3D adaptive Yee topology** | coarse/fine edge and face cochains, exact oriented grad/curl/divergence, and conservative restriction from aligned periodic or conducting Yee fields. [Topology and transfer](docs/ADAPTIVE_YEE_TOPOLOGY.md) | `AdaptiveYeeTopology`, `adaptive_yee_gradient`, `adaptive_yee_curl`, `adaptive_yee_divergence`, `adaptive_yee_restrict` |
| **Adaptive Yee Hall induction** | Fixed 3D topology and positive prescribed ion charge density. Accepts prescribed ion velocity or weak ion current rate and optional fixed resistivity. The midpoint step checks exact magnetic divergence and the paired motional, Joule and residual work. [Operator, step and pending qualification](docs/ADAPTIVE_YEE_HALL_INDUCTION.md) | `AdaptiveYeeHallInduction`, `adaptive_yee_hall_induction`, `adaptive_yee_hall_midpoint` |
| **Adaptive Yee coupled Hall and ion step** | Periodic fixed-topology step with live nonrelativistic ions and prescribed or path-derived charge density. The step checks charge continuity, magnetic divergence and paired work. [Coupled step](docs/ADAPTIVE_YEE_HYBRID_STEP.md) · [Density from ion paths](docs/ADAPTIVE_YEE_PATH_ION_DENSITY.md) | `AdaptiveYeePathIonDensity`, `adaptive_yee_hybrid_step` |
| **Persistent adaptive Yee hybrid PIC** | Coupled Hall and ion steps at a fixed interval, optional per-leaf Joule and prescribed external electron heat, scalar, diagonal, capped Spitzer, constant tensor or field-aligned diffusion with optional Spitzer scaling and flux limits, and conservative completed-state regrids. An ideal Hall option adds barotropic electron pressure and exact signed pressure mesh work. Includes checkpoint and archive replay. [Model and pending qualification](docs/ADAPTIVE_YEE_HYBRID_PIC.md) | `AdaptiveYeeHybridPIC`, `adaptive_yee_hybrid_state`, `step!`, `save_checkpoint`, `load_checkpoint!`, `archive_run`, `load_archive!` |
| **Adaptive Yee vacuum Maxwell** | fixed 3D coarse/fine topology, optional per-leaf relative permittivity and permeability, synchronized time advance, Gauss diagnostics, and raw/archive restart. [Vacuum model and limits](docs/ADAPTIVE_MAXWELL_VACUUM.md) | `AdaptiveMaxwellVacuum`, `init!`, `step_maxwell!`, `maxwell_cfl`, `adaptive_maxwell_diagnostics` |
| **Charge-conserving adaptive Yee Maxwell** | 3D coarse/fine topology, prescribed path currents, optional per-leaf permittivity, permeability and Ohmic conductivity, and completed-state regridding with charge, magnetic flux and material-region checks. [Sourced model](docs/ADAPTIVE_MAXWELL_SOURCED.md) | `AdaptiveMaxwellSourced`, `AdaptiveYeeCoupling`, `adaptive_yee_deposit_current`, `init!`, `step_maxwell!`, `regrid!`, `adaptive_maxwell_diagnostics` |
| **Adaptive 2D/3D composite electrostatic PIC** | Coupled CPU species, balanced dyadic patches, constrained Q1 fields with periodic, conducting or Neumann axes, tensor dielectric regions, completed-state changes to material, outward displacement and corner voltage, signed work and topology-aware restart. [Model and boundaries](docs/ADAPTIVE_COMPOSITE_ELECTROSTATIC.md) | `CartesianAMRHierarchy`, `AdaptiveCompositeElectrostaticPIC`, `init!`, `step!`, `regrid!`, `adapt!`, `set_neumann_flux!`, `set_electrode_corners!`, `set_dielectric_permittivity!`, `set_electrostatic_boundary_profiles!`, `composite_electric_field`, `composite_electrostatic_diagnostics` |
| **Resident CUDA isothermal hybrid** | source-implemented optional single-device D1/3V Float64 CIC or TSC lifecycle, shared numerical owners, magnetic subcycles, full predictor diagnostics and physical checkpoint/archive; [source contract and required NVIDIA acceptance](docs/CUDA_HYBRID.md). Hosted extension-load checks do not establish device correctness or performance | `CUDAHybridStepper`, `cuda_hybrid_stepper`, `init!`, `step!`, `cuda_hybrid_host_snapshot`, `cuda_hybrid_host_diagnostics` |
| **Resident CUDA Yee electromagnetics** | periodic single-device D1/3V Float64, compatible CIC or TSC charge and trajectory current, synchronized Boris and Maxwell fields, Gauss/work diagnostics and checkpoint/archive. NVIDIA runtime acceptance remains open. [Model and limits](docs/CUDA_YEE_ELECTROMAGNETIC.md) | `CUDAYeeEMStepper`, `cuda_yee_em_stepper`, `init!`, `step!`, `cuda_yee_em_host_diagnostics` |
| **MPI/CUDA electrostatic PIC** | periodic D1/3V Float64, device-owned slabs and particles with CIC or TSC, scalar MPI Gauss coupling, staged neighbor or direct rank migration, and restart across slab counts. Multi-device execution remains open. [Model and limits](docs/CUDA_MPI_ELECTROSTATIC.md) | `cuda_mpi_electrostatic_stepper`, `init!`, `step!`, `cuda_mpi_electrostatic_diagnostics`, `save_mpi_checkpoint`, `load_mpi_checkpoint!` |
| **Resident Metal electrostatics** | periodic single-device D1/3V Float32, matched nodal CIC or TSC and face motion, device Gauss scan, synchronized Verlet, work and restart. Apple GPU runtime acceptance remains open. [Model and limits](docs/METAL_ELECTROSTATIC.md) | `MetalElectrostaticStepper`, `metal_electrostatic_stepper`, `init!`, `step!`, `metal_electrostatic_host_diagnostics` |
| **Resident Metal vacuum Maxwell** | periodic 1D Float32, both transverse Yee polarizations, fixed device timestep and raw/archive restart. [Model and limits](docs/METAL_MAXWELL_VACUUM.md) | `MetalMaxwellVacuum`, `metal_maxwell_vacuum`, `step_maxwell!`, `metal_maxwell_vacuum_host_diagnostics` |
| **Resident Metal Yee electromagnetics** | periodic single-device D1/3V Float32, nonrelativistic Boris motion, compatible CIC or TSC trajectory current, longitudinal Ampère and both transverse polarizations, with Gauss/work diagnostics and raw/archive restart. Apple GPU qualification remains open. [Model and limits](docs/METAL_YEE_ELECTROMAGNETIC.md) | `MetalYeeEMStepper`, `metal_yee_em_stepper`, `step!`, `metal_yee_em_host_diagnostics` |
| **Resident Metal isothermal hybrid** | periodic power-of-two D1/3V Float32 grids, device-resident CIC or TSC and Boris stages, native spectral Hall evolution, raw and archive restart. Apple GPU qualification remains open. [Model and limits](docs/METAL_HYBRID.md) | `MetalHybridStepper`, `metal_hybrid_stepper`, `step!`, `metal_hybrid_host_diagnostics` |
| **Event-free longitudinal cloud PIC** | source candidate for CPU 1D synchronized electrostatic Verlet coupling, background/free plates, strict impact-risk rejection, diagnostics and restart; [contract and pending GitHub acceptance](docs/BOUNDED_PARTICLE_COUPLING_PLAN.md#event-free-longitudinal-coupled-source-candidate) | `YeeLongitudinalPIC`, `init!`, `step!`, `yee_longitudinal_diagnostics` |
| **Bounded 1D3V electromagnetic cloud PIC** | synchronized Boris/Yee with all three cloud current components, PEC, optional transverse damping, passive terminal or grouped drift capture, independent stationary specular, passive restitution or diffuse thermal laws with a bounded contact count per marker on closed PEC faces, and prescribed or thermal inflow from either PEC face, with optional flux, temperature and tangential drift profiles and first-drift capture. [Base model](docs/BOUNDED_PARTICLE_COUPLING_PLAN.md#event-free-1d3v-electromagnetic-source-candidate) · [Charged layer](docs/YEE_TRANSVERSE_CONDUCTIVE_PIC.md) · [Capture](docs/YEE_TERMINAL_CAPTURE.md) | `YeeElectromagneticPIC`, `init!`, `step!`, `yee_electromagnetic_diagnostics` |
| **Implicit periodic Yee PIC** | coupled periodic D1–3 particle motion and Maxwell midpoint with three velocity components, compatible cloud current with signed windings, optional relativistic proper momentum, bounded physical kinetic work and restart. [Model and limits](docs/IMPLICIT_YEE_EM.md) | `ImplicitYeeEMPICStepper`, `init!`, `step!`, `implicit_yee_em_diagnostics` |
| **Event-local longitudinal reflection** | closed 1D CPU Float32/64 finite-cloud solver with passive restitution, charged interval deposition and wall receipts. The default admits one contact cluster. Set `max_contact_clusters` for a bounded sequence. [Contact certificates and restart](docs/YEE_IMPACT_LONGITUDINAL.md) | `YeeImpactLongitudinalPIC`, `init!`, `step!`, `yee_impact_longitudinal_diagnostics` |
| **Isolated passive longitudinal capture** | nonrelativistic CPU Float32/64 finite-cloud source candidate on a closed 1D grid; KDK with original forces, at most one uniquely isolated certified-passive capture per external step, full death current, dynamic exact plates, stable Vector compaction and distinct restart; [scope and pending GitHub acceptance](docs/YEE_ABSORBING_LONGITUDINAL.md) | `YeeAbsorbingLongitudinalPIC`, `init!`, `step!`, `yee_absorbing_longitudinal_diagnostics` |
| **Quasineutral inertial hybrid** | periodic CPU 1D3V CIC ions, pressureless or adiabatic finite-mass fluid electrons, full nodal electric solve, and synchronized restart. [Model and qualification](docs/QUASINEUTRAL_INERTIAL_HYBRID.md) | `QuasineutralInertialHybrid`, `init!`, `step!`, `quasineutral_inertial_state`, `quasineutral_inertial_diagnostics` |
| **Finite-mass electron Maxwell fluid** | periodic 1D3V, pressureless, barotropic, adiabatic or ten-moment electrons. Adiabatic and ten-moment electrons support Fourier heat conduction. The ten-moment law also supports field-aligned tensor heat and independent constant or density-temperature rates for isotropization and magnetic-axis relaxation, including their combined source. Optional kinetic ions share a charge-conserving current and synchronized restart. [Model and limits](docs/YEE_COLD_ELECTRON_FLUID.md) | `YeeColdElectronFluid`, `yee_electron_pressure_tensor`, `yee_fluid_ions`, `init!`, `step!`, `yee_cold_electron_diagnostics` |
| **Adaptive Yee electromagnetic PIC** | 3D coarse/fine mesh, fixed permittivity, permeability and Ohmic conductivity, charge-conserving particle paths, specular, passive restitution, stationary or tangentially driven thermal walls, independent stationary face laws, PEC capture, prescribed inflow, and thermal inflow on whole faces or rectangular patches, with optional profiles for flux, temperature, and tangential drift. Includes first-flight capture, regridding and global substeps with restart. [Model](docs/ADAPTIVE_YEE_EMPIC.md) · [Global substeps](docs/ADAPTIVE_YEE_EMPIC.md#global-coupled-substeps) | `AdaptiveYeeEMPIC`, `adaptive_yee_particles`, `init!`, `step!`, `regrid!`, `adapt!`, `adaptive_maxwell_diagnostics` |
| **Self-consistent slab gyrokinetics** | CPU 3D full-f ring-TSC and collective RK4. Electrostatic runs support adiabatic or kinetic electrons, periodic mirrors and Lorentz pitch diffusion, and cell-local conservative pair relaxation. A mirror guide exchanges perpendicular pair energy at fixed parallel velocities. The constant-guide electromagnetic option evolves signed kinetic species and the parallel vector potential. Its explicit zero-Larmor mode supports perpendicular pair exchange, and finite-Larmor markers with identical ring rows support parallel pair exchange. Both field families support restart. [Model and pending acceptance](docs/SLAB_GYROKINETIC.md) | `GyrocentreSet`, `SlabGyrokineticPIC`, `init!`, `step!`, `slab_gyrokinetic_diagnostics` |
| **Coupled toroidal-annulus hybrid** | CPU 3D Float32/64 on circular or vertically elongated annuli, Cartesian kinetic ions, metric magnetic flux and adiabatic pressure. Includes electrical and thermal field contact work, nodal incoming pressure profiles, rotating loads, tabulated or G-EQDSK magnetic and optional electron pressure seeds, and RF heating with restart. The Cartesian ion drift supports stationary specular and passive restitution, plus diffuse thermal walls with optional azimuthal rotation. The two faces can use independent laws, with optional rotation on either diffuse thermal face. Restart retains wall heat, mechanical work and velocity rounding. Hosted verification, solid axis and broader shapes remain open. [Contract](docs/TOROIDAL_ANNULUS_HYBRID.md) | `ToroidalAnnulusGrid`, `ToroidalAnnulusHybridPIC`, `load_toroidal_annulus_cold!`, `load_toroidal_annulus_rotating!`, `toroidal_annulus_vacuum_flux`, `read_toroidal_geqdsk`, `toroidal_annulus_contact`, `toroidal_annulus_specular_contact`, `toroidal_annulus_specular_drift`, `toroidal_annulus_material_phase`, `toroidal_annulus_material_stencil`, `toroidal_annulus_diagnostics` |
| **Fusion geometry / AMR utilities** | toroidal metric operators, local guiding-centre updates and finite-volume AMR primitives; solid-axis toroidal and broader multidimensional adaptive plasma solvers remain [planned](docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#cap-006--geometry-gyrokinetics-and-adaptive-plasma-evolution) | `ToroidalGrid`, `metric_gradient`, `GuidingCentre`, `push_guiding_centre!`, `AMRGrid`, `refine` |
| **KdV reference** | integrating-factor pseudo-spectral KdV solver + analytic soliton, used as a nonlinear-wave verification target | `kdv_solve`, `kdv_soliton` |

The two event-free closed Yee source candidates retain exact original-geometry E/B
gathers, q/m and full-dt half through canonical Boris, rounding only final
half-kick velocities. Static IEEE-valued gather APIs keep their finite-output
contract. Coupled schema 2 records the new force policy and rejects schema 1;
ordinary native velocity bits are not preserved. Runtime/compiler/format and
complete-step resource acceptance remain pending.

The bounded vacuum model uses a constant-step Maxwell stability bound.
Individually sub-CFL steps do not guarantee stability for an arbitrary variable
step sequence; see its [centering and stability contract](docs/BOUNDED_MAXWELL_IMPLEMENTATION.md#discrete-contract-and-derivation).

The PIC models share the grid, particle, and diagnostic infrastructure with
the hybrid stepper. Periodic ES/EM collections require writable, independent
host particle storage; known read-only and atomic-only Base storage rejects
before publication, including through standard wrappers. Their species and
time-level contracts differ;
[the electrostatic collection example](examples/electrostatic_species.jl) shows a
neutral pair plasma. Hall-MHD shares the grid and field machinery, and the KdV
solver is a standalone verification tool.

CPU hybrid/CAM-CL and electrostatic collection movers retain original finite
charge and positive mass when their derived ratio loses range. Their storage,
charge/density, field and output checks still apply; see the
[factor contract and pending GitHub verification](docs/PARTICLE_CHARGE_MASS_RANGE_PLAN.md).

For an initialized ES collection, call `poisson_E!(state)` after manually changing
positions, weights or charges, or adding particles, to refresh the self-field
without resetting the velocity phase. New velocities must use the existing
shared half level. Replacing or reordering populations instead requires
`init_espic!` and physical full-time velocities.

General ES/EM longitudinal projections preserve finite results when intermediate
wavenumber squares or products lose range. The EM continuity diagnostic also
retains range-sensitive density differences and timestep-weighted currents through
normalization. Its existing spectral input restrictions and FFT accuracy limits
still apply, particularly when large terms nearly cancel. See the
[diagnostic scope](docs/CONTINUITY_DIAGNOSTIC_RANGE_PLAN.md) and remaining
[current-correction and ES/Gauss range limits](docs/EMPIC_RANGE_PLAN.md).

Relativistic particle updates resolve the near-light Lorentz gap from stored
velocity components. Priming has a residual-certified rounding tier before
high-precision replay; [particle arithmetic notes](docs/PARTICLE_PRIMING_INTERVALS.md)
describe its compatibility slices and remaining near-light limits.

Gathered particle fields must remain fixed during a push. `push_gathered!` rejects
detectable overlap with particle positions or velocities before mutation on CPU
and Metal; shared read-only fields and metadata remain supported. See the
[field-storage contract](docs/GATHERED_FIELD_STORAGE_PLAN.md).

Nonrelativistic CPU Boris kicks preserve original species charge and mass in
public pushes and model kick owners. Native admission checks range and the
four-ulp accuracy bound; unresolved kicks use exact replay. Nonrelativistic
priming and predictors also retain the factors and check their electric/magnetic
term-scale accuracy before native replay. Relativistic EMPIC range repairs also
retain original factors. Native Metal pushes validate original factors and
reject unsupported quotients before launch; device factor recovery, full normal
relativistic accuracy and verification status have separate limits in the
[CPU Boris contract and tracker](docs/BORIS_ACCURACY_IMPLEMENTATION.md).

For finite inputs and charge snapshots, EM PIC with built-in NGP/CIC/TSC shapes
applies a uniform correction based on actual signed particle weights, background
charge and the complete product of stored cell widths. The final total differs
from that target only by final cell-rounding errors; nonzero net charge is
retained. Local stencil and accumulation errors retain their separate arithmetic
limits. Custom shapes retain their represented coefficients. See the
[charge-capture contract and measured costs](docs/CHARGE_DEPOSITION_CONSERVATION_PLAN.md).

Relativistic stepping and restart require subluminal stored velocities. Boundary
validation compares the original components exactly when rounding could hide
`|v| ≥ c`; inputs whose rounded speed ratio is already at least one remain
unsupported. Relativistic Boris and priming also check each rounded output.
When the accurately evaluated stage cannot return a supported stored velocity,
they raise `ArgumentError`. Public relativistic `step_empic!` calls restore the
pre-call particles, fields, gathers, FFT scratch and clock on an advance error;
they retain a lazy undo workspace with fixed backing storage at warmed particle
counts. Generic-precision radiation stages its velocity writes before publication.
These checks do not enlarge the velocity domain or guarantee recovery of a
near-light Lorentz factor or an entire trajectory from rounded velocities.
[Validation](docs/RELATIVISTIC_VALIDATION_PLAN.md) and
[publication, memory and compatibility contract](docs/RELATIVISTIC_OUTPUT_PUBLICATION_PLAN.md).

## Collisions and extra particle physics

- `collide_coulomb!(ps, gcoeff, dt)` — Takizuka–Abe (1977) binary Coulomb
  scattering, with the Higginson–Holod–Link (JCP 2020) correction for unequal
  macro-particle weights (relaxation rates independent of the weight
  distribution; conservation exact for equal weights, in expectation
  otherwise), an isotropic large-angle fallback when the sampled scattering
  variance exceeds unity, and the T&A triplet for odd particle counts.
  Exact identity rotations preserve original velocity bits and RNG draw order.
  Binary-scaled rates and direct velocity increments retain small physical
  kicks; updates follow the normwise standard — widened arithmetic replays
  only range loss, while near-cancelling components keep fast rounding within
  a few ulps of the pair scale.
  Finite Gaussian draws use the scaled tangent when boundary roundoff would
  overflow its intermediate value; nonfinite draws still reject the call.
  See the [arithmetic validation scope](docs/COULOMB_SMALL_ANGLE_PLAN.md).
  The [population mean](docs/COULOMB_WEIGHT_MEAN_PLAN.md) retains
  large counts and sparse weights for hardware-float populations; BigFloat
  accumulation uses local guard bits without changing global precision.
- `collide_coulomb!(species, grid, dt; coulomb_log, epsilon0, weight_to_number)`
  — cell-local self and interspecies Coulomb scattering for ordered CPU
  populations on a periodic `FourierGrid` (Float32/Float64, 1D–3D). Pairs form
  within each cell from the physical charges, masses, macro-weights and cell
  volume; unequal cross counts correct each reused particle's rate, and odd
  counts use the half-strength triplet. Reuse a `CoulombCollisionWorkspace` to
  stay allocation-free. `coulomb_normalization(units)` supplies `epsilon0` and
  `weight_to_number` for the package's normalized units. Velocities stage until
  the whole call succeeds. [User guide](docs/LOCAL_COULOMB.md) and
  [two-species example](examples/local_coulomb.jl).
- `CollisionalHybridStepper(inner, species; dt, rng, coulomb_log, epsilon0,
  weight_to_number, electron_ion=nothing, variable_intervals=false)` runs these
  collisions after the `HybridStepper` field advance and before the carried `E` is formed, with
  an owned `Xoshiro`/`MersenneTwister`. A failed step restores particles, fields,
  clock and RNG; `save_checkpoint`/`load_checkpoint!`/`archive_run` persist the
  advanced RNG. With thermal exchange disabled, zero ion-ion logarithms
  reproduce `HybridStepper` exactly. Optional `ElectronIonThermalExchange`
  supplies [reduced pressure/ion heat exchange](docs/ELECTRON_ION_THERMAL_EXCHANGE.md).
  Set `variable_intervals=true` to change positive step sizes and read the
  last source and velocity timing with `collisional_hybrid_phase(st, species)`.
  [Composition guide](docs/COLLISIONAL_HYBRID.md).
- `CollisionalElectrostaticPIC(inner, species; dt, rng, coulomb_log, epsilon0,
  weight_to_number)` — periodic ES/local-Coulomb composition with privately
  staged fields, particles and RNG. The default carries half-time velocities
  at a fixed interval. Set `split=:coulomb_verlet_coulomb` for variable
  intervals and full-time velocities. [Normalization and restart](docs/COLLISIONAL_ELECTROSTATIC.md).
- `distributed_collisional_electrostatic_pic(inner, species; dt, rng, coulomb_log,
  epsilon0, weight_to_number)` — actual-pencil fixed-step ES/local-Coulomb source
  composition, with owned-cell bins, a sole inner clock/source ledger and complete
  per-rank RNG/physical checkpoint. Uses the same zero-background/required-neutrality
  normalization above plus explicit grid DC projection. Source-reviewed only;
  [scope and deferred acceptance](docs/DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md).
- `CollisionalEMPICStepper(inner, species; dt, rng, coulomb_log, epsilon0,
  weight_to_number)` — generic EMPIC with field-first local Coulomb collisions
  and full RNG restart. The default uses fixed `dt` and `n_sub=1`.
  `collision_velocity_policy=:integer_endpoint` supports variable macro
  intervals and dividing strides at a shared collision time, with optional
  `split=:coulomb_field_coulomb`. Use `collision_velocity_policy=:full_time_endpoint`
  for common-boundary scattering with the projected CIC/TSC controller. All
  policies use mobile nonrelativistic CPU populations and consistent units. [Scope and runtime acceptance](docs/COLLISIONAL_EMPIC.md).
- `distributed_collisional_empic(inner, species; dt, rng, coulomb_log, epsilon0,
  weight_to_number)` — fixed-step actual-pencil EM/local-Coulomb source with
  admitted owned cells, unchanged drift-current/field history and complete
  per-rank RNG/physical restart. Uses zero background, required neutrality,
  explicit grid DC projection and matching positive normalization. Source-reviewed
  only; [scope and deferred acceptance](docs/DISTRIBUTED_COLLISIONAL_EMPIC.md).
- `distributed_collisional_hybrid(inner, species; dt, collision_seed, coulomb_log,
  epsilon0, weight_to_number)` — native periodic isothermal CIC or TSC hybrid with
  a global-cell ion Coulomb source, carried Ohm refresh and schema-10
  matching or changed-layout restart. [Model and pending qualification](docs/DISTRIBUTED_COLLISIONAL_HYBRID.md).
- `collide_bgk!(ps, ν, dt)` — BGK relaxation toward the set's own drifting
  Maxwellian, conserving momentum and energy exactly.
- `collide_neutral_mcc!` / `ionize_mcc!` — Monte-Carlo elastic scattering off
  a neutral Maxwellian reservoir, and electron-impact ionization with exact
  energy-threshold bookkeeping and unique newborn particle ids.
- `IonizingElectrostaticPIC` couples a finite cold neutral reservoir to periodic
  particle–field evolution. Use a bulk drift or a finite velocity distribution
  with independently depleting streams, and a constant or tabulated ionization
  cross section. Finite-mass recoil uses the selected target's center-of-mass
  threshold and momentum exchange. Opt-in product reuse ionizes the finite stock from
  previous ballistic recombination events through a homogeneous distribution,
  a periodic cell-local sample, or time-ordered ballistic residence. The optional `elastic_neutral` channel
  adds a separate prescribed or recoiling reservoir with signed energy and
  momentum exchange before ionization. [Source and restart](docs/IONIZING_ELECTROSTATIC.md).
- `electron_ion_drift_exchange!` applies homogeneous ion drag with recoil
  and heating in a finite `ElectronDriftReservoir`. It reports exact
  stored momentum and energy defects for the supplied relaxation rates.
  [Equation and scope](docs/ELECTRON_ION_DRIFT_EXCHANGE.md).
- `ElectronIonCellDrag` applies the same pair law to periodic grid cells,
  advancing local electron recoil and heating with exact source budgets and
  restart. [Spatial source](docs/ELECTRON_ION_CELL_DRAG.md).
- `raycon_annulus_heating` maps a calibrated Raycon electron absorption
  profile into the toroidal annulus pressure stages with work and restart.
  [Raycon heating](docs/RAYCON_ANNULUS_HEATING.md).
- `RadiatingEMPICStepper` applies reduced radiation drag at each due Lorentz
  kick in a relativistic periodic EMPIC collection, before the subsequent
  drift and current deposition. Fixed or variable outer steps compose with
  dividing species substeps and persistent staggered deadlines. Restart
  retains the mechanical energy and momentum ledger.
  [Coupling, phase, and scope](docs/RADIATING_EMPIC.md).
- `apply_radiation_reaction!(ps, E, B, dt; K, c)` — the dominant `γ²` term of
  the reduced Landau–Lifshitz drag, using an exponential substep with the initial
  drag rate held fixed. Float16/32/64 particles are scaled by a factor in [0, 1],
  so no stored speed increases, and stay normwise accurate across extreme finite
  light speeds, fields and coefficient–timestep products through guarded wider
  evaluation and exact-invariant completion when amplification requires it.
  Inputs must remain finite in particle precision;
  [arithmetic and accuracy record](docs/RADIATION_REACTION_PLAN.md).

## Shocks

A self-contained perpendicular collisionless-shock laboratory:

- **1D**: `PerpShock` — reflecting-wall piston shock on an SBP grid
  (non-periodic), with polytropic or Leroy-1982 electron-energy closures;
  `LeroyBoundary` + `step_leroy_shock!` run the wall-less shock-rest-frame
  variant with flux-weighted particle recycling at both ends.
  `run_perp_shock`, `run_perp_shock_rh`, `run_perp_shock_leroy` are complete
  drivers returning compression, reflected-ion fractions, and the independent
  Rankine–Hugoniot prediction (the sustained rh/leroy drivers additionally
  return the magnetic overshoot).
- **2D/3D**: `PerpShock2D` / `PerpShock3D` (mixed SBP-x × Fourier-transverse
  grids), rippled-front surface diagnostics, initial upstream
  Alfvénic-fluctuation seeding (3D, `db_turb`), and a campaign layer
  (`shock_campaign_3d`, `production_3d_case`) with bitwise
  checkpoint/restart. For `PerpShock3D`, `field_method=:cn` solves the frozen-moment
  induction equation with a checked true residual. Reuse
  `ShockCNWorkspace(sh, ps)` through `cn_workspace=`; configure `cn_rtol`,
  `cn_atol` and `cn_maxiter` for the solve. CN supports CPU Float32/Float64 with
  ordinary `Vector` particle storage. A failed solve leaves the entire caller
  state unchanged and reports `ShockCNConvergenceError`; nonfinite arithmetic
  also rejects the step. The default remains RK4. This magnetic solve retains
  the reduced induction model and explicit particle time-resolution requirements.
  See the [CN contract and measured costs](docs/SHOCK_CN_SOLVE_PLAN.md).
- **Jump conditions**: `rankine_hugoniot` / `rh_branches` solve the coplanar
  MHD Rankine–Hugoniot system with residuals of all six conservation laws
  reported; the field-aligned (`Bt = 0`) bifurcation is handled explicitly —
  inside the switch-on window the solver constructs the switch-on branch in
  closed form and selects the evolutionary solution.
- **Boundary machinery**: flux-correct open-boundary injection
  (`ShockInjector`, `flux_speed`, `inject_face_1d!`) samples inflow velocities
  from the drifting-Maxwellian flux distribution `p(v) ∝ v·f_M`.

## Diagnostics

- **Energy**: `energy_budget(ps, B, n, closure, g; de2 = 0, pe = nothing)` returns kinetic,
  magnetic, electron-internal/free-energy, and optional quadratic
  electron-inertia reservoirs. For finite Float32/64 built-in states, the
  source now completes range-sensitive totals from original reservoir
  expressions; a finite total can accompany infinite rounded components or
  differ from their rounded sum. True total overflow/nonfinite/custom/CGL
  singular behavior remains visible. [Runtime and cost acceptance](docs/HYBRID_DIAGNOSTIC_RANGE_PLAN.md#current-complete-budget-source-2026-11-02)
  is deferred. Periodic ideal massless scalar-closure
  evolution conserves the continuum total when density floors are inactive;
  the explicit integrator is checked through energy convergence. CGL has an
  additional anisotropic battery term. The reduced inertia reservoir closes
  the uniform-density fixed-ion field balance; moving-ion and dissipative energy accounting
  have further terms described in the [model balance](docs/HYBRID_ENERGY_MODEL_PLAN.md).
  For `EvolvingElectrons`, `TransportElectrons`, `ConductingElectrons` and
  `FieldAlignedConductingElectrons`, supply
  `pe = st.fields.pe` explicitly. Budgets use
  the supplied particle velocities, which are staggered in hybrid runs;
  energy-convergence comparisons need reservoirs at a common time.
  `kinetic_energy_relativistic(ps_or_species, c)` covers relativistic EMPIC runs;
  `total_momentum_relativistic(ps_or_species, c)` gives physical particle momentum.
  Collection forms retain finite CPU Float32/Float64 original sources through
  whole-population moments before final rounding.
  `resistive_dissipation` reports the Ohmic quadratic form, retaining representable
  finite Float32/Float64 results across intermediate range loss;
  `jdotE_density`, `electric_work`, and `momentum_budget` report work and momentum.
- **Velocity space**: `pressure_tensor!` + `temperatures_par_perp` (T∥/T⊥
  relative to the local field), `pressure_strain` (the −P:∇u interaction),
  `velocity_histogram`, `phase_space_histogram`.
- **Waves & turbulence**: `power_spectrum`, `mode_amplitude`.
- **Shock analysis**: shock-front tracking, `boundary_energy_flux`,
  `CrossingLogger` (per-particle crossing counts and energy gain),
  reflected-ion classification (`classify_reflected`) plus the de
  Hoffmann–Teller frame transform (`dehoffmann_teller_velocity`), and
  synthetic spacecraft (`SyntheticProbe`, four-spacecraft timing) for
  comparing runs against heliospheric data conventions.
- **Housekeeping**: particle sorting (`sort_particles!`), occupancy and
  load-balance planning (`particle_load_balance`), provenance logging.

## Ray tracing

Two geometric-optics subsystems complement the PIC solvers:

- **Hybrid-branch WKB rays** (`trace_ray`, `AnalyticRayMedium`,
  `GridRayMedium`): Hamiltonian ray tracing of the warm Hall-MHD branches
  (slow / ion-cyclotron / fast-whistler) through analytic media or snapshots
  of the simulation's own `n` and `B` fields, in the code's normalized units.
  Dispersion roots are verified against the independent HYB-006 eigenvalue
  oracle (no shared code path); dispersion-function derivatives are
  complex-step exact, with spectral medium gradients for grid media; a
  recorded dispersion residual monitors accuracy along each ray.
- **`HybridPlasmaPIC.Raycon`**: a full Julia port of the RAYCON MATLAB
  package (Tracy, Kaufman & Jaun) for RF ray tracing **with linear mode
  conversion** in tokamak plasmas — Solovev equilibrium, cold-plasma
  eigenvalue dispersion, adaptive ray integration with conversion-monitor
  events, saddle-point analysis with transmission `τ = e^{−πη²}` and
  conversion coefficient `β`, ray splitting, and WKB amplitude transport
  (focusing, Maslov caustic switching, per-species damping and power
  deposition). The user-facing interface takes a `PlasmaUnits` first argument
  and works entirely in `d_i`/`Ω_ci` units; the SI layer underneath is
  regression-pinned against the original MATLAB code, and the two layers
  upstream shipped broken or disabled (cld3x3 conversion coefficients,
  amplitude transport) are completed with corrected math. See
  `docs/superpowers/specs/2026-07-05-raycon-port-notes.md` and
  `examples/raycon_cmod.jl` (Alcator C-Mod ICRF).

## Boundaries, parallelism, and I/O

**Particle boundaries.** `apply_periodic!` (half-open `[lo, hi)` contract,
float-rounding-safe), `apply_reflecting!` (specular), `apply_absorbing!`
(removal with count); all three reject non-finite positions loudly. Field
damping toward upstream in the shock steppers is done by SAT boundary terms.

**Threads.** `deposit_scalar_threaded!` / `density_threaded!` parallelize
deposition with per-thread private grids (no atomics).

**MPI.** Real MPI (via MPI.jl) covers: Cartesian communicators matched to a
`LogicalRankLayout`, slab halo exchange for fields and ghost moments,
destination-routed particle migration (`mpi_migrate_particles!`), reduced
diagnostics, distributed per-rank checkpoint/restart, and a replicated-field
reference stepper (`mpi_init!`/`mpi_step!`) — the building blocks are tested
at 2/4/8 ranks in CI, while production-scale domain-decomposed stepping and
cluster scaling data remain future work (see the honest list below).
`benchmark/mpi_scaling.jl` is the measurement harness.
`mpi_init!`, `mpi_step!`, and `mpi_compute_moments!` also accept ordered ion
collections. Charge moments are summed across populations and ranks before the
density floor is applied; migration preserves each population separately. All
ranks must supply the same ordered charge/mass parameters and stepping settings.
Use `migrate_particles=false` with particle views; migration requires Vector
storage. `save_mpi_checkpoint` and `load_mpi_checkpoint!` accept scalar populations
and ordered collections in a shared directory. Recoverable save failures before
publication preserve the previous checkpoint. Keep the same grid/layout and
exclusive directory access during checkpoint I/O; schema 1 checkpoints remain
readable. A cleanup error after publication leaves the new checkpoint usable.
The deterministic actual-pencil solvers preserve their distinct checksummed
checkpoint schemas. Their opt-in `repartition=true` readers copy carried state
to a different physical pencil layout. Integrated rank acceptance is pending.
[ES](docs/DISTRIBUTED_ELECTROSTATIC_CHECKPOINT.md), [EM](docs/DISTRIBUTED_EMPIC_CHECKPOINT.md),
[hybrid](docs/DISTRIBUTED_HYBRID_CHECKPOINT.md), and
[vacuum Maxwell](docs/DISTRIBUTED_MAXWELL_CHECKPOINT.md).

**I/O.** The synchronous [implicit hybrid](docs/IMPLICIT_HYBRID.md#checkpoint-and-archive)
stores completed integer-time fields, particles, history and solver reports.
Checkpoint and archive use schema 1 for isothermal mode and schema 2 for
evolving pressure. Restore prepares replacements before publication.
Field-only `MaxwellVacuum` has [checkpoint/archive source support](docs/MAXWELL_VACUUM_CHECKPOINT.md)
with distinct synchronized field/clock state and deferred runtime acceptance.
`save_checkpoint` / `load_checkpoint!` restart `HybridStepper`,
`CAMCLStepper`, `Electrostatic1D`, `ElectrostaticPIC`, `EMPIC1D`, `EMPIC`, and `HallMHDState` runs bitwise-identically
for the same stepping inputs and numerical environment. Checkpoints preserve particle provenance and
timestep history, including CAM-CL's persistent magnetic copies and subcycle phase.
Evolving-electron runs also preserve stored pressure through serial and MPI
checkpoints and archives; missing or invalid saved pressure is rejected.
Scalar Hybrid/CAM-CL checkpoints require finite signed charge and positive
finite mass, including finite factors whose quotient overflows or underflows;
other legacy snapshot value policies are unchanged. Hybrid restores replace
model/shape parameters with the saved values; electrostatic destinations require
matching background density `n0`; ES collections also require the same neutrality policy and charge tolerance.
Model/shape parameters must be independent of evolving solver and particle
storage; capture and restore reject retained links to that storage. Custom
configuration uses Julia Serialization. Preflight rejects native FFT plans,
non-null raw pointers and sharing that serialization copies independently.
Independent views and shared Array/Ref parameters remain supported. Custom
serializers own their reconstruction semantics; already-detached saved graphs
cannot recover their original links. See the
[configuration contract and limits](docs/CHECKPOINT_CONFIGURATION_PLAN.md).
Hybrid, electrostatic, synchronous or opted-in scheduled `EMPIC`, and planar
scheduled `EMPIC1D` collections use
`save_checkpoint(path, st, species)` and
`load_checkpoint!(st, species, path)`, preserving population order, charge, mass
and particle data. Destination storage is retained; resizable arrays may change
length. Every destination is checked before any population changes;
the population count must match, and scalar/collection layouts stay distinct.
`archive_run(path, st, species; rng_seed=...)` captures the same collection state.
Legacy electron/ion EM checkpoints preserve both species, field/current
diagnostics, configuration and electron/ion timestep history. For mobile ions, use
`save_checkpoint(path, es, electrons, ions)` and
`load_checkpoint!(es, electrons, ions, path)`; the destination must have matching
ion mobility and independent species storage. `archive_run` accepts the same species.
Default `EMPIC` collections retain ordered populations, per-population mobility
and the common fast phase in schema 1. Explicit generic species schedules use
schema 2/policy 1, with per-species strides/completed intervals and validated
schema-1 migration only into opted-in destinations. Specialized `EMPIC1D`
collection schema 2 retains its separate tag, polarization and S1 migration.
New collection acceptance is recorded in [collection persistence and pending verification](docs/EMPIC_SPECIES_IMPLEMENTATION.md).
Hall-MHD uses `save_checkpoint(path, hall)`, `load_checkpoint!(hall, path)`, and
`archive_run(path, hall; rng_seed=...)`. It preserves the model, fluid and derived
fields, retained hyperresistive stage values, and clock without particle arguments.
The bounded slab gyrokinetic source saves full gyrocentre invariants/provenance,
fields, quadrature, fixed policies and synchronous phase with
`save_checkpoint(path, simulation, species)` and restores through
`load_checkpoint!`. `archive_run(...; rng_seed=...)` uses the checksummed run
container; `load_archive!(simulation, species, path)` validates and restores it.
Species may be omitted for the bound populations. The guide records the
[complete payload and pending continuation checks](docs/SLAB_GYROKINETIC.md#diagnostics-and-restart).
The electromagnetic policy also retains the canonical parallel velocities,
vector potential and endpoint energy and current diagnostics in schema 8.
`OpenHallHybrid` has a separate complete physical/source/RNG payload, including
last and cumulative face exchanges and optional Robin or prescribed heat work. Use the same explicit species forms
of `save_checkpoint`, `load_checkpoint!`, `archive_run` and `load_archive!`.
Continuation uses the full saved RNG rather than provenance seed metadata.
Exact-revision acceptance remains pending; [restore contract](docs/OPEN_HALL_HYBRID_CHECKPOINT.md).
`save_run`/`load_run`/`archive_run`
add schema versioning, SHA-256 checksums, and full reproducibility metadata
(git commit, Julia version, project/manifest hashes, RNG seed, hardware).
Serial checkpoints, archives and `async_save` publish a completed file by atomic
rename; failures before publication retain the previous file. Existing rwx modes
are retained and new files use 0600. Symlinks retain their link and update the
referent; other hardlinks keep the old contents. Directory write access and no
concurrent directory mutation are required. This provides no crash-durability
guarantee. [Publication contract](docs/SERIAL_PUBLICATION_PLAN.md).
Field dumps use a self-describing binary format with zero heavy dependencies;
HDF5 output activates as a package extension when HDF5.jl is loaded, and
distributed FFTs (PencilFFTs.jl) as another for fully periodic 3D domains.
`distributed_fft_plan` is collective: all communicator ranks must provide equal
grid sizes, transforms and precision. Select `real_type=Float32` for single
precision or retain the default `Float64`. It checks configuration agreement, rejects empty
pencil partitions, and reports recoverable local validation or planning failures
on every rank. Transform storage and transposes remain owned by PencilFFTs.
[Collective contract](docs/DISTRIBUTED_FFT_COLLECTIVE_PLAN.md) and
[precision verification](docs/DISTRIBUTED_FFT_PRECISION_PLAN.md).
`distributed_fft_roundtrip_error` supports both in-place and out-of-place plans
and returns the maximum absolute roundtrip error across the communicator. It
allocates a snapshot of the input; in-place plans reuse that input as output.
[Diagnostic contract](docs/DISTRIBUTED_FFT_DIAGNOSTIC_PLAN.md).
`distributed_fourier_grid(n, L; comm)` collectively builds a periodic 3D Fourier
workspace whose Float32/Float64 precision follows the domain lengths, and
`distributed_field(grid)` allocates a rank-owned real field on its pencil.
`deriv!(out, field, grid, axis)` and `deriv(field, grid, axis)` differentiate
without gathering the global field; input and output may alias, and local
validation failures are reported on every rank before any output is written.
[Derivative contract](docs/DISTRIBUTED_DERIVATIVE_PLAN.md).
The same grid supports `gradient!`, `divergence!`, `curl!`, `laplacian!`,
`project_divfree!`, `exp_filter!` and `dealias_two_thirds!`, with vector fields
as three-tuples of rank-owned fields and the serial alias rules (curl outputs
distinct from inputs; vector outputs and projection components pairwise
distinct). All outputs are published together after the last collective check.
Infinite exponential-filter strength keeps the DC mean and removes every nonzero
mode for all accepted positive powers. Operands must not alias the grid's private
work arrays or read-only metadata; detectable overlap is rejected collectively.
[Operator plan](docs/DISTRIBUTED_OPERATOR_IMPLEMENTATION_PLAN.md) and
[metadata admission checks](docs/DISTRIBUTED_METADATA_ADMISSION_REPAIR.md).
The shared range guard also protects growth inside the unnormalized inverse
before its final normalization; an independent finite-output convolution case
is covered by the [inverse-range regression](docs/DISTRIBUTED_INVERSE_HEADROOM_REPAIR.md).
The optional extension also source-implements a [static periodic Poisson field](docs/DISTRIBUTED_POISSON_FIELD.md),
using the canonical serial mode owner with exact represented charge admission and
an explicit compensator policy. The [distributed electrostatic collection](docs/DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md)
now composes it with actual-pencil particle ownership, complete remote CIC or TSC
stencils, direct migration and the shared leapfrog mover. It requires explicit
`grid_dc=:project` and reports physical and represented-grid charge ledgers
separately. [ES checkpoint and repartition](docs/DISTRIBUTED_ELECTROSTATIC_CHECKPOINT.md)
retains particles, fields and variable-step phase with detached all-rank restore;
restart acceptance remains open. A separate [distributed EM core](docs/DISTRIBUTED_EMPIC_IMPLEMENTATION.md)
now composes all-mobile CIC or TSC coupling with optional relativistic Boris, corrected midpoint
current and carried magnetic/velocity phase with staged all-rank publication.
[EM checkpoint and repartition](docs/DISTRIBUTED_EMPIC_CHECKPOINT.md)
retains particles, all eleven fields and phase verbatim; runtime/restart acceptance,
broader EM models and scaling remain open. The [actual-pencil hybrid](docs/DISTRIBUTED_HYBRID_IMPLEMENTATION.md)
now adds positive-ion collections, frozen-midpoint RK4 magnetic subcycles,
canonical endpoint prediction and global energy/charge/momentum diagnostics.
Scalar pressure, constant isotropic conduction and Ohmic induction and heating
share all four Hall stages in the supported closures. The model requires
strict density coverage and zero hyperresistivity and inertia. Differentiated
original-product Ohm range events reject explicitly. Its
[checkpoint and repartition](docs/DISTRIBUTED_HYBRID_CHECKPOINT.md)
retains all eighteen carried fields and actual particle/clock phase without
rebuilding predictor moments or E. Broader hybrid closures,
backends and runtime acceptance remain open; current remote checks are recorded
in the [audit tracker](docs/DEEP_DEBUG_TRACKER.md#current-progress).

GPU backend storage is exposed through `particle_storage_backend`. Metal
provides particle gather, deposit and push kernels and a resident Float32
electrostatic solver that couples them to a device-native periodic Gauss scan.
The resident Yee solvers advance both transverse polarizations in vacuum or
with signed nonrelativistic particles. The charged solver also evolves the full
longitudinal electric field through the deposited trajectory current. The
resident isothermal hybrid uses a private Metal FFT for periodic Hall fields.
Apple GPU qualification remains open. [Metal electrostatics](docs/METAL_ELECTROSTATIC.md) · [Metal Yee EM](docs/METAL_YEE_ELECTROMAGNETIC.md) · [Metal vacuum Maxwell](docs/METAL_MAXWELL_VACUUM.md) · [Metal hybrid](docs/METAL_HYBRID.md).
CUDA has a single-device
D1/3V Float64 CIC isothermal hybrid lifecycle with resident fields and particles.
The CUDA electrostatic lifecycle advances signed CIC or TSC populations with resident
cuFFT solves, synchronized velocity Verlet and restart. The periodic CUDA Yee
solver advances both electromagnetic polarizations with charge-compatible
trajectory current and synchronized Boris kicks. NVIDIA execution and resource
qualification remain open. [CUDA hybrid](docs/CUDA_HYBRID.md) ·
[CUDA electrostatics](docs/CUDA_ELECTROSTATIC.md) ·
[CUDA electromagnetics](docs/CUDA_YEE_ELECTROMAGNETIC.md).
`backend_memory_status` returns independent telemetry counters as nonnegative
integers fitting `Int`, or `nothing` when unavailable. Every `BackendMemoryStatus`
constructor enforces that counter contract; [validation details](docs/BACKEND_MEMORY_CONSTRUCTOR_PLAN.md).

## Verification

The suite is oracle-driven: analytic dispersion relations, an independent
two-fluid eigenvalue solver, conservation laws, convergence orders, and
external reference comparisons. CI runs `Pkg.test()` on Julia 1.12 and the latest
stable Julia release. The [audit tracker](docs/DEEP_DEBUG_TRACKER.md) records tested
revisions, version-specific results, and outstanding coverage. The
[implementation plan](docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md) tracks
missing end-to-end capabilities, owners, dependencies and acceptance gates.
The [parallel implementation workflow](docs/IMPLEMENTATION_WORKFLOW.md) records
current workers, file ownership, dependencies and implementation/review/CI stages.
The [documentation map](docs/DOCUMENTATION_MAP.md) distinguishes user guides,
active trackers and revision-scoped implementation records.
The expanded simulator goal remains incomplete; current solver support and
standalone building blocks are distinguished in that plan. Fixes and their
regression oracles are described in `CHANGELOG.md`.

| area | oracles (selection) |
|---|---|
| spectral operators | derivative exactness, `∇·(∇×A) = 0`, projection idempotence, integration by parts, Nyquist conventions, zero steady-state allocations |
| particles & coupling | Boris gyration/E×B/2nd-order convergence, shape-function partition of unity, deposit↔gather adjointness, quiet-start current-noise spectrum |
| hybrid dispersion | ion-acoustic ω = k·c_s (0.05%), Alfvén/whistler/ion-cyclotron (~1–2%), oblique magnetosonic speeds, all against the independent two-fluid eigenvalue oracle |
| integrators | energy convergence, subcycling invariance (NB = 1..8), 2D corner-mode and CAM-CL stability at `recommended_dt` |
| Hall-MHD | Ohm/RHS oracles, mass conservation, warm-electron ion-acoustic dispersion ω = k√(Ti+Te) |
| ES/EM PIC | Langmuir & two-stream, spectral Poisson in 2D/3D, charge-conservation residual at roundoff, EMPIC ↔ EMPIC1D equivalence, relativistic beam energetics |
| collisions | conservation (exact / in-expectation), weight-independent relaxation rates, monotonicity in collisionality, odd-N handling; composed hybrid steps equal the component sequence bitwise, roll back completely and restart bitwise |
| shocks | Rankine–Hugoniot residuals < 1e-10 incl. the switch-on branch, Leroy 1982 reflected-ion fraction and overshoot, published Preisser 2020 reference summary (DOI 10.5281/zenodo.3697360), 1D ≡ 3D cross-checks |
| budgets & boundaries | energy convergence and fixed-ion inertia balance, boundary seam/edge contracts, bitwise checkpoint/restart |
| ray tracing | WKB dispersion roots vs the two-fluid oracle (~1e-11), stratified-medium invariants; Raycon pinned layer-by-layer against MATLAB reference data, amplitude transport vs symplectic tangent-map oracles |

The `validation/` suite includes analytic benchmarks, published reference
comparisons and instability/control checks. Its [case catalog](validation/README.md)
describes the actual comparison in each case:

```bash
julia --project=validation validation/run_validation.jl --quick   # or --all
```

The [three TPS paper benchmarks](benchmark/tps_papers/README.md) compare generated data with supplied research archives. The default command generates specular poles, a trapped-electron equilibrium, and frozen ion-acoustic poles and field histories. Run `python3 benchmark/tps_papers/reproduce.py --help` to select extended surface, open-mode or onset studies; the run receipt covers only the selected calculations and checks.

The optional [NHDS dispersion](validation/27_nhds_dispersion_comparison/README.md)
and [Hybrid-VPIC shock](validation/28_hybridvpic_perp_shock/README.md) cases build
pinned external source revisions with explicitly installed toolchains. They
verify source, input, tool and output identities before using cached results,
retain failed build attempts, and copy a provenance manifest into their artifacts.
The [reference implementation tracker](docs/EXTERNAL_REFERENCE_PROVENANCE_PLAN.md)
records acceptance evidence and remaining production-dispersion/profile work.

[Production wave-history validation](validation/34_production_parallel_dispersion/README.md)
measures signed frequency and growth/damping from evolved cold parallel hybrid
and Hall-MHD modes. It retains raw histories, residuals, half-window sensitivity,
independent grid/time/particle refinements and source/environment hashes.
Conditional fit errors do not establish statistical confidence for correlated
PIC noise. [Case 35](validation/35_production_oblique_hall/README.md) adds oblique
Hall-MHD histories within its documented fluid scope. Broader thermal, kinetic,
EM and comparative campaigns remain in the
[production dispersion plan](docs/PRODUCTION_DISPERSION_PLAN.md).

### Honest limits (not claimed)

- **Complete GPU-resident coupled stepping and multi-GPU scaling.** Metal
  uniform-field particle pushing has passed actual-device checks on supported
  Julia versions; that does not establish full GPU solver support. See the
  [implementation and evidence](docs/METAL_UNIFORM_PUSH_PLAN.md).
- **MPI cluster scaling data**: CI exercises the documented building blocks at
  2/4/8 ranks; multi-node scaling requires a separate measured campaign.
- **Full-profile replay** of the Preisser 2020 dataset (the compact scalar
  summary with checksums is bundled; the full HDF5 requires downloading the
  upstream data).
- Full nonperiodic EM-PIC coupling (`EMPIC` and `EMPIC1D` use periodic geometry).
  The separate [bounded Maxwell vacuum solver](docs/BOUNDED_MAXWELL_IMPLEMENTATION.md)
  supplies conducting cavities and mixed periodic/conducting fields.
  [Event-free closed 1D cloud coupling](docs/BOUNDED_PARTICLE_COUPLING_PLAN.md),
  [bounded longitudinal reflection](docs/YEE_IMPACT_LONGITUDINAL.md) and
  [one isolated passive capture](docs/YEE_ABSORBING_LONGITUDINAL.md) have source
  implementations with diagnostics and distinct restart. Capture uses a separate
  carry across the force jump; it is not a general material/sheath law.
  GitHub numerical/JET/CI and resource acceptance remain open; the
  [audit tracker](docs/DEEP_DEBUG_TRACKER.md#current-progress) records current runs
  and failed checks. The opt-in repeated reflection path needs runtime qualification.
  Multiple captures, transverse wall events and backend integration remain open.
  A separate [graded scalar-conductivity field layer](docs/YEE_CONDUCTIVE_LAYER.md)
  supplies staged loss/work/defect ledgers and restart. A [charged 1D3V layer](docs/YEE_TRANSVERSE_CONDUCTIVE_PIC.md)
  applies graded transverse attenuation around the coupled step. The
  [directional ADE PML](docs/YEE_PML.md) supplies causal memories, signed exchange
  and full restart source. Measured reflection/stability, runtime acceptance,
  general CPML tuning and coupled PIC sinks remain open.
- Specialized `EMPIC1D` arbitrary-species collections have a planar CPU source
  implementation with dividing per-species kick schedules, every-fast drift/current
  and independent phase histories. Schema 2 includes explicit S1 migration.
  Exact-revision GitHub and resource acceptance remain pending in the
  [S1/S2 tracker](docs/EMPIC1D_SPECIES_IMPLEMENTATION_PLAN.md). Generic D1–3
  collections now share that schedule owner through explicit `species_stride`,
  retaining all vector kernels and default synchronous behavior; [source contract](docs/EMPIC_SPECIES_IMPLEMENTATION.md).
  Persistent nondividing schedules and sampled-state adaptive limits now have
  a separate source implementation and complete schema3/policy2 restart.
  [Contract and pending acceptance](docs/EMPIC_SPECIES_IMPLEMENTATION.md#persistent-nondividing-species-schedules).
  The projected Euler–Heun controller owns full-time periodic CIC/TSC
  states. The staged `PlanarNGPEMPICStepper` adds synchronous D1 NGP events,
  exact charge-jump work, optional dividing or nondividing nominal deadlines
  with future-only cadence updates, and raw/archive replay. Broader source and backend intersections,
  independent accuracy and resource qualification remain open. [Controller scope](docs/EMPIC_COUPLED_ERROR_CONTROL.md).
- Collision/field composition covers fixed-step, first-order `HybridStepper`
  runs with ideal isothermal/evolving scalar electrons, S1/S2 transport or S3b
  original-quotient isotropic or field-aligned scalar conduction on the CPU
  (stored-pressure extensions are CI-pending).
  [Generic electrostatic](docs/COLLISIONAL_ELECTROSTATIC.md) and
  [electromagnetic PIC composition](docs/COLLISIONAL_EMPIC.md) are also
  source-implemented in bounded fixed-step nonrelativistic scopes; acceptance
  is deferred. Separate actual-pencil [collisional ES](docs/DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md)
  and [collisional EM sources](docs/DISTRIBUTED_COLLISIONAL_EMPIC.md) now add
  admitted owned cells, staged stock RNGs or [global-cell streams](docs/DISTRIBUTED_COLLISION_GLOBAL_STREAM.md),
  and full restart. Seeded checkpoints can restore onto a different pencil
  layout. Actual-rank, statistical and continuation
  acceptance is open. Serial electrostatic PIC also has an opt-in variable-step
  Coulomb–Verlet split. Broader source orders, Coulomb-consistent electron-ion
  drag and finite electron inertia,
  anisotropic-pressure/inertial composition, other models and sources, broader
  MPI families and device kernels
  are separate open stages ([CAP-010](docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md)).
- The [normalization repair](docs/NORMALIZATION_RANGE_PLAN.md)
  does not establish range correctness of every compound RayCon expression.
  The shared BigFloat exact-conversion repair has passed its
  [local acceptance and exact-revision CI checks](docs/EXACT_BIGFLOAT_CONVERSION_PLAN.md).
  IEEE cold-path conversion has a separate [stored-bit contract](docs/EXACT_IEEE_CONVERSION.md).

## Running the tests

The [GitHub Actions workflow](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/workflows/HybridPlasmaPIC-CI.yml) runs the package suite on the minimum supported and latest stable Julia,
formatting, and MPI checks at 2/4/8 ranks. Push a change or use **Run workflow**
to run these checks without using the development machine. Device-specific tests
require a remote runner with the corresponding GPU. Local commands remain available:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

Focused real-MPI checks and the scaling harness:

```bash
julia --project=. test/test_mpi.jl
julia --project=. -e 'import MPI; run(`$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=. test/test_mpi_multirank.jl`)'
julia --project=. -e 'import MPI; run(`$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=. benchmark/mpi_scaling.jl --reps 3`)'
```

## Examples

Run the examples from the repository environment:

```bash
julia --project=. examples/ion_acoustic.jl   # hybrid run; measures ω against k·c_s (0.05%)
julia --project=. examples/two_ion_hybrid.jl # proton/alpha run against a uniform-field analytic orbit
julia --project=. examples/ray_tracing.jl    # WKB fast-wave ray through a density wave
julia --project=. examples/raycon_cmod.jl    # RAYCON: C-Mod ICRF ray + mode conversion + power deposition
```

## Package layout

```
src/
  boundaries/             particle boundaries, flux-correct injection reservoir
  coupling/               NGP/CIC/TSC shapes, deposition, gather, moments
  diagnostics/            budgets, spectra, phase space, shock & spacecraft diagnostics, WKB rays
  electrons/              closures, generalized Ohm's law, pressure evolution
  fields/                 HybridFields state container
  initial_conditions/     Rankine–Hugoniot, shocks, ramps, KdV
  integrators/            HybridStepper, CAM-CL, recommended_dt, CN whistler demo
  io/                     checkpoint/restart, metadata, field dumps
  meshes/                 Cartesian, local FD, toroidal curvilinear, and AMR mesh utilities
  models/                 hybrid PIC, Hall-MHD, electrostatic/electromagnetic PIC, gyrokinetics
  parallel/               rank layouts, MPI, threads, GPU/extension hooks
  particles/              ParticleSet{D}, loaders, Boris push, collisions, sorting
  raycon/                 RAYCON port (tokamak RF mode conversion)
  utils/                  argument-validation helpers
  verification/           analytic oracles, shock/instability campaigns, PlasmaUnits
```

Reusable Fourier, filtering, projection, and mixed SBP/Fourier operators live
in [`SpectralOperators.jl`](https://github.com/jake-w-liu/SpectralOperators.jl)
and are re-exported here.

## References

- A.P. Matthews, *Current advance method and cyclic leapfrog for 2D multispecies
  hybrid plasma simulations*, J. Comput. Phys. **112**, 102 (1994).
- T. Takizuka & H. Abe, *A binary collision model for plasma simulation with a
  particle code*, J. Comput. Phys. **25**, 205 (1977).
- D.P. Higginson, I. Holod & A. Link, *A corrected method for Coulomb scattering
  in arbitrarily weighted particle-in-cell plasma simulations*, J. Comput.
  Phys. **413**, 109450 (2020).
- M.M. Leroy et al., *The structure of perpendicular bow shocks*, J. Geophys.
  Res. **87**, 5081 (1982).
- E.R. Tracy, A.N. Kaufman & A. Jaun, Phys. Lett. A **290**, 309 (2001);
  A. Jaun, E.R. Tracy & A.N. Kaufman, Plasma Phys. Control. Fusion **49**, 43
  (2007); E.R. Tracy, A.N. Kaufman & A. Jaun, Phys. Plasmas **14**, 082102
  (2007) — the RAYCON mode-conversion papers.
- L. Preisser et al. 2020 dataset, Zenodo, DOI
  [10.5281/zenodo.3697360](https://doi.org/10.5281/zenodo.3697360) (CC-BY-4.0).
