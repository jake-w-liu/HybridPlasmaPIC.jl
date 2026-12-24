# Electron–ion thermal moment exchange

`ElectronIonThermalExchange` adds two-way heat exchange between the stored
scalar electron pressure and ion thermal motion inside
[`CollisionalHybridStepper`](COLLISIONAL_HYBRID.md):

```julia
exchange = ElectronIonThermalExchange(
    electron_mass = me_over_mref,
    coulomb_log = [log_ei_species1, log_ei_species2],  # or one scalar for all species
)
stepper = CollisionalHybridStepper(
    inner, ions;
    dt, rng, coulomb_log = ion_ion_logs,
    epsilon0, weight_to_number,
    electron_ion = exchange,
)
init!(stepper, ions)
step!(stepper, ions, dt)
receipt = electron_ion_exchange_diagnostics(stepper, ions)
```

`electron_mass` is in the ions' normalized mass units; logarithms are finite
and nonnegative. Both bind to the grid precision at construction (a nonzero
logarithm may not round to zero) and are fixed afterwards. `log_bits` (keyword,
default `precision(T)+16`, at most 4096) sets the precision of the entropy
check.

This is a Maxwellian thermal-moment model. It adds no kinetic electrons, drift
friction, electron recoil or electron momentum reservoir (see
[electron–ion drag](ELECTRON_ION_CELL_DRAG.md) for drift exchange). Resistivity,
hyperresistivity and conduction keep their own coefficients and heating.

## Heat exchange that belongs to the resistivity

The same collisions cause the resistive friction and the heat exchange, so a
resistive model already fixes the rate of this exchange. Use it with

```julia
exchange = ElectronIonThermalExchange(coulomb_log = :resistivity)
```

The electrons pull on an ion of species `s` with the force `-κ q_s² (u_s - u_e)`,
where `κ = η n_e²/Σ q_s² n_s` ([Ohmic transport](EVOLVING_ELECTRONS.md)). Light
electrons that slow a species down at the rate `ν_s = κ q_s²/m_s` give it heat at
twice this rate:

```text
dT_s/dt = 2 ν_s (T_e - T_s),     dU_s/dt = 3 κ q_s² (n_s/m_s) (T_e - T_s)
```

The electrons lose this heat. This law needs a positive `η`, and it takes neither an
electron mass nor a logarithm. Its coefficients are exact rational numbers. With a
[Coulomb resistivity](EVOLVING_ELECTRONS.md#coulomb-resistivity) `κ = η₁ n_e/T_e^{3/2}` uses the
temperature before the exchange, and its root is rounded once. All ion
species take part. The sections below describe the split, the overlap network and the
receipts, which are the same for both laws.

## Supported configurations

- Periodic Cartesian CPU grids, Float32/Float64, 1–3D, three velocity
  components, positive ions in standard `Vector` storage, NGP/CIC/TSC/PCS shapes.
- Electron closures with stored scalar pressure that `CollisionalHybridStepper`
  admits: `EvolvingElectrons`, `TransportElectrons`, `ConductingElectrons`,
  `FieldAlignedConductingElectrons`, `FluxLimitedConductingElectrons`,
  `FieldAlignedFluxLimitedConductingElectrons` and
  `FieldAlignedSpitzerConductingElectrons`. Flux-limited closures must use the
  same `electron_mass` as the exchange.
- Grid `gamma == T(5/3)`, `de2 == 0`, and deposited electron density at least
  `nfloor`. Initialize the stored pressure before `init!`.
- Fixed steps, or `variable_intervals=true` with the default
  `split=:field_then_coulomb`. The two-sided `split=:coulomb_field_coulomb`
  rejects `electron_ion`.

Not supported: isothermal or CGL electrons, implicit stepping, non-Cartesian or
open boundaries, distributed or device storage.

One step advances the field/pressure subsystem, applies ion–ion collisions,
applies this thermal source, then recomputes moments, pressure force, carried
`E` and predictor. Pressure ends at the new integer time while ion velocities
stay at the half time, so this is a first-order Lie split, not an
energy-conserving integrator for the full system.

## Reservoirs, rate and target (NGP)

NGP uses the canonical nearest-node bins (thermal policy 1). At one node, with
`W_s` the summed ion weight of species `s`, `V` the cell volume and `u_s` the
weighted mean velocity:

```text
Ui_s = (m_s/2) sum w |v-u_s|²     C_s = 3 W_s/2
Ne   = ne V                       Ce  = Ne/(gamma-1)
Ue   = pe V/(gamma-1)             theta_a = U_a/C_a
```

`theta` is `k_B T` in normalized energy units. Use `coulomb_normalization` for
`epsilon0` and `weight_to_number = A`. The rate uses the real ion density
`A W_s/V`, with `qe = -1`:

```text
nu_es = 8 sqrt(2π) A (W_s/V) (qe qs)² log_es /
        [3 (4π epsilon0)² me ms (theta_e/me + theta_s/ms)^(3/2)]
```

This is the weak-coupling, nondegenerate, nonrelativistic Maxwellian rate
([Benedict et al., PRE 86, 046406, eqs. 1–2](https://link.aps.org/accepted/10.1103/PhysRevE.86.046406)),
not a dense-plasma or non-Maxwellian model. Rates are frozen from the incoming
reservoirs. With `lambda_s = h Ce nu_es/C_s`, the coefficient
`beta_s = lambda_s/(1+lambda_s)` is enclosed with rational bounds and the
midpoint is used (relative error at most `4*2^-precision(T)`; an unresolved
enclosure rejects the step). The backward-Euler target is

```text
alpha_s  = C_s beta_s
theta_e* = (Ce theta_e + sum alpha_s theta_s)/(Ce + sum alpha_s)
theta_s* = (1-beta_s) theta_s + beta_s theta_e*
```

which conserves reservoir energy and does not decrease Maxwellian moment
entropy: the gain is at least
`sum alpha_s (1-beta_s) (theta_s - theta_e*)² / (theta_e* theta_s*)`.

## Thermal overlap network

CIC, TSC and PCS use thermal policy 2. Ion thermal frames are periodic floor cells
with `W_f = sum w`, `C_f = 3W_f/2` and one temperature per species and frame.
The stored shape factors give the incidence `H_fj = sum_(p in f) w_p S_pj`.
On short axes, multiple stencil terms can reach the same node. Their
contributions add to a single frame–node edge before the thermal solve.
The source keeps the actual stored weights and reports the defects
`F_f = sum_j H_fj - W_f` and `D_j = ne_j V - sum_f q_f H_fj`, which satisfy
`sum_j ne_j V - sum_f q_f W_f = sum_j D_j + sum_f q_f F_f`.

Each frame–node edge uses the rate above with ion density `A H_fj/V` and
conductance `G_fj = Ce_j nu_fj`:

```text
dUe_j/dt = sum_f G_fj (theta_f - theta_ej)
dUi_f/dt = sum_j G_fj (theta_ej - theta_f)
```

Edges run in fixed `(species, frame, node)` order, each applying the pair form
of the target map above with the current staged temperatures and frozen beta.
After each edge the frame's actual kinetic change is paid at that node's
electron pressure. This is a fixed-order first-order split, not a global
backward-Euler solve or a symmetric integrator.

## Publication and rejection

Collisions with light electrons act on the thermal motion of each ion by drag and
diffusion. With the mean velocity `u` of the ions of a cell and normal random
numbers `xi`, an ion gets the velocity

```text
v' = u + sqrt(1-beta_s) (v - u) + sqrt(beta_s theta_e*/ms) xi
```

This is the solution of `df/dt = nu d/dv·((v - u) f + (theta_e/ms) df/dv)` with
`beta_s` in place of `1 - exp(-2 nu h)`. Besides the energy, it also brings the
distribution of the ions towards a Maxwellian. A common scale and shift of the
new velocities then give the exact target energy and keep the exact mean
velocity, so the random numbers change neither energy nor momentum. Ions that
receive heat need at least two positive-weight markers in the cell. Ions with
`beta_s = 0` keep their velocities and draw no random numbers.

Each velocity component is rounded once. Electron pressure pays the actual ion
kinetic change, and the remaining energy defect is bounded and recorded.

The gain of entropy is of second order in the temperature differences, but the
rounding of the stored numbers is not. Close to equilibrium, rounding can
therefore lower the entropy of a pair by a relative amount near `eps(T)`. The
receipt encloses the actual change `dS`, which may be negative. A step is
refused unless the enclosure agrees with the proven bound
`dS >= sum C (1 - theta*/theta')`, where `theta*` is the exact target and
`theta'` the stored temperature. This bound is zero without rounding.

Entirely cold components are left unchanged; a mixed component with a singular
cold electron–ion pair rejects. On any failure the wrapper restores fields,
pressure, force, particles, clock, report and RNG.

## Diagnostics

`electron_ion_exchange_diagnostics(stepper, ions)` rechecks the last receipt
against the stored particles and pressure (no RNG draws) and returns a
detached copy, or `nothing` right after `init!`. It covers the last source
split only, not whole-run conservation. It includes the coefficient enclosure,
target, actual reservoirs, momentum/energy defects and bounds, and the
entropy enclosure. NGP reports per-node `cells`. CIC/TSC/PCS reports add
`initial_frames`, `incidence`, ordered `edges` (with `beta = (lower, selected,
upper)`, `cold`, `target`, `electron_target`), `density`, `initial_pressure`,
`frame_partition` and `charge_defect`.

## Restart

NGP exchange uses collisional checkpoint schema 2; CIC/TSC/PCS use schema 3. A rate
that follows the resistivity saves `resistivity` in place of the mass and logarithms. Both
store the fixed configuration, the source receipt and clock, the full fields,
pressure, force, particles, timestep and the advanced RNG state; restore does
not replay the exchange. With `variable_intervals=true` the variable schema 5
wraps the inner schema 2 or 3. `electron_ion=nothing` keeps schema 1. Policies
and shapes cannot be swapped on restart. All-zero logarithms keep the schema
but skip the thermal work. `dt = 0` is a no-op, and `init!` resets the report
and clock while keeping the RNG stream.

Tests: `test/electrons/thermal_exchange.jl` compares the steps of all shapes,
including unequal intervals, with an independent solution.
[Case 47](../validation/47_collisional_relaxation/README.md#results) compares the relaxation of
protons, He++ and electrons with the Landau equation.
