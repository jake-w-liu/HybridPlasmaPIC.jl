# Rank-owned kinetic-ion hybrid

```julia
distributed_hybrid(g, species, physics; shape=CIC(), antenna=nothing,
                   electron_conductivity_axes=nothing,
                   electron_conductivity_tensor=nothing)
```

advances periodic 3D kinetic ions with a quasineutral Hall field on
PencilFFTs physical pencils (CPU, Float32 or Float64). Every rank owns its
pencil of fields and the ions in it; no global field or population is
replicated. The electron closure can be isothermal, adiabatic, conducting,
Ohmic transport or gyrotropic (CGL). The model reuses the serial ion
prime/Boris mover, Ohm's-law rows, Faraday sign and RK4 update, but it does
not wrap a serial `HybridStepper`.

Related guides:

- [Checkpoint and repartitioned restart](DISTRIBUTED_HYBRID_CHECKPOINT.md)
- [Prescribed or reservoir antenna](DISTRIBUTED_HYBRID_ANTENNA.md)
- [Ion–ion Coulomb collisions](DISTRIBUTED_COLLISIONAL_HYBRID.md), which wrap
  any closure, shape and antenna this model admits
- [Distributed Fourier grid and operators](DISTRIBUTED_FOURIER_OPERATORS.md)

`test/mpi/pencil_hybrid.jl` compares runs of all seven closures on 4 ranks with
the serial model, with each shape and kind of antenna. It also checks the
direction and the limit of the heat flux and the energy budgets.
`test/mpi/pencil_hybrid_state.jl` tests what the model refuses, its restart and
its transfer.

## Construction and state

Load MPI, PencilArrays and PencilFFTs with HybridPlasmaPIC, build a
`distributed_fourier_grid`, then call `distributed_hybrid` on every rank.
The closure comes from the `HybridModel`:

| Closure | Electron pressure | `η` |
| --- | --- | --- |
| `IsothermalElectrons(Te)` | `pe = Te*n` | 0 |
| `EvolvingElectrons{T}(γ)` | stored, adiabatic | 0 |
| `TransportElectrons{T}(γ)` | stored, adiabatic plus Joule heat | ≥ 0 |
| `ConductingElectrons{T}(γ; κ)` | stored, plus isotropic conduction | ≥ 0 |
| `FieldAlignedConductingElectrons{T}(γ; κ_parallel, κ_perpendicular)` | stored, plus field-aligned conduction | ≥ 0 |
| `FieldAlignedFluxLimitedConductingElectrons{T}(γ; κ_parallel, κ_perpendicular, electron_mass, alpha)` | stored, plus harmonic flux-limited conduction | ≥ 0 |
| `EvolvingCGLElectrons{T}(minimum_B)` | stored `p⊥` and `p∥` | 0 |

All closures require `ηH = de2 = 0`. `Te` and `κ` are finite and nonnegative,
`γ > 1`, `minimum_B` and `nfloor` are finite and positive, and all are
converted to grid precision; a nonzero coefficient that rounds to zero is
rejected.

Every rank passes the same nonempty ordered `Vector` of species with the same
q/m, even if a rank holds no particles of a species. Populations are mobile,
nonrelativistic, Vector-backed, with positive finite q/m, finite x/v and
nonnegative finite weights. `shape` is `CIC()` (linear), `TSC()`
(quadratic) or `PCS()` (cubic) on every rank and governs both the force/magnetic gathers and the
moment deposits. Any deposited density below `nfloor` rejects the step.

`model.fields` holds `B, E, n, ui, pe, J, gradp, ninv` as owned real pencils.
Transport models, and conducting models with `η > 0`, add the ideal field
`E_force`. CGL models use `pe` for `p⊥`, add `cgl_dp` for `p∥` and `pforce`
for the pressure-tensor force.

To initialize: seed `B` (and `pe`, or both CGL pressures) through
`PencilArrays.global_view`, then call `init!(model, species)` with full-time
velocities. `init!` wraps and migrates particles, deposits moments and forms
the Ohm fields. Initial `B` should be solenoidal; nothing projects it.

Particles belong to the rank that owns the wrapped lower-cell node. Electric
and magnetic gathers share one remote-node request. The endpoint predictor
gathers on the new owners, including when an ion crosses several pencils.
The stencil can extend one cell above the owned range for CIC, or one below
and two above for TSC and PCS. On a thin axis this can cover every cell.
Migration preserves IDs and tags. Particle arrays may be replaced, so do
not hold references to old leaves.

The opening rank deposits the midpoint moments. It combines charge and
momentum by node before sending them to their owners. The dense temporary
block spans at most the owned length plus three cells per axis for CIC,
or five for TSC and PCS. These bounds allow one cell of drift in either
direction beyond the stencil. The interior of this block also receives
the other ranks' contributions. Each additional node hit outside the
block gets a separate sum. Long flights can still require communication
with any rank.

Gather maps store slots for the local pencil and its halo. The rank marks
the occupied coordinates there, leaving gaps out of its requests. A
moment deposit computes the slot directly from the start of the local
block and the periodic extent. The [long-drift comparison](../benchmark/measurements/pencil_owned_2026_12_27/README.md)
measures the effect of migrating before the predictor. The [local storage
comparison](../benchmark/measurements/pencil_local_2026_12_27/README.md)
measures the coordinate maps and the cost of the full step.

Ready operations check the cached species order, q/m and local counts.
Replacing particles or editing fields between operations without calling
`init!` is unsupported and is not always detected.

All calls are collective and must run in the same order on every rank, one
caller at a time, with nearest rounding and gradual underflow. The
communicator and FFT plan stay caller-owned. The particle arrays of a model
must not overlap (checked with `Base.mightalias`).

## Live repartition

`repartition_hybrid!(destination, source)` copies a completed bare
`DistributedHybrid` state to a new physical pencil layout on identical or
congruent communicators. Build the destination with the desired
`process_grid` and the same grid, precision, shape, closure, transport,
antenna policy and ordered ion factors. Its local particle populations
can start empty.

The transfer routes exact particle records to their destination lower-cell
owners and copies the complete carried fields by global index. It includes
the integer-time predictor moments, separate ion electric force when
present, both CGL pressures and the pressure-tensor force. Velocities retain
their carried phase, including the advanced `−last_dt/2` offset.

Closure work receipts are validated against the transferred pressure.
Prescribed and finite-reservoir antennas carry their cached curl and
source history. A finite reservoir also carries the pre-source magnetic
field used to replay its latest midpoint and verify the work receipt.
All checks finish before the destination publishes into its existing
field, particle-owner and clock objects.

The [collisional wrapper checkpoint](DISTRIBUTED_HYBRID_CHECKPOINT.md)
also preserves the outer collision source.

## Normalization and numerical map

Moments use positive-ion collection semantics:

```text
n  = Σ q w S(x) / cell_volume
Ji = Σ q w v S(x) / cell_volume
ui = Ji / n
J  = curl(B)
pe = Te*n                                  # isothermal only
E  = -ui×B + (J×B)*ninv - grad(pe)*ninv,  ninv = round_T(1/n)
dB/dt = -curl(E)
```

The deposit sums exact contributions across ranks and rounds once per
channel, so trajectories are not bitwise identical to the serial code.

`step!(model, species, dt; NB=1)` with `NB` magnetic subcycles:

1. Validate the state and `dt ≥ 0` (a zero step is a no-op).
2. Gather old E and B to the ions. On the first step, back the velocity up by
   `h/2`. Boris-kick over `h` (first step) or `last_dt/2 + h/2`, then record
   the midpoint and endpoint positions.
3. Deposit midpoint `n` and `Ji`. Ion moments stay frozen through every RK
   stage and subcycle (isothermal `pe` too; stored pressures evolve).
4. Advance B, and any stored pressure, with RK4 over `hb = h/NB`.
5. Migrate the private endpoint particles. On their new ranks form a
   preliminary endpoint E, predict integer-time velocities in private
   buffers, redeposit those moments and recompute the carried E. Stored
   velocities stay at the half step.
6. Publish fields, particles and phase together after collective validation.

At an advanced boundary, x, B, E and the exposed moments are at integer
time and v lags by `last_dt/2`. A failed step leaves public fields,
particles and clocks unchanged on every rank (MPI transport failure and
out-of-memory are excluded).

Ohm products outside the normal range are recomputed exactly and rounded once.
Every differentiated RK right-hand side rejects before `curl(E)` if the whole
Ohm field underflows, decided from its global maximum. A nonfinite curl or rate
also rejects.

`recommended_dt(model; NB, safety, d_i, Ω_ci)` returns the RK4 magnetic
advisory on the grid spacings, capped by the resistive and conductive
diffusion bounds when active (conduction uses `nfloor`) and by the friction between several
resistive ion species. It does not cover
particle, ion-acoustic or pressure-positivity limits.

## Evolving adiabatic pressure

The stored pressure and B share all four RK stages. Each stage uses the
frozen midpoint ion moments and the stage current:

```text
u_e  = u_i - J/n
∂p/∂t = -u_e·grad(p) - γ p div(u_e)
```

A negative or invalid stage pressure rejects the step. The electron thermal
ledger compares `-∫ p div(u_e)` with the quadrature of the stored rates and
the actual change in internal energy `∫ p/(γ-1)`, separating spatial and RK
defects.

## Constant isotropic conduction

`ConductingElectrons{T}(γ; κ)` adds `(γ-1) κ ∇²(pe/n)` to the pressure rate,
with `n` the frozen midpoint density. The temperature `pe/n` is centred and
scaled using exact global extrema before the FFT Laplacian (full wavenumbers,
Nyquist kept). The exact global mean of the result is removed so the
conductive rows sum to zero.

Stability: the code requires

```text
(dt/NB) (γ-1) κ max(Σ k_full²) / min(n) < C_RK4
```

with `C_RK4` the package's strict RK4 real-axis limit; the advisory uses
`nfloor` for `min(n)`. Ledger fields: `conduction_work`,
`conduction_projection_removed` and `pressure_rate_rounding`, alongside the
existing `spatial_defect`. `κ = 0` reduces exactly to the adiabatic closure.

## Constant directional conduction

Use `ConductingElectrons{T}(γ; κ=0)` and pass
`electron_conductivity_axes=(κx, κy, κz)` (finite, nonnegative). The pressure
rate gains

```text
(γ-1) Σ_d κ_d ∂²(pe/n)/∂x_d²
```

applied as one Fourier multiplier `-Σ_d κ_d k_d² / G` with
`G = Σ_d κ_d max(k_d²)`, cached on the spectral pencil at construction.
Inactive axes contribute nothing. The stability bound is the isotropic one
with `(γ-1) G / min(n)`. Restart rebuilds the multiplier on the destination
layout.

For a fixed off-axis conductivity, pass
`electron_conductivity_tensor=((1.0,0.5,0.0),(0.5,1.0,0.0),(0.0,0.0,0.0))`
or a 3×3 matrix. The tensor must be symmetric and positive semidefinite
at grid precision. It can use any fixed orientation in mesh coordinates.
The real decay symbol is

```text
λ = Σ_i K_ii (k_i^full)² + 2 Σ_{i<j} K_ij k_i^odd k_j^odd
```

The odd wavenumbers are zero on their even-grid Nyquist. Mixed terms then
preserve Hermitian symmetry while each diagonal channel keeps its full
decay. Equivalently, the symbol is the nonnegative quadratic in
`k^odd` plus the nonnegative diagonal Nyquist terms. The normalizer `G`
bounds the symbol by summing the maxima of the pure terms and the
absolute mixed terms. The step uses the same global mean projection, work
ledger and `(γ-1) G / min(n)` bound as diagonal conduction.

The tensor and operator convention are bound in the checkpoint. An alternate
layout constructs its own local multiplier. Initial qualification requires an
oblique single-mode decay test, an even-grid mixed Nyquist case, exact zero
global conduction work, and matching and changed-layout continuation.

## Stage-dependent field-aligned conduction

Use `FieldAlignedConductingElectrons{T}(γ; κ_parallel, κ_perpendicular)`
with `distributed_hybrid`. The coefficient tensor follows the magnetic field
at each coupled Hall/pressure RK stage. Unequal conductivities require a
nonzero field at every evaluated node. Equal conductivities use the ordinary
isotropic Laplacian; both zero deactivate heat conduction.

With temperature `Θ = pe/n`, let `D_i` be the real odd Fourier derivative
and `N_i` the positive Nyquist projection multiplied by the full Nyquist
wavenumber. The pressure source divided by `γ-1` is

```text
K = κ_perp I + (κ_parallel - κ_perp) B Bᵀ / |B|²
Σ_i D_i (K DΘ)_i - Σ_i N_i (K_ii N_i Θ)
```

The odd part pairs skew-adjoint derivatives with the positive-semidefinite
tensor. The Nyquist channels are self-adjoint. The pure-conduction stability
bound uses the largest diffusivity and the sum of the squared represented
axis gains, with density taken from the owned pressure stage. Fourier
multiplier arrays, fluxes and Nyquist scratch are layout-local. Only the
existing scalar projection and work reductions cross the communicator
outside the Fourier transforms.

The manifest binds both conductivities and the operator convention. Runtime
qualification needs an independent oblique uniform-field decay check,
nonuniform-field dissipation, even-grid Nyquist and zero-field admission,
and restart and live repartition with CIC, TSC, PCS and the optional Ohmic term.

## Harmonic field-aligned heat cap

Use `FieldAlignedFluxLimitedConductingElectrons{T}` with constant grid-precision
conductivities, a positive electron mass and a positive `alpha`. The cap uses
the exact quotient `Θ = pe/n` of the current RK stage pressure and the frozen
subcycle density. The tensor `K` uses that stage's magnetic field. With equal
conductivities it is isotropic and admits zero magnetic field. With both
coefficients zero the pressure equation skips conduction and its domain checks.

The native Fourier transforms use the odd and real Nyquist symbols above.
One harmonic factor scales the full tensor flux `-(K DΘ)` and all three
completion fluxes `-K_ii N_i Θ`. For the combined classical vector `q_cl`,
the factor is `1/(1 + |q_cl|/q_sat)`, with
`q_sat² = alpha² pe² Θ/electron_mass`. The same scale is applied to all six
components. The ratio is rounded up and enlarged by a few units in the last
place, so the rounded vector never exceeds this cap. An odd component with zero Fourier symbol still counts
toward the cap if the tensor gives it a nonzero transverse flux.

The native divergence is `-Σ_i D_i q_odd,i + Σ_i N_i q_nyquist,i`. Its exact
global mean is removed before the pressure-rate rounding, so the conductive
heat adds zero global electron internal energy. The code evaluates
`Σ (heat/Θ)` from this projected heat and the original stored quotients,
with about 100 bits for the term of each cell.
Each stage requires this global bracket to be nonnegative. The pressure
must be positive everywhere or zero everywhere. Uniform temperature produces
zero heat, and the wholly cold state uses no reciprocal temperature.
Unequal conductivities require nonzero magnetic field at every node,
including uniform-temperature stages.

`electron_thermal.last.conductive_entropy` and
`electron_thermal.cumulative.conductive_entropy` report the volume-weighted
stage bracket integrated with the accepted RK weights. The bracket measures
the conductive source. Actual entropy differences between pressure endpoints
also depend on advection, compression, Joule heat and time discretization.
The strict RK4 pure-conduction bound uses the largest constant conductivity
and the represented Fourier gains before limiting.

The FFT state, six channels and thermal scratch stay rank-owned. The native
range treatment uses global temperature centering and exact global heat
projection. The serial solver evaluates the same cell formulas but measures the
temperature from the first cell of each line, so its last digits differ. Matching and changed-layout continuation bind the conductivity,
mass, cap factor, thermal symbol convention and exact accepted ledger.
Runtime qualification requires resolved warm modes, Nyquist and field direction
checks, cap-active entropy checks, and restart on actual MPI ranks.

## Constant Ohmic transport

For `TransportElectrons` or a conducting closure admitted above with `η ≥ 0`:

```text
J       = curl(B)
E_force = -ui×B + (J×B)/n - grad(pe)/n
E       = E_force + η J
dB/dt   = -curl(E)
dpe/dt  = -ue·grad(pe) - γ pe div(ue) + (γ-1) η |J|²   (+ conduction)
```

Particle kicks and the endpoint predictor use `E_force`; Faraday uses the full
`E`. Each resolved mode damps at `η Σ k_resolved²` (DC and derivative-null
Nyquist combinations do not), and the substep must satisfy
`(dt/NB) η max(Σ k_resolved²) < C_RK4`.

Several ion species have the
[friction of each species](EVOLVING_ELECTRONS.md#friction-with-several-ion-species). Its field joins
`E`, its heat joins the pressure equation, and each species is pushed by its own field.

`hybrid_diagnostics(...).electron_thermal` reports RK-integrated
`joule_heating`, which is the heat of the whole friction, the work `ion_friction_work` of the
friction on the ions with several species, the opposite-signed `magnetic_joule_work`, and
`induction_defect = ∫ (B·dB/dt + J·E_force + η|J|²)`. With `η = 0`, `E_force`
equals `E` and the Joule terms are zero.

## Evolving gyrotropic electrons

`gyrotropic_electron_pressures(model)` returns the owned `perpendicular` and
`parallel` pencils:

```julia
physics = HybridModel(EvolvingCGLElectrons(1e-6); nfloor)
model = distributed_hybrid(g, species, physics; shape)
pressure = gyrotropic_electron_pressures(model)
fill!(parent(pressure.perpendicular), 0.2)
fill!(parent(pressure.parallel), 0.3)
fill!(parent(model.fields.B[3]), 1.0)
init!(model, species)
```

With `b` the magnetic unit vector, `u_e = u_i - J*ninv` and
`s = b b : ∇u_e`:

```text
P     = p⊥ I + (p∥ - p⊥) b b
E     = -u_i × B + (J × B)*ninv - div(P)*ninv
∂t p⊥ = -div(p⊥ u_e) - p⊥ (div(u_e) - s)
∂t p∥ = -div(p∥ u_e) - 2 p∥ s
ε_e   = p⊥ + p∥/2
```

B and both pressures share the RK4 stages. Both pressures must stay positive
and `|B| ≥ minimum_B`. `pforce` carries the full tensor force and `gradp` the
`p⊥` gradient. `gyrotropic_electron_diagnostics(model)` returns the internal
energy and the signed stage work against the analytic strain, represented
stress and pressure force, with last-step and cumulative ledgers.

## Prescribed magnetic antenna

The optional [antenna](DISTRIBUTED_HYBRID_ANTENNA.md) applies one globally
specified electric mode with an optional time envelope after the magnetic and
pressure subcycles and before the endpoint Ohm and predictor refresh. Its
signed magnetic work is recorded and checkpointed.

## Diagnostics and persistence

`hybrid_diagnostics(model, species)` reports ion count, charge, momentum and
kinetic energy, magnetic energy, the electron reservoir energy, their total,
density extrema and the represented `div B`. There is no E² term and no
Poisson solve: electron density is the deposited ion charge density. Totals
are exact global sums rounded once. Ion kinetic energy is reported at the
lagging half-step velocity, not time-centred.

`save_mpi_checkpoint(dir, model)` and `load_mpi_checkpoint!(model, dir;
repartition=false)` store the complete carried state; see the
[checkpoint guide](DISTRIBUTED_HYBRID_CHECKPOINT.md) for schemas and restore
rules.

## Scope

Remaining scope includes CAMCL, Spitzer or other temperature-dependent
conductivity, hyperresistivity, electron inertia (`ηH`, `de2`), relativistic
ions, NGP, shape or species schedules, nonperiodic boundaries and GPUs.
An Ohm field that underflows as a whole rejects the step.
