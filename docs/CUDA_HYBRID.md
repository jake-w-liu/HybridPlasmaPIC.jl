# Resident CUDA hybrid

`cuda_hybrid_stepper` keeps particles and fields resident on one NVIDIA GPU.
The [Cartesian path](CUDA_CARTESIAN_HYBRID.md) supports periodic ideal
isothermal, [polytropic](CUDA_CARTESIAN_HYBRID.md#scaled-polytropic-pressure), [algebraic CGL](CUDA_CARTESIAN_HYBRID.md#algebraic-cgl-pressure),
adiabatic and conducting closures in D1–3, with Float32 or Float64
and all four particle shapes.
This page describes the specialized D1/3V Float64 CIC and TSC path. Ions keep
all three velocity components. Massless electrons use an isothermal or
quadratic polytropic pressure in the quasineutral Ohm closure. The ideal solver
also supports [live field-aligned electron heat transport](CUDA_HYBRID_THERMAL_TRANSPORT.md)
and [gyrotropic CGL electron pressure](CUDA_HYBRID_CGL.md). Both transverse
magnetic polarizations, Hall evolution, Ohmic resistivity and hyperresistivity
are supported. [CUDA CAM-CL](CUDA_CAMCL.md) provides a separate cyclic leapfrog integrator.
The RK4 state is a `CUDAHybridStepper`, available after
`import CUDA`; the CPU `HybridStepper` is unchanged.

The first physical run on an RTX PRO 4000 Blackwell exposed a device
compilation error and a thermal stencil mismatch. The corrected six
trajectories passed on CUDA.jl 6.4.1 and 6.6.0. Full qualification remains
under [P13](OPENCODE_PACKAGE_STATUS.md).

## Requirements

CUDA.jl 6.4.1 or a later 6.x, SpectralOperators 0.1.10 or a later 0.1.x,
Julia 1.13 or later in the 1.x series, a 64-bit host, and functional CUDA
and cuFFT. The factory creates full-complex device FFT plans and propagates
failures.

## Load, initialize and advance

```julia
using HybridPlasmaPIC
import CUDA

N, L = 64, 2π
np, n0 = 4N, 1.0
host = ParticleSet{1,Float64}(np; q=1.0, m=1.0)
load_lattice!(host, (0.0,), (L,), (np,))
fill!(host.weight, n0*L/np)   # number weight for uniform density n0

# Request DeviceMemory explicitly; unified/host memory is rejected.
dev(a::Vector{T}) where T = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
ions = ParticleSet{1,Float64}(map(dev,host.x), map(dev,host.v),
    dev(host.weight), dev(host.id), dev(host.tag), host.q, host.m)
species = [ions]
B = (dev(ones(N)), dev(zeros(N)), dev(zeros(N)))
model = HybridModel(IsothermalElectrons(0.1); nfloor=1e-8)
st = cuda_hybrid_stepper((N,), (L,), model, species; dt=1e-4, NB=2, B=B)  # shape=CIC() default, or TSC()
init!(st)
step!(st)            # constructor interval dt
step!(st; dt=5e-5)   # any admitted positive interval
snapshot = cuda_hybrid_host_snapshot(st)
budget = cuda_hybrid_host_diagnostics(st)
```

The example values are not a stability or accuracy bound. A single
`ParticleSet` may be passed in place of the vector. Consecutive intervals may
differ; `NB` is fixed for the state, so every step uses `NB` magnetic
subcycles of `h/NB`. `step!(st; dt=0.0)` validates the boundary and advances
nothing. A nonzero duration that underflows in Float64 is an error.

## Model and numerical map

Units are Ωci-normalized with unit elementary charge and μ0. Each population
keeps its own positive q, m and number weights. The grid density is the
charge-equivalent `n = Σ q_s n_s`; ion bulk velocity is
`u_i = Σ q_s n_s u_s / n`. The equations are

    J = curl B
    E = -u_i × B + (J × B)/n - grad(pe)/n + η J - ηH ∇²J
    dB/dt = -curl E

`IsothermalElectrons(Te)` uses `pe = Te*n`. Select the quadratic law with
`HybridModel(PolytropicElectrons(pe0, n0, 2.0); nfloor=1e-8)`. It uses
`pe = pe0*(n/n0)^2` with the charge-equivalent density, and `n0` may differ
from one. CUDA evaluates the law using bounded binary mantissas, a fused
division-residual correction, and final exponent scaling. The correction
retains the small density-minus-ratio-times-reference residual without
rounding its product separately. The squared ratio can underflow or overflow
by itself even when the coefficient brings the final pressure into range. The
CPU's complete evaluation and the CUDA native result can round differently,
particularly near sensitive range boundaries. The force uses the spectral
gradient of the materialized device pressure at each moment evaluation.

`shape=CIC()` (default) or `shape=TSC()` sets the same periodic stencil for
moment scatter and for E and B gathers at every stage. TSC uses the shared
CUDA electrostatic three-node stencil; on the smallest grids aliased nodes
accumulate together.

A step of length `h` follows the CPU `HybridStepper` variable-interval map. An
unprimed state first takes an Euler half-kick of `h/2`. The Boris kick spans
`h` on the first step and `last_dt/2 + h/2` afterward. Particles drift by `h`
with frozen midpoint moments at `h/2`, and B advances with four RK4 stages in
each of `NB` subcycles. Endpoint moments and a forward half-kick predictor
over `h/2` then rebuild the carried integer-time E; the predictor does not
replace the carried half-time velocity.

First derivatives are collocated spectral with the even-grid Nyquist mode
zeroed. Each full-complex cuFFT is normalized once on inverse. Constant Bx
is kept. Atomic scatter order and cuFFT rounding can differ from CPU and
between runs.

### Ohmic and hyperresistive evolution

Set `η` or `ηH` on `HybridModel` to activate dissipation. Both coefficients
default to zero. Ohm's law uses the dissipative field at initialization,
every magnetic RK4 stage and each carried endpoint refresh. The algebraic
pressure law stays independent of dissipation. As in the serial model, the
ions are pushed without the resistive field `ηJ − ηH∇²J`. Several species with
`η > 0` have the [friction of each species](EVOLVING_ELECTRONS.md#friction-with-several-ion-species),
and their files also store its field and its part for each species.
The opening kick and endpoint predictor use the ideal field directly.
For a mixture the [species force](CUDA_CARTESIAN_HYBRID.md#resistive-induction-and-ion-recoil)
also includes the weighted current and slips. Keeping these terms
separate preserves a small force when a larger common current cancels.

When `ηH>0`, the resident Laplacian transforms the two transverse current
components separately with the full even wavenumber and the ordered
`-(hat*k)*k` multiplier. The Laplacian retains the full Nyquist symbol.
Each enclosing curl uses the odd derivative, so the pure diffusion rate of
a magnetic mode is `k_odd² * (η + ηH*k_full²)` and the even-grid alternating
magnetic mode has zero damping. A zero hyperresistivity bypasses these
transforms and buffers.

For every positive dissipative interval the actual Float64 `h/NB` must
satisfy the strict pure-decay RK4 bound. The default interval is checked
before device setup. Once the midpoint density and velocity are available,
each trial also checks the inscribed mixed RK4 stability polygon using
`kmax*max(abs(ui_x)) + kmax²*abs(Bx)*max(1/n)` as a frequency bound and the
maximum pure decay. Here `kmax` is the largest absolute odd symbol. These
bounds certify the constant-coefficient frozen magnetic modes. For
spatially varying moments, the second check limits the represented sizes of
the frozen advection and Hall operators. Accuracy and stability of the
inhomogeneous, coupled particle and field problem also depend on the
resolved scales and chosen interval.

## Admission, ownership and failure

- CIC or TSC. Isothermal `Te` and quadratic `pe0` are zero or positive normal
  Float64. Quadratic `n0` is positive normal and the represented exponent is
  exactly `2.0`. A positive coefficient requires every resulting pressure
  to be positive normal. An exact zero coefficient produces zero pressure.
  The density floor is positive normal.
  `η` and `ηH` are zero or positive normal Float64 and `de2 = 0`.
  Active hyperresistivity requires a positive normal largest squared full
  wavenumber and representable ordered products. The grid requires
  `2 ≤ N ≤ typemax(Int32) - 2` with positive normal L and dx.
- For each step: `h`, `h/2`, `h/NB`, `h/NB/2`, `h/NB/6` and the kick interval
  `last_dt/2 + h/2` must be positive normal. These are checked before any
  device work.
- q, m and q/m must be positive normal Float64. With several species and
  positive `η`, each charge ratio, its product with the total density and
  the resulting share of friction must stay positive and normal, even in
  cells where the species has no ions. A nonzero contribution to the sum
  of charge densities weighted by charge ratio must also remain normal.
  Physical values must be zero or normal. The solver rejects unsupported
  arithmetic in deposition, Ohm's law, RK4 and FFT rescaling. Density must
  stay at least `nfloor` at every deposit without clipping.
- Particle leaves must be ordinary, independent, contiguous `DeviceMemory`
  CuVectors on one device (Float64 x/v/weight, UInt64 id, UInt32 tag). Empty
  populations are allowed, but initialization needs positive density
  everywhere. Views, wrappers, unified/host memory, cross-device leaves,
  aliasing and out-of-domain positions are rejected.

The stepper keeps the original population objects in an immutable tuple.
Even a replacement object sharing all the original device arrays fails
the [identity check](../test/device/cuda_explicit_owners.jl). Reinstating
the original object allows the rejected operation to be retried.
Population order and q/m are fixed. Counts and leaf bindings may
change only through `init!` or restore. Call `init!` after loading new
x/v/weights/B; it treats velocities as physical and resets time and phase. An
atomic guard rejects overlapping public operations.

A successful step replaces particle x/v and public field leaves. Refetch
`ions.x`, `ions.v` and `st.fields` afterward; old references may become
private scratch. Snapshots are detached host arrays. All expected validation
and numerical failures occur on private candidates before publication.
Device or context loss, out-of-memory and asynchronous driver errors
propagate. The factory leaves the caller's CUDA scalar-indexing setting
unchanged.

## Phase, diagnostics and continuation

After `init!`, x, B, E and physical v are at time 0, unprimed. After a
positive step, x, B and carried E are at integer time and v is at
`time - last_dt/2`. Advanced states require `primed = true`, positive normal
`last_dt` and `last_dt/2`, and `last_dt ≤ time`. Each RK4 step requires a normal `last_dt/NB/6`.
Even when no opening field is saved, the clock must allow the previous
step count at the minimum supported interval for that precision and
subcycle count. This lower bound allows absorption of a positive
opening time by rounding in the final addition. Density, velocity moments,
pressure, gradient, reciprocal density and current are the final predictor
fields and are saved.

`cuda_hybrid_host_snapshot` synchronizes and copies every physical particle,
field and provenance leaf to the host. `cuda_hybrid_host_diagnostics` takes
one snapshot and applies the host energy, momentum and Fourier divergence
diagnostics. For the quadratic closure, `energy.electron_internal` integrates
the host closure at the saved density. `represented_electron_internal`
and `represented_electron_internal_exact` give the rounded and exact
integrals of the stored device pressure using the same cell volume. Both use
`γ − 1 = 1` for the internal-energy denominator. Dissipative diagnostics
expose both coefficients and the three frozen scales used by the latest
accepted mixed bound.

```julia
save_checkpoint("cuda-hybrid.chk", st)
archive_run("cuda-hybrid.run", st; rng_seed=0)
load_checkpoint!(st, "cuda-hybrid.chk")
load_archive!(st, "cuda-hybrid.run")
# Forms with an explicit species vector also exist; load_archive(path) only inspects.
```

The `:cuda_hybrid_d1` family writes schemas 3 and 4 for isothermal CIC and TSC
respectively, or 5 and 6 for quadratic polytropic CIC and TSC with ideal Ohm's
law. With active dissipation the corresponding schemas are 7–10 and the
payload also binds the fixed dissipative policy and latest frozen scales.
New dissipative records include `configuration.recoil = :direct_ideal`,
the Fourier policy and the three ideal field arrays in `Eforce`.
Restore checks the ideal field separately from the rounded total field.
Older records without the recoil tag and ideal field continue with
subtraction until the next successful `init!`.
All these schemas use `interval_policy=:variable_leapfrog_average_kick`. A payload
stores all sixteen field arrays, every ordered x/v/weight/id/tag/q/m record,
grid metadata, model, default interval, `NB`, shape and phase verbatim; the
saved `velocity_offset` is `-last_dt/2` after a step. Restore requires the
same closure parameters, resistivities, shape, default interval and `NB`. The next step may
use any admitted interval. The first step must reach `time == last_dt`.
After a later step, adding the saved interval to a smaller represented
time must be able to produce the saved clock. The check also allows
for the minimum duration implied by each previous normal half step.
The last interval alone cannot recover the entire variable-step history.
Ideal isothermal restore also accepts fixed-interval schemas 1 (CIC)
and 2 (TSC). These payloads lack `interval_policy`. They require
`last_dt == dt` after a completed step and a clock that replays as repeated
Float64 additions of `dt` from zero.
The [device migration check](CHECKPOINT_MIGRATIONS.md#device-records-and-rank-changes)
uses reconstructed fixed records in both formats and halves the next interval.
The archive uses the standard checksum container. `rng_seed` is provenance
only, since this family has no RNG. Plans, streams, contexts and device
pointers are not serialized.

For a separate test with original writer code, run
[`cuda_hybrid_restart.jl`](../benchmark/cuda_hybrid_restart.jl)
with `write <directory> historical` under `aa867f5c` and CUDA.jl 6.4.1.
Run the same driver with `read <directory> historical` in another process
under `2514ad4a` and CUDA.jl 6.6.0. Both used Julia 1.13.5 on the same
RTX PRO 4000. Each writer loaded 64 markers on 32 nodes and saved both
initial and primed states in raw and archive form. All eight restores
of schema 3 CIC and schema 4 TSC matched the saved snapshots exactly
apart from reader provenance. At the next step of 1/256 the maximum
absolute physical discrepancy was zero for CIC and 6.94 × 10⁻¹⁸ for
TSC. This experiment supplies no original schema 1 or 2 writer records.

Before writing a checkpoint or restoring one, the device deposits the
charge again at the saved particle positions. For each species, let k
bound the number of positive contributions at a node, counting repeated
visits on short periodic grids. For k ≤ 2 the sum is independent of
order. Otherwise the check brackets the repeated Float64 sum by a
relative margin of 2k ε, with ε = 2⁻⁵². It propagates the endpoints
through cell normalization, multiplication by charge and addition of
successive species in their original order. The saved density must lie
inside this interval at every node. This catches inconsistent weights
or positions that change the deposited charge beyond rounding error.
It cannot distinguish different particles with the same charge deposit.

For isothermal and quadratic closures, the host checks pressure and
reciprocal density against the saved density and requires zero axial
current. On both save and restore, the device recomputes pressure, its
gradient, reciprocal density, current and the Ohm field from the stored
moments and magnetic field. Each array must match the saved values
bitwise. Before the first kick, the integer-time particle velocities
also determine the saved ion velocity and individual friction slips.
The device redeposits the signed flux and the absolute values of its
terms. It bounds changes from a different atomic order by the absolute
sum times the same order factor used for density. In Float64 a separate
scaled accumulation reserves 40 exponent bits so two opposite large
terms can cancel even when the unsigned sum would overflow. This check
also applies to Cartesian records. Once the stepper is primed, bulk
velocity comes from the endpoint predictor. The stored half-step
velocities cannot reproduce that predictor by direct deposition.

Dissipative records bind the accepted interval and a
receipt of midpoint reductions. The in-step midpoint particle
state is outside the payload. Saved particle counts may differ from the
destination. Exact Ohm replay requires matching native FFT and arithmetic
results. The [Fourier policy](CUDA_CARTESIAN_HYBRID.md#differentiation-near-a-uniform-field)
records whether derivatives remove constant backgrounds. Older
records without this tag continue in their original order, including
through a second save. A successful `init!` enables centering. The
reader rejects a replay mismatch before publishing any change.
This family accepts its own CUDA payloads.

For several species with positive Ohmic resistivity, the next kick
depends on the individual friction shares and slips. Saving and restoring
therefore redeposit the species charges at the endpoint on the device.
The checks bound the total density, the charge-weighted denominator of
each share and the friction field assembled from the slips. The bounds
allow for different atomic summation orders and for rounding of the
stored products. A species absent from a cell must have zero slip there.
These checks cannot recover the individual predictor velocities or
distinguish all compensating changes to the slips. They reuse the magnetic
and moment workspace without changing the ordinary step.

Init and step do no full host transfer; small scalar status transfers
synchronize the device. The [CUPTI comparison](CUDA_HYBRID_COST.md)
reports the actual copies. This solver requires fixed `NB`, periodic
boundaries and nonrelativistic collisionless ions. Use the model-specific
entry points for ES, EM, walls and distributed electrostatics.

## Tests

- `test/device/cuda_host.jl` needs no GPU. The `cuda-host` job of the main
  workflow runs it with CUDA 6.4.1 and the latest 6.x. It checks the admitted
  intervals and models, legacy fixed clocks, pressure and reciprocal
  density for schemas 1–6 and friction storage for schema 7.
- `test/device/cuda_hybrid.jl` needs working CUDA and cuFFT and fails, rather
  than skips, without them. It compares six cases with the CPU method: every
  closure, both shapes, even and odd grids, resistive terms, and fixed and
  variable intervals. Each case has an empty species and continues from a raw
  and an archived file. It also checks refusal of damaged charge and force records,
  acceptance of alternate summation orders with signed cancellation
  and retention of pending CAM-CL magnetic edits. Refused steps and
  restores must leave the state unchanged. Start it
  with the `cuda` input of `devices.yml` on a self-hosted Linux x64 runner
  labelled `cuda`. The [standalone commands](NVIDIA_HANDOFF.md) also run these checks locally.

Quadratic device qualification remains due for nonunit reference density,
scaled pressure range and late rejection, both shapes, variable intervals,
and raw and archive continuation against the corresponding CPU law.
Dissipative qualification requires isolated Ohmic and hyperresistive mode
decay in both polarizations on odd and even grids, alternating-mode
semantics, mixed-rate and range rejection with rollback, and schema 7–10
raw and archive replay after variable intervals.

## M028 acceptance on one NVIDIA device

[The original 004B requirement](../handoff/2026-11-09/ROADMAP_CROSSWALK.json#L568)
asks for one complete periodic hybrid path with a scalar algebraic
closure. The accepted path at [7da6b5fc](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/tree/7da6b5fcbf96ea3ffe18e1e884b44013c4f07ea4)
is the D1/3V Float64 isothermal CIC solver above on one RTX PRO 4000
Blackwell. It includes initialization, variable steps, diagnostics,
raw restart and archives. This decision covers neither all the solvers
in P13 nor all the device contracts in P12.

| Gate | Result | Evidence and scope |
|---|---|---|
| G1 | Pass | [Periodic equations and phase](#model-and-numerical-map), normalized moments and the staggered ion velocity. The adjoint identity applies at one instant. The leapfrog energy error must converge. |
| G2 | Pass | The extension owns the device particle and grid leaves, stream, cuFFT plans, kernels and phase. The [CUPTI records](CUDA_HYBRID_COST.md#transfer-counts) show scalar reductions and fixed-size status traffic. No particle or field crosses to a host solve. |
| G3 | Pass | [Signed Hall waves](CUDA_CARTESIAN_HYBRID.md#coupled-ion-and-whistler-dispersion) distinguish opposite curls, omitted Hall splitting and an integer-time velocity comparison. The paired comparison retains the original two failed drift tests and isolates the effect of changing the motion certificate. |
| G4 | Pass | Time refinement measured both charged branches. [Independent mesh and loading checks](CUDA_CARTESIAN_HYBRID.md#mesh-and-particle-refinements) used fixed h, a displaced lattice and held-out seeds. [Adjoint checks](CUDA_HYBRID_COST.md#adjoint-work-in-the-timed-solver) include unequal charges, repeated nodes and empty populations. |
| G5 | Pass | [Device failure checks](../test/device/cuda_hybrid.jl) include a late collapse in density after the particle push, aliased storage, damaged carried forces and refusal to replace a good file. Initial and primed states have distinct moment checks. |
| G6 | Pass | [Historical schema 3 and 4 writers](#phase-diagnostics-and-continuation) resumed into independent destinations across runtime versions. Fixed schemas 1 and 2 have reconstructed migration tests only. |
| G7 | Pass | [All 11 jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51976657672) ran Julia 1.13.5 on the minimum minor and stable targets. Logs show JET 0.13.7, Aqua 0.8.19, MPI 0.20.29, SpectralOperators 0.1.10 and JuliaFormatter 1.0.62. |
| G8 | Pass | The standalone suites outside MPI each passed 10,147 assertions. [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/7da6b5fc-6.4.1.txt) took 14 min 25 s and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/7da6b5fc-6.txt) took 13 min 59 s. This path has one physical device and no rank distribution. |
| G9 | Pass | [All 36 matched screens](CUDA_HYBRID_COST.md#repeat-after-the-unprimed-restart-correction) passed at `2514ad4a`, whose production and test trees match this revision. A fresh reviewer traced the D1 operators and checkpoint readers, checked the historical continuations and independently reduced the timing, live allocation and transfer records. |
| G10 | Pass | This guide and the [support matrix](OPENCODE_SUPPORT_MATRIX.md) bound the accepted configuration. The [package chart](OPENCODE_PACKAGE_STATUS.md) retains the wider CUDA and Metal work. |

These tests do not qualify other GPUs, multiple ranks, Metal,
additional closures or other dimensions under this milestone.
