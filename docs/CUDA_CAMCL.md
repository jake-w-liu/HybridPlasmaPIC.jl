# Resident CUDA CAM-CL hybrid

`cuda_camcl_stepper` advances a periodic ideal hybrid with three
velocity components in one to three spatial dimensions on a single
NVIDIA device. It uses the resident [Boris and Fourier
operators](CUDA_HYBRID.md) and a pair of integer-time magnetic fields.

The original D1 implementation remains the default for Float64 lengths
and a Float64 isothermal or quadratic polytropic law. It accepts CIC and
TSC. Use `cartesian=true` for the [Cartesian implementation](CUDA_CARTESIAN_HYBRID.md)
on that line, including NGP and PCS. D2, D3 and Float32 grids select
Cartesian storage automatically. All four shapes support both precisions.
The Cartesian arithmetic options `particle_coordinates=:compensated`
for Float32 and `polytropic_power=:scaled` for nonquadratic powers
also select the Cartesian implementation.

```julia
# Reuse the CUDA hybrid guide's N, L, model, species and device magnetic seed B.
st = cuda_camcl_stepper((N,), (L,), model, species; dt=1e-4, NB=4, B=B)
init_camcl!(st)
step_camcl!(st)
step_camcl!(st, 5e-5; NB=2)
s = cuda_camcl_host_snapshot(st)
d = cuda_camcl_host_diagnostics(st)
```

The particle mover advances the carried half-time velocities with a Boris kick and deposits charge and charge-weighted current at the half-drift positions with those fresh velocities. The magnetic subcycles use these frozen current-advance moments. Afterward the carried electric field is refreshed from the closing positions and a half-kick velocity predictor. Accepted position, magnetic field and electric field are at integer time. The stored velocity lags by half the latest accepted particle duration.

The magnetic pair uses an opening half-kick on its lag copy, alternating full kicks on lead and lag, and a closing half-kick on lag. Both copies persist at the resulting integer boundary. Their average is the magnetic field for the particle mover and diagnostics. The next step uses this average to re-bootstrap only after initialization, a change in the actual substep duration, a direct magnetic edit, or copy drift above ten percent of the lead amplitude. A positive step can change both duration and subcycle count, with at least two subcycles. A change that leaves the substep duration equal can retain the pair. Zero duration retains the current phase and receipt.

The solver checks the strict frozen magnetic bound `sub_dt*(kmax*max|ui_x| + kmax²*|Bx|*max(1/n)) < 2`, using the largest odd spectral symbol. The bound covers constant frozen coefficients and limits the represented Hall and advection scales when they vary in space. Choose intervals that also resolve the coupled ion dynamics. Density-floor activation, nonfinite or unsupported native arithmetic, and an inadmissible magnetic substep reject the private proposals before publication.

`cuda_camcl_host_diagnostics` includes the separated velocity phase, standard energy and momentum budgets, the latest copy drift and amplitude, and exact sums of frozen CAM charge and components of the ion current. For an explicit field edit, refetch `st.fields.B` after each accepted step and edit its live device vectors while the solver is idle. In D1 keep the axial component spatially constant. As in serial CAM-CL, an edit changes the next step's magnetic input and re-sync decision while the existing electric field stays carried until the next endpoint refresh. Use `init_camcl!` after a new load when both fields and the clock should be reinitialized.

`save_checkpoint` and `archive_run` store the two magnetic copies, their published average, the public magnetic field, and the latest opening copies and frozen CAM moments. Both writing and restoring check endpoint charge, the initial velocity moments before priming and the latest cyclic step after priming. The carried pressure, gradient, reciprocal density, current and Ohm field are checked against the published magnetic average. This preserves a pending user magnetic edit and validates its reference independently. The original checkpoints use CUDA CAM-CL schemas 1 and 2 for CIC and TSC.
Cartesian checkpoints use the separate `:cuda_camcl_cartesian` family,
schema 1, with the coordinate and pressure policies in the core record.
The raw and archive readers validate the declared grid, frozen moments,
cyclic pair and field replay before replacing the accepted state. Restore requires matching fixed model, grid, shape and default interval configuration. Atomic particle deposition remains outside the exact field replay.

Both implementations use the [hybrid derivative rules](CUDA_CARTESIAN_HYBRID.md#differentiation-near-a-uniform-field)
for the host divergence diagnostic. A uniform axial field in D1
gives zero divergence at any grid length, including prime lengths.
The magnetic energy still uses the full field.

## Cartesian stability and qualification

For each active dimension let Kᵢ be the largest magnitude of its
resolved odd derivative symbol. Let Uᵢ be the maximum absolute frozen
velocity component and Bᵢ the maximum absolute magnetic component over
both entering copies. With h the represented magnetic substep, the
strict bound is

`h (sum(Kᵢ Uᵢ) + norm(K) sum(Kᵢ Bᵢ) max(1/n)) < 2`.

The solver tests the positive margin after the velocity term before
squaring the magnetic comparison in exact arithmetic. This controls
the constant-coefficient Fourier symbol. It gives no nonlinear
stability guarantee for a general inhomogeneous plasma.

[Two CUDA versions](../benchmark/measurements/cuda_camcl_2026_12_28/README.md#cartesian-qualification)
passed the longitudinal and transverse wave checks, cyclic copy
persistence, changed subdivision, magnetic edits, both restart formats
and rollback. Nonideal transport, gyrotropic or evolving pressure,
relativistic ions and multi-device CAM-CL remain outside this scope.

The cyclic kicks read the opening moments in place and reuse one
magnetic rate vector. [Measurements on four grids](../benchmark/measurements/cuda_camcl_2026_12_28/README.md#storage-and-copies-per-step)
found nine fewer resident scalar arrays and four fewer full-grid device
copies per step. The checkpoint verifier reuses idle scratch during the
initial velocity check. The saved state layout is unchanged.

### Opening time of a persistent pair

The initial clock must be positive zero. A persistent receipt at step
two must reproduce the recorded magnetic substep by dividing its
opening time by an admissible integer count. The search uses the
rounded quotient because the earlier count can differ from the new
one. At later steps the saved history no longer fixes the duration
of the preceding interval. Its duration is at least twice the substep
and the earlier accepted steps must fit before it.

The original line constructor checks the cyclic half-kick limit
for its default interval, matching explicit steps. The [clock and
coupled motion checks](../benchmark/measurements/cuda_camcl_2026_12_28/clock/README.md)
cover both precisions and the ordinary RK4 control.
