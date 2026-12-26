# Cartesian algebraic CGL on NVIDIA

These measurements use Julia 1.13.5 with one Julia thread, the Windows
RTX PRO 4000 Blackwell and driver 596.36. The source archive is
`2962f46e` with the Cartesian CGL changes and drivers in this revision.
The first pressure study preceded the compensated position update.
The drivers disable scalar indexing and require CUDA and cuFFT.

## A tilted magnetic helix

The [tensor driver](../../cuda_cgl_tensor.jl) uses six cells per axis,
one stationary unit marker per node and unit cell widths. The direction
a of the wavevector k has equal components on the active axes.
Choose perpendicular unit vectors t and s with a × t = s. With
b = (t cos θ + s sin θ)/4 and θ = k · x, the field B = a + b has
constant magnitude. For C⊥ = 1/8 and C∥ = 3/8 the independent predictions
use the constant f = (p∥ − p⊥)/|B|².

```text
curl B = −|k| b
div P  = f |k| (a × b)
E      = (1 − f) |k| (a × b)
```

The [6.4.1 run](cghelix2.txt) passed 264 assertions across all
24 combinations of dimension, precision and NGP, CIC, TSC or PCS.
D1 Float64 CIC and TSC use the existing specialized integrator.
The first four columns below compare the opening solution with the
formulas. The last column measures magnetic divergence after one step
of 1/256 with two magnetic subcycles. Each entry is a maximum over
the 12 corresponding runs.

| Precision | Principal pressures | Current | Stress divergence | Electric field | Magnetic divergence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 | 1.58 × 10⁻⁷ | 1.72 × 10⁻⁷ | 7.08 × 10⁻⁸ | 2.22 × 10⁻⁷ | 1.68 × 10⁻⁷ |
| Float64 | 2.78 × 10⁻¹⁶ | 8.37 × 10⁻¹⁶ | 4.02 × 10⁻¹⁶ | 8.60 × 10⁻¹⁶ | 8.05 × 10⁻¹⁶ |

## Two propagating branches

The [wave driver](../../cuda_cartesian_cgl.jl) uses a unit guide field
along x and a circular transverse amplitude of 1/32. Its phase is
kx + ωt with k = π/4. At unit charge, mass and number density the
transverse complex amplitudes obey ωu = k A b and ωb = ku + k² A b,
where A = 1 − f = 0.7506703599. Both signs of the quadratic root
are tested. Fields are compared at time 1 and velocities at time
1 − h/2, after steps of 1/8, 1/16 or 1/32. The three mesh sizes
are 8, 8 × 3 and 8 × 3 × 2. All cases use CIC and two magnetic subcycles.

The [first run](cgref1.txt) failed eight of 96 assertions. In D2
and D3 Float32 the finest field and velocity orders fell to 1.548–1.694.
The finest density error reached 9.54 × 10⁻⁷ on a wave of constant
density. A [controlled D2 repeat](cgtune2.txt) changed the Fourier
input by subtracting a constant, carried the low part of each drift,
then tested each change separately. Centering the input alone still
gave an order of 1.547. Carrying the drift remainder alone gave
1.959–2.055. The solver retains only the latter change. The Float32
deposition and gather points remain the rounded public positions.

The [corrected 6.4.1 run](cgref2.txt) and [6.6.0 repeat](cgref2b.txt) each passed 96 of 96 with the same
1.8–2.2 order interval and 10⁻³ maximum errors. Errors in the table
are maxima at h = 1/32 for CUDA.jl 6.4.1. The field and velocity errors are relative to
the corresponding amplitude. Omitting the anisotropic force changed
the predicted phase by at least 0.048 radians compared with the
measured wave.

| Precision | Order range | Field | Velocity | Phase in radians | Density |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 | 1.957–2.055 | 5.04 × 10⁻⁵ | 7.75 × 10⁻⁵ | 4.12 × 10⁻⁵ | 1.79 × 10⁻⁷ |
| Float64 | 2.000–2.060 | 4.83 × 10⁻⁵ | 7.63 × 10⁻⁵ | 4.11 × 10⁻⁵ | 1.67 × 10⁻¹⁵ |

## Phase and restart

The [failure tests](cgedge2.txt) passed 57 checks including a real
second-stage magnetic null. In a three-cell NGP calculation the chosen
velocity gives dₓ(u Bᵧ) = 2 at the origin. A unit step takes Bᵧ from
one to zero in the second RK4 stage. The rejection left the accepted
state unchanged and the next shorter step succeeded. Float32 drifts
of either sign below one unit of last place were retained across a
restart, including a marker rounding to zero from just below the period.

The [6.4.1 writer](cg2wr.txt) saved initial and advanced states of both
precisions on 32, 8 × 7 and 5 × 4 × 3 cells. A [fresh 6.6.0 reader](cg2rd.txt)
started with empty marker storage. All 24 restores from raw and
checksummed files matched exactly apart from reader provenance. The
next step at 1/256 differed by at most 4.45 × 10⁻¹⁶ for Float64 and
zero for Float32, including the carried position remainders.

The [bounds-checked predictor comparison](cct2.txt) passed 726 assertions
in six configurations on 6.4.1. This run isolated the new test set and
the shared setup at the start of [cuda_cartesian.jl](../../../test/device/cuda_cartesian.jl).
The ion populations include two charge-to-mass ratios and an empty
species. The checks compare all three force components, current, magnetic and
electric fields, density, ion motion and energy to the serial solver.
They also cover reloaded changes of population size, corrupted moments
and pressure, and a rejected load followed by continuation.

## Reproduction

Use the matching project for each process and a new directory for DIR.

```sh
julia --startup-file=no -t1 --project=cuda641 benchmark/cuda_cgl_tensor.jl
julia --startup-file=no -t1 --project=cuda641 benchmark/cuda_cartesian_cgl.jl
julia --startup-file=no -t1 --check-bounds=yes --project=cuda641 test/runtests.jl device/cuda_cartesian
julia --startup-file=no -t1 --project=cuda641 benchmark/cuda_hybrid_restart.jl write DIR cgl
julia --startup-file=no -t1 --project=cuda6 benchmark/cuda_hybrid_restart.jl read DIR cgl
```

## Reusing the shear stresses

Compare the Cartesian sources from `0ffd19fe` to the same sources with
grouped derivatives and reuse of two shear spectra. Both runs used
the same cost driver on the `2962f46e` tree with the respective CGL
changes, Julia 1.13.5 with one thread and CUDA.jl 6.4.1 on the same
RTX PRO 4000. Run the second command above with `--cost`. The
[original](cgcost2a.txt) and [optimized](cgcost3a.txt) processes
ran in that order, then [optimized](cgcost3b.txt) followed by
[original](cgcost2b.txt). Each row uses one marker per node. Times
are medians of 31 warm synchronized steps per process.

| Grid and storage | First pair, ms | Reverse pair, ms | Host bytes in first pair | Device bytes in both pairs |
| --- | ---: | ---: | ---: | ---: |
| 8 × 4 × 3 Float32 | 21.399 → 17.133 | 26.127 → 24.941 | 675077 → 595829 | 264 → 144 |
| 8 × 4 × 3 Float64 | 26.026 → 19.689 | 28.622 → 22.268 | 672869 → 593829 | 528 → 288 |
| 32 × 16 × 8 Float32 | 24.267 → 19.597 | 29.328 → 23.296 | 812421 → 671781 | 1384 → 784 |
| 32 × 16 × 8 Float64 | 27.543 → 22.401 | 27.363 → 20.119 | 810421 → 669813 | 3152 → 1712 |

The arrows always run from original to optimized. Allocations are per
step. CUPTI counted 212 → 122 device-to-host copies on the small grid
and 211 → 121 on the larger one. Each step eliminates 30 scalar and
60 three-word status copies. Ten device-to-device copies and one
eight-byte host-to-device copy remain. Peak process RSS rose from
2,090,119,168 to 2,196,320,256 bytes in the first pair and from
2,056,998,912 to 2,125,955,072 in the second. Setup and archive
times sometimes increased. See the four logs for individual timings
of upload and initialization, diagnostics, raw and archive I/O.
Both pairs report identical field and velocity errors.

The updated solver passed the [96 wave checks](cgref3.txt),
[65 coupled and extreme checks](cgedge3.txt) and
[264 helical checks](cghelix3.txt). An optimized CUDA.jl 6.6.0 reader
passed [all 24 checks](cg3rd.txt) against the original 6.4.1 files.
