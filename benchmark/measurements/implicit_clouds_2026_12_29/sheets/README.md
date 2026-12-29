# Cold electron sheets with an active mean field

## What was measured

This study separates three errors in periodic spectral implicit EMPIC.
Time refinement holds the particle and grid representation fixed.
Spatial refinement compares extrapolated results with a continuum
solution. A random placement experiment checks the sampling law of
the first unprojected current. No run requires a fitted physical constant.

Let a be a material coordinate on a periodic line of length 8. Initially
the electrons and fixed positive ions coincide in pairs of weight 8/p,
with p the number of pairs. The electron mass is one, c = 2, the fields
vanish and the electron velocity is V(a) = 1/4 + (3/8) sin(2πa/8).
Gauss's law and the mean-current equation give the solution

    x(a,t) = a + V(a) sin(t)
    v(a,t) = V(a) cos(t)
    E(x(a,t),t) = V(a) sin(t)
    ρ(x(a,t),t) = 1 − 1 / (1 + V′(a) sin(t)).

The label map stays invertible because max |V′| < 1. Some electrons
cross the periodic seam. The velocity offset excites a spatially uniform
mode, so fixing the mean electric field to zero gives the wrong answer.

## Independent checks

[The reference implementation](../../../support/implicit_spectral_sheet.jl)
uses a dense odd-grid trigonometric derivative and a bordered Poisson
system. It solves the midpoint velocities by a separate fixed point
iteration. At every tested step the production update must match the
positions, velocities, fields, charge, currents and five signed work
terms within 256 times the solver tolerance. The uncorrected current
must violate continuity by more than 10⁻⁵. At four steps per unit time,
the last signed projection contribution must be below −10⁻⁵ and change
by less than 10⁻⁸ when tightening the solver from 10⁻⁹ to 10⁻¹² on CPU
or 64 machine epsilons on CUDA. The minimum raw continuity discrepancy
across these studies was 9.5498 × 10⁻⁵.

The [pilot failure excerpts](pilots.txt) informed these checks. The first line
experiment failed 117 exact-zero checks in unexcited components. The
[longitudinal correction](../axial/README.md) kept those checks. An
early 3D reference tested only ∂Eᵧ/∂y and failed ten Gauss checks for
PCS. Including ∂Eₓ/∂x and ∂E_z/∂z in the divergence retained the 256
epsilon bound. The largest independent residual was 3.054 × 10⁻¹⁶
on the serial 3D grid and 2.776 × 10⁻¹⁶ on the pencils.

## Results at time one

| Experiment | CPU and one CUDA device, Float64 |
|---|---|
| Position, velocity and field against time-continuous PIC | Orders 1.95018–2.08971 |
| Position, velocity, field and density against continuum | Orders 1.89788–2.01232 |
| Fine-grid change after halving h | At most 0.508% of the error |
| Fine-grid change after tripling the markers | At most 3.316% of the error |
| RMS exponents for CIC, TSC and PCS random starts | 0.49164, 0.49336, 0.49346 |

The time experiment uses 9 cells and 36 uniformly centered pairs,
with 4, 8 and 16 steps. The reference integrates the same spatial
system by RK4 at 2,048 steps, checked against 1,024. Density is held
out and bounded separately by 0.02 divided by the squared step count.
The mesh study uses 9, 17 and 33 cells, 64 pairs per cell for CIC and
16 for TSC and PCS. Richardson extrapolation uses 8 and 16 steps.
All reported orders must lie strictly between 1.85 and 2.15.

For the random experiment, 48 placements at each of 64, 256 and 1,024
pairs share seeds across shapes. At h = 2⁻¹⁵ the negative sine coefficient
of the first raw current is compared to a spline-interpolated initial
response. For spline degree q the expectation is
(3/8) × sinc(1/9)^(q + 1). Numerical quadrature supplies the
variance and fourth moment. The tests bound mean and mean-square
errors by four standard errors plus the finite-step bias allowance.

## Matched physical error and restart

For 33 cells, 64 pairs per cell and 16 steps, all four RMS errors must
be below 0.002 before collecting the cost comparison. Each time is the median of three warmed
runs of 16 advances. Setup, diagnostics, save and load
are recorded separately. A raw restart must reproduce the history
immediately and after another step, including diagnostics.

| Shape | Largest RMS (upper bound) | [CPU](r600sheets.txt) s | [CUDA.jl 6.4.1](r601sheet641.txt) s | [CUDA.jl 6.6.0](r601sheet6.txt) s |
|---|---:|---:|---:|---:|
| CIC | 0.000814 | 1.76835 | 0.05775 | 0.04520 |
| TSC | 0.001170 | 1.64552 | 0.05324 | 0.04864 |
| PCS | 0.001534 | 2.11761 | 0.04899 | 0.04691 |

Host allocation during those 16 advances was 656–663 MB on CPU and
1.54–3.84 MB on CUDA. The measurements include host orchestration.
They exclude GPU allocator usage. The process high-water marks include
compilation. The solvers have different stopping tolerances and shared
the machine with other jobs. The times are local observations for this
error target and do not establish production speedup or scalability.

## Reproduction and scope

Run Julia 1.13.5 with one BLAS thread,
`--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`
and a project pointing to the tested checkout. The [line driver](../../../implicit_spectral_sheet.jl)
takes `cpu` or `cuda` outside MPI. Each run passed 5,103 assertions.
Both device runs used one RTX PRO 4000 Blackwell with driver 596.36.

[The 3D driver](../../../pencil_implicit_sheet.jl) uses 3 × 9 × 5 cells
and replicates the same longitudinal loading over the transverse
planes. Use `serial3d` for the [serial comparison](r600sheet3d.txt),
or no arguments on [2](../axial/planes/mixed/r600r2.txt),
[4](../axial/planes/mixed/r600r4.txt) or [8](../axial/planes/mixed/r600r8.txt)
MS-MPI ranks. Every rank passed 1,119 checks of the time study.
The CPU runs use the mixed-wave correction in b0e364f9. The device
runs use the cubic kernels in 22978e1e. The references and thresholds
are identical across these device versions. [verify.py](verify.py)
reconstructs the [summary](summary.txt) from the archived logs.

This study covers a cold, nonrelativistic wave over one unit of time.
It does not qualify Yee geometry, long-time damping, Float32 conditioning,
multi-host scaling or an MPI job on GPUs.
