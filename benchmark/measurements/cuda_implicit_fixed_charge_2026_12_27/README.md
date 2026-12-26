# Implicit Yee with fixed nodal charge

Tests used a single NVIDIA RTX PRO 4000 Blackwell on Windows 11, Julia
1.13.5 with one thread, driver 596.36 and no MPI launcher. The isolated
source contained `70d64be6` and only the fixed-charge changes. Scalar
indexing was disabled.

## Independent reference

The [driver](../../cuda_implicit_fixed_charge.jl) moves an electron of
unit mass in a line of period 8 with a fixed density w/8 + cos(kx)/4,
k = π/4. The marker starts at 7.875 with longitudinal velocity or proper
velocity 1.25. Its initial electric mean is 1/8. The particle crosses the
periodic seam in each run. The relativistic speed of light is 4.

For w = 1/4, the reference computes the semidiscrete field at every
Runge–Kutta stage. It evaluates the cardinal cubic from the periodic
distance to each node. Summing the discrete Gauss equation from the
left gives face fields up to an additive constant. The spatial mean
is 1/8 + w(x − x₀)/8, from Ampère's law and unwrapped displacement.
The force gathers those fields with quadratic face weights. The two
reference integrations with 4,096 and 8,192 steps agreed to within
10⁻¹¹. The device solver used 16 cells and 8, 16, 32 or 64 time steps.

A separate mesh refinement sets w = 0. The passive marker follows the
continuum electric field 1/8 + sin(kx)/(4k). This isolates spatial
sampling and interpolation from the discrete field of the marker.
The meshes have 16, 32 and 64 cells with 512 time steps in each run.

The [CUDA.jl 6.6.0 run](fx1ref.txt) passed 96 assertions. Error is the
Euclidean norm of the errors in unwrapped position and velocity or
proper velocity at time one.

| Motion | Temporal orders | Error at 64 steps | Mesh orders | Error at 64 cells |
| --- | --- | ---: | --- | ---: |
| Classical | 2.0009, 1.9990, 1.9998 | 5.39 × 10⁻⁶ | 1.9994, 2.0035 | 9.22 × 10⁻⁵ |
| Relativistic | 2.0003, 1.9996, 1.9999 | 4.76 × 10⁻⁶ | 1.9993, 2.0039 | 8.72 × 10⁻⁵ |

The largest normalized equation residual was 1.093 × 10⁻¹³.
Gauss and continuity defects stayed below 2.36 × 10⁻¹⁶ and
4.52 × 10⁻¹⁷. The maximum absolute energy defect was
4.16 × 10⁻¹⁴. The largest separate particle, coordinate, assembly
and field work defects were 4.16 × 10⁻¹⁴, 2.62 × 10⁻¹⁷, 3.47 × 10⁻¹⁸
and 9.55 × 10⁻¹⁸.

## Restart

The [6.4.1 tests](fx1t.txt) passed 1,495 checks across the nodal,
initial-field and existing implicit Yee suites. All eight nodal
schemas covered both signs of particle charge, a changed population
size, mismatched and modified profiles, raw files and checksummed
archives. In a stationary control with no mobile particles the initial
Gauss field held through three steps.

The [6.4.1 writer](fx1wr.txt) and [6.6.0 reader](fx1rd.txt) used
separate processes. The reader loaded classical and relativistic
first-step states into initially empty populations, changed the
interval from 1/4 to 1/8 and compared the full continuation to the
writer's second state reloaded on the same reader. All eight checks
passed. The comparison covers the variable interval, multi-cell path.

```sh
julia --startup-file=no -t1 --project=cuda641 test/runtests.jl device/cuda_implicit_fixed_charge device/cuda_implicit_origin device/cuda_implicit_yee_em
julia --startup-file=no -t1 --project=cuda6 benchmark/cuda_implicit_fixed_charge.jl
julia --startup-file=no -t1 --project=cuda641 benchmark/cuda_implicit_fixed_charge.jl write DIR
julia --startup-file=no -t1 --project=cuda6 benchmark/cuda_implicit_fixed_charge.jl read DIR
```
