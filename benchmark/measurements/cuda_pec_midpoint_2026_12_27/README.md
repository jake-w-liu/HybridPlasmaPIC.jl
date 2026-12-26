# Coupled electromagnetic midpoint between conducting plates

Julia 1.13.5, one Julia thread, Windows, RTX PRO 4000 Blackwell,
driver 596.36. The isolated checkout was `a4d044b3` with the
[PEC midpoint](../../../docs/CUDA_YEE_PEC_PARTICLES.md#implicit-midpoint)
change. All processes ran outside MPI with scalar indexing disabled.
The [minimum](midtest1-641.txt) and [6.6.0](midtest1-6.txt) device
runs passed 753 assertions each across three files. The [new tests](../../../test/device/cuda_pec_midpoint.jl)
use two mobile species with different masses and signs. They split a
trajectory at cell planes and wall times, integrate the physical force
and current from the endpoint fields, and check the synchronized Maxwell
equations. The same tests cover both plates, immediate and terminal
contacts, the explicit alternative, refused proposals, subcycles,
changed counts, nonlinear receipts and next steps.

## Reference problems

The [study](../../cuda_pec_midpoint.jl) uses two populations of unit
density, opposite unit charge and mass one. The capacitor uses the same
ODE, initial data and independent RK4 reference as the [explicit
study](../cuda_pec_relativistic_2026_12_27/README.md). Errors include
the field, positions and velocities at time 1/4. The experiment takes
one step split into 2, 4, 8 or 16 coupled intervals.

The second problem starts from rest in a cavity of length 4 with
c = 2, Ey = 2⁻¹² sin(πx/4) and B = 0. At linear order the sine mode
of the wave equation has squared frequency

```text
Ω² = c² [2 sin(π/(2n))/dx]² + 2 M
M = cos²(π/(2n))                 for cell centres
M = (2 + cos(π/n))/3             for uniform positions in each cell
```

At a centre, gathering and depositing average the two neighbours,
giving the nodal stencil (1,2,1)/4. For uniform positions integrate
the two linear shape factors over each cell to obtain (1,4,1)/6. The
midpoint sine amplitude at t = 1/2 is cos(2N atan(Ω Δt/2)), with N the
step count. The vacuum control differs by more than 0.15. Each
refinement changes one source of error.

* Time compares the normalized mode to cos(Ωt) at eight cells.
* Mesh compares the same 64-step rotation at 8–64 cells to that of
  the continuum frequency with wave number π/4 and M = 1.
* Sampling measures the full field in relative L² against the uniform
  mass matrix at 16 cells and 16 steps. Each cell receives 4, 16, 64 or
  256 markers per species. Opposite signs share positions. The reported
  RMS uses seeds 49–64, repeated across loading levels.

| Study | First error | Last error | Observed orders |
| --- | ---: | ---: | --- |
| Capacitor, classical | 9.913e−4 | 1.556e−5 | 1.9950–1.9997 |
| Capacitor, relativistic | 2.777e−4 | 4.340e−6 | 1.9998–2.0000 |
| Wave, classical time | 5.063e−3 | 8.003e−5 | 1.9872–1.9992 |
| Wave, relativistic time | 5.063e−3 | 8.003e−5 | 1.9872–1.9992 |
| Wave, mesh | 1.112e−2 | 1.751e−4 | 1.9911–1.9995 |
| Wave, sampling | 5.753e−3 | 6.705e−4 | 0.50687 fitted |

Both [6.4.1](midref1-641.txt) and [6.6.0](midref1-6.txt) passed
4,531 checks. Across 76 wave histories the maximum relative energy
drift was 2.05 × 10⁻¹⁰. The largest Ampère, momentum and work residuals
were 8.88 × 10⁻¹⁶, 7.58 × 10⁻¹⁶ and 3.86 × 10⁻¹⁹. Reflections are
tested separately. The standing wave stays away from wall events.

## Restart and cost

The [6.4.1 writer](midwr1.txt) saved both formats at steps 0–2.
A [6.6.0 reader](midrd1.txt) passed 192 checks for schemas 5–8 at
original and changed counts. The loaded arrays, histories, diagnostics
and next step agreed exactly after accounting for runtime provenance.

[Matched capacitor runs](midcost1.txt) on 6.4.1 passed 312 checks.
A single step has length 1/128. The table uses medians in milliseconds
over 54 timed steps and six service calls per row, excluding warmups
and pair 0. Both methods must stay within 2 × 10⁻⁵ of the respective
physical reference over 30 steps with eight markers per species per cell.
The comparisons include the extra work for the coupled solve.

| Cells | Mover | Method | Setup | Step | Diagnose | Save | Load | Archive | Resume | CPU bytes per step |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | Classical | Explicit | 1.585 | 1.296 | 0.051 | 17.221 | 3.362 | 77.525 | 4.087 | 48,752 |
| 8 | Classical | Implicit | 1.568 | 2.404 | 0.052 | 18.375 | 4.401 | 65.760 | 4.698 | 141,808 |
| 8 | Relativistic | Explicit | 1.318 | 1.162 | 0.051 | 15.814 | 3.873 | 75.454 | 4.190 | 49,456 |
| 8 | Relativistic | Implicit | 1.684 | 2.676 | 0.065 | 17.253 | 5.133 | 69.288 | 4.718 | 143,600 |
| 256 | Classical | Explicit | 1.674 | 1.191 | 0.056 | 19.573 | 3.188 | 69.263 | 4.212 | 49,136 |
| 256 | Classical | Implicit | 1.653 | 2.813 | 0.056 | 21.802 | 4.800 | 71.912 | 5.956 | 143,152 |
| 256 | Relativistic | Explicit | 2.337 | 1.568 | 0.054 | 17.869 | 3.591 | 69.593 | 4.558 | 49,856 |
| 256 | Relativistic | Implicit | 2.024 | 3.981 | 0.058 | 19.731 | 6.397 | 76.631 | 6.935 | 144,960 |

CUPTI counted one 8-byte upload per step. The explicit solver
downloaded 192 bytes in eight transfers. Four midpoint iterations
downloaded 392 bytes in 15 transfers. The implicit solve also copied
eight nodal and six velocity arrays within device memory. Both methods
allocated 24 device bytes per step. The process peaked at 1,691,332,608
bytes. These small cases leave larger workloads and throughput open.

```sh
julia --startup-file=no -t1 test/runtests.jl device/cuda_pec_midpoint device/cuda_pec_boris device/cuda_yee_em
julia --startup-file=no -t1 benchmark/cuda_pec_midpoint.jl
julia --startup-file=no -t1 benchmark/cuda_pec_midpoint.jl write DIR
julia --startup-file=no -t1 benchmark/cuda_pec_midpoint.jl read DIR
julia --startup-file=no -t1 benchmark/cuda_pec_midpoint.jl --cost
```
