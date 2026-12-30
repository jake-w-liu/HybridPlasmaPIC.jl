# Three-dimensional implicit EM cold sheet

The [driver](sheet.jl) puts 31,680 mobile electrons and 31,680 fixed
positive markers in a periodic 3 × 33 × 5 mesh. Each of the 15 lines in
the second direction has 64 samples per cell per species. Coordinates
and fields use Float64. Time advances from zero to one in 16 implicit
midpoint steps of 1/16 with no further subdivision.

The solution varies along y. Before crossing, each electron labeled a
has velocity u(a) cos(t) and displacement u(a) sin(t), where
u(a) = 1/4 + 3 sin(πa/4)/8. The longitudinal electric field equals
that displacement at the particle. The density follows from the
derivative of the inverse coordinate map. At least one particle crosses
the periodic seam. The transverse fields and velocities vanish.

## Checks

The Julia driver uses the [one-dimensional discrete equations](../../support/implicit_spectral_sheet.jl)
and dense periodic derivative matrices in all three directions. At
each step it checks the work terms, uncorrected and corrected currents,
charge and fields, particle IDs, weights, tags, positions and velocities.
The maximum difference from the discrete reference must stay within
256 times the solver tolerance. That tolerance is 10⁻¹² on CPU and MPI,
64 times machine epsilon on CUDA. The Gauss, magnetic divergence and
corrected continuity residuals must each stay within 256 times machine
epsilon. The final uncorrected continuity error must exceed 10⁻⁶.
The checkpoint comparison includes the first step after restore.

A [separate Python calculation](sheet_verify.py) uses sparse cardinal
weights, a Fourier antiderivative and bisection for the continuum map.
It verifies the sign and magnitude of projection work, uncorrected
continuity errors and final RMS values in every log. Each final RMS
must be below 0.002. The [summary](r800verify.txt) includes three
warm repetitions of each backend and shape.

| Shape | Position RMS | Velocity RMS | Electric RMS | Charge RMS | Final raw continuity error |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIC | 0.00021531 | 0.00081342 | 0.00054933 | 0.00060792 | 7.216 × 10⁻⁵ |
| TSC | 0.00033633 | 0.00116943 | 0.00079596 | 0.00087953 | 1.501 × 10⁻⁶ |
| PCS | 0.00046144 | 0.00153323 | 0.00104355 | 0.00115315 | 1.572 × 10⁻⁶ |

## Measured costs

Each row gives the median wall time and cumulative Julia host allocation
for 16 steps. MPI times take the slowest rank and bytes sum across
ranks. GPU timings include device synchronization. Setup, diagnostics,
reference work and checkpoint I/O are outside the solve interval. The
logs include these other measured phases and process peak RSS. The RSS
can include earlier compilation and reference work.

| Backend | Shape | Seconds | Host MB | Passing checks per process |
| --- | --- | ---: | ---: | ---: |
| [Serial](r771cpu.txt) | CIC | 30.089 | 9,744.4 | 244 |
| [Serial](r772tsc.txt) | TSC | 25.472 | 9,786.8 | 244 |
| [Serial](r772pcs.txt) | PCS | 13.878 | 1,298.8 | 244 |
| [2 ranks](r783cic2.txt) | CIC | 26.572 | 15,581.9 | 244 |
| [4 ranks](r783cic4.txt) | CIC | 19.101 | 15,904.8 | 244 |
| [CUDA.jl 6.4.1](r772cuda641.txt) | CIC | 0.117 | 4.86 | 224 |
| [CUDA.jl 6.6.0](r772cuda6.txt) | CIC | 0.082 | 2.30 | 224 |
| [CUDA.jl 6.4.1](r778tsc641.txt) | TSC | 0.132 | 4.52 | 224 |
| [CUDA.jl 6.6.0](r778tsc6.txt) | TSC | 0.223 | 2.19 | 224 |
| [CUDA.jl 6.4.1](r778pcs641.txt) | PCS | 0.281 | 4.30 | 224 |
| [CUDA.jl 6.6.0](r778pcs6.txt) | PCS | 0.248 | 2.12 | 224 |

The runs share a Windows workstation with other workloads. Solver
controls, versions and compilation flags differ. These measurements
do not establish a CPU-to-GPU speed ratio, isolated scaling, VRAM use
or transfer counts. This geometry tests three-dimensional ownership
of a longitudinal solution. Transverse propagation, multi-node runs
and multi-GPU execution need separate evidence.

## Reproduction

The package source, extensions, project and shared reference matched
`140b71ca`. Use this driver on that checkout in prepared serial, MPI
or CUDA projects. Each process used one Julia thread and one BLAS
thread on a Core Ultra 7 265K. CUDA ran outside MPI on an RTX PRO 4000
Blackwell with driver 596.36. Serial, MPI and CUDA CIC used Julia
1.13.6. CUDA TSC and PCS used 1.13.5. The last argument is the shape
order, from 1 through 3. Use the MPI command with 2 or 4 ranks for CIC.
Run the Python reader here with the eleven data log paths as arguments
and NumPy installed.

```
julia --startup-file=no --compiled-modules=existing --threads=1,0 -O2 sheet.jl cpu 1 1
mpiexec -n 4 julia --startup-file=no --compiled-modules=existing --threads=1,0 -O2 --check-bounds=yes --heap-size-hint=1430M sheet.jl mpi 1 1
julia --startup-file=no --compiled-modules=existing --threads=1,0 -O2 sheet.jl cuda 1 1
python -B sheet_verify.py r771cpu.txt r772tsc.txt r772pcs.txt r772cuda641.txt r772cuda6.txt r778tsc641.txt r778tsc6.txt r778pcs641.txt r778pcs6.txt r783cic2.txt r783cic4.txt
```

## Second independent reduction

The [standard-library calculation](sheet_audit.py) builds cardinal
weights from truncated powers and evaluates Fourier derivatives and
antiderivatives by direct trigonometric convolution. Running
`python -B benchmark/measurements/implicit_em_sheet3d_2026_12_30/sheet_audit.py`
at the repository root [reproduced the eleven original runs](r807oracle.txt).
The 209 numerical rows cover all 16 steps and three warm endpoints
per run. The reports contain 3,540 assertions summed over the serial,
CUDA and individual MPI processes. A rank-local count includes checks
of the shared solution and cannot be interpreted as independent trials.
