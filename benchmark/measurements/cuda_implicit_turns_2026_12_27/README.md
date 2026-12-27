# Periodic implicit orbits spanning multiple turns

Julia 1.13.5 ran one thread per process on Windows and the RTX PRO 4000
Blackwell, driver 596.36. The base tree was `952e752f` with the
multi-period CUDA changes in this revision. CUDA.jl 6.4.1 and 6.6.0
used separate projects and physical cuFFT. Scalar indexing was disabled.

The [bounds-checked run on 6.4.1](mutest1.txt) passed 401 checks.
The [implicit device group on 6.6.0](mut26.txt) passed all 1,526 checks.
In a uniform beam, biasing the mean electric field by minus half the
signed distance makes the midpoint field zero. Endpoints and velocities
were unchanged at 2, 3, 64 and 65,536 turns in both directions. The
integrated longitudinal current retained the full winding. Increasing
the speed one ulp above the two-period limit rejected the step and
preserved the old state. Mixed charged runs covered fixed and varying
intervals, proper momentum and fixed nodal charge. They also exercised
changed marker counts, altered impulse and changed period budgets.

The [independent quadrature on 6.6.0](musci1.txt) splits each lifted
trajectory at every integer cell and uses two Gauss points per segment
to integrate the cubic nodal and quadratic face weights. The weight
function uses distances to the grid nodes. The GPU instead sums complete
periods analytically. With six and nine cells, both travel directions
and both kinematic laws, all 48 checks passed. Across all three current
components the largest absolute difference was 3.04 × 10⁻¹⁸.
The largest absolute energy defect in these eight low-density tests was
8.87 × 10⁻¹⁶.

A unit-density cold beam with initial speed ±12 and period one
advances to time 1 in 4, 8, 16 or 32 steps. The phase of the discrete
oscillator is 2N atan(1/(2N)). The field error relative to the continuous
oscillator gave orders 1.994–2.000. All 34 checks passed. The
[one-period comparison on 6.4.1](mulegacy1.txt) passed its original
52 checks.

A fresh [6.6.0 reader](murd.txt) loaded the [6.4.1 writer](muwr.txt)
at steps 0, 1 and 2. Each of eight schemas used both raw and archive
files. The 240 checks include the prior snapshot, the following
step and the new runtime. The full phase including the work receipt
matched after replacing reader runtime provenance.

## Effect of the budget

The [paired cost run](mucost1.txt) on CUDA.jl 6.4.1 used eight markers
per cell. With initial speed 20L and h = 1/8, the opening trial travels
2.5 periods. Each timing follows three warm steps, then reports
the median of 12 synchronized steps. The second pair reverses the order.
Other workstation processes were active.

| Cells | Pair | Step ms at 4 / 65,536 | Host bytes at 4 / 65,536 |
| --- | ---: | ---: | ---: |
| 16 | 1 | 11.106 / 11.091 | 295744 / 296176 |
| 16 | 2 | 9.540 / 9.727 | 295736 / 296184 |
| 64 | 1 | 21.021 / 21.197 | 304056 / 304568 |
| 64 | 2 | 19.420 / 20.857 | 304056 / 304504 |

The budget rose by a factor of 16,384 with no extra device workspace.
The median allocation was 304 device bytes per step. Each CUPTI trace
had 38 scalar downloads, 40 three-word status downloads, one eight-byte
upload and three internal copies of the opening velocities. Each internal
copy was 1,024 or 4,096 bytes. Process peak RSS including compilation
was 1,646,968,832 bytes. All 48 service checks passed. Substantial
cost remains in traversing the opening bins when the mesh grows.

## Reproduction

Run the following commands outside MPI in PowerShell. Use a new path
for DIR. The same syntax works on other shells with the corresponding
environment variable assignment.

```powershell
julia --startup-file=no -t1 --check-bounds=yes --project=cuda641 test/runtests.jl device/cuda_implicit_yee_em_turns
julia --startup-file=no -t1 --project=cuda6 test/runtests.jl device/cuda_implicit_yee_em
julia --startup-file=no -t1 --project=cuda6 benchmark/cuda_implicit_multicell.jl --turns
julia --startup-file=no -t1 --project=cuda641 benchmark/cuda_implicit_multicell.jl
julia --startup-file=no -t1 --project=cuda641 benchmark/cuda_implicit_multicell.jl --turn-cost
$env:HPIC_CUDA_IMPLICIT_TURNS = '1'
julia --startup-file=no -t1 --project=cuda641 benchmark/cuda_implicit_restart.jl write DIR
julia --startup-file=no -t1 --project=cuda6 benchmark/cuda_implicit_restart.jl read DIR
```
