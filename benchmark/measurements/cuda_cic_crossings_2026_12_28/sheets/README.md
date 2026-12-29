# One particle per cell on a diagonal sheet

The [plan](plan.md) separated the discretization error from agreement
with an independent solver. We retained the original continuum order
interval (1.7, 2.2), the amplitude and the 128 time steps. The six CIC
misses, fourteen proper TSC misses and four mixed-sign heat misses in the
historical tests remain failures.

## Physical NVIDIA results

Each row ran on a single RTX PRO 4000 Blackwell outside MPI, with scalar
indexing disabled. Both Float32 and Float64 ran in fresh Julia 1.13.5
processes on Windows. Each column gives the number of assertions passed.
The [reduction](comparison.txt) covers all 122 trajectories per version.

| Experiment | CUDA.jl 6.4.1 | CUDA.jl 6.6.0 |
| --- | ---: | ---: |
| Centre-loaded classical and node-loaded proper TSC in D1–3 | [498/498](r369run641.txt) | [498/498](r369run6.txt) |
| Two mobile charges with signed bins in D1–3 | [312/312](r369pairs641.txt) | [312/312](r369pairs6.txt) |
| Classical TSC from 128 to 256 cells per side in D1–2 | [42/44](r369tail641.txt) | [42/44](r369tail6.txt) |

Through 128 cells per side the classical TSC position and velocity
orders were 1.7254–1.9742. The first crossings occurred at 128.
At 256 the D1 orders fell to 1.47743 and 1.03293 in Float32, and
1.52563 and 1.02953 in Float64. D2 still passed. For proper velocity
the node-loaded TSC orders were 1.7610–2.1415 over 8–64 cells per side,
including the parallel and transverse waves. This changes the starting
positions. It leaves the earlier centre-loaded discrepancies open.

The signed experiments used CIC and TSC with opposite mobile charges,
128 cells in D1 and 16 per side in D2–3. Every marker was compared
against the independent particle calculation. The largest normalized
differences across all three experiments were 1.518 × 10⁻⁵ in Float32
and 2.301 × 10⁻¹³ in Float64. The limits were 6 × 10⁻⁵ and 10⁻⁹.
The dedicated D1 Float64 classical path reported 16 and 48 device bytes
per timed step on the two versions. Other rows reported zero. The
timings share the machine with other work.

## Why mesh refinement slows

[Replaying the archived trajectories](archive.jl) and [calculating the
force on exact trajectories](defect.jl) give separate checks of the
discrete equations and their continuum limit. For the classical
sheet put a = π sin(1)/64. At the compression node the exact density
is 1/(1 − D a). With one cell-centred CIC marker the upper weight in
the contributing plane r tends to 1/2 − a(D/2 − r). The binomial sum
uses powers r and D − r of the upper and lower weights. Its limit is

| Dimensions | CIC density | Shortfall |
| --- | --- | ---: |
| 1 | 1 + a | 0.00177966 |
| 2 | 1 + 2a + 2a² | 0.00402687 |
| 3 | 1 + 3a + 6a² + 6a³ | 0.00686755 |

This local density error persists on the exact sheet. In the reduced
Float64 calculation the CIC trajectory errors fell at orders
0.99980–0.99994 from 4,096 to 8,192 planes when compared at the same
Verlet times. Interpolating the exact Eulerian field at 8,192 planes
accounted for at most 0.067% of the total peak error. The local density
limit alone gives no lower bound on the trajectory error.

[Independent checks](recheck.txt) and a [second replay](r371independent.txt)
each passed 1,106 assertions, including the archived failures. In a
separate [public CPU calculation](r372cpu.txt) two of 120 assertions
failed at the same Float32 threshold in D1. The classical CIC single
and TSC pair errors were 6.68705 × 10⁻⁵ and 6.22963 × 10⁻⁵. Carrying the
[drift rounding error](cpu_drift.jl) between steps in the experiment
reduced them to 3.82378 × 10⁻⁶ and 4.04966 × 10⁻⁶. These latter values
describe the experimental update. The [public compensated CPU
policy](cpu/README.md) subsequently reproduced them and passed
120/120 checks at the original limits. The native drift still
reproduces both misses.

## Reproduction

Use the sources at `1b69fcf3` and the scripts and historical records
in this checkout. Set OPENBLAS_NUM_THREADS to 1. Use Julia with
`--startup-file=no --threads=1,0 --check-bounds=yes -O1` and a project
pointing to the exported sources. Use a fresh process for each command.

* Run [device.jl](device.jl) without arguments, then with `--pairs`
  and with `--tail` on each CUDA.jl version. The last command exits
  with a test failure on each version. Use `python -B compare.py`
  in this directory to reduce the six saved logs.
* Run [recheck.jl](recheck.jl) and [cpu_actual.jl](cpu_actual.jl)
  with the host project, outside MPI. The independent replay used
  `801f77c6`. The second replay used the subsequent source with the
  P38 geometry changes. The CPU comparison failed twice in both
  [the independent run](cpu_actual_recheck.txt) and the rerun.
