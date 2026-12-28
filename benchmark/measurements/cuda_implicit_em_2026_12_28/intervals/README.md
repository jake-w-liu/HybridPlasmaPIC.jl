# Prescribed intervals and small signals in implicit Maxwell PIC

On odd periodic grids, `variable_dt=true` admits a prescribed sequence
of positive intervals. The fixed policy remains the default. For each
represented duration the solver reconstructs the half kicks and
relaxation from the fixed inventory. It stores the opening clock,
prior count and actual duration for replay. The bounds on earlier
times use repeated extremal durations. Only the last interval is
reconstructed. The file cannot prove a complete earlier schedule.

## Separate physical-space calculation

[The dense solver](dense.jl) constructs odd-grid derivative matrices
from sines, the charge lift from a pseudoinverse and a six-component
field system from the two midpoint curl equations. It evaluates CIC,
TSC and PCS weights and solves the coupled midpoint equations by
iteration. Each check starts from the recorded physical opening.
It compares positions, velocities, both fields, raw and constrained
currents and five work terms for three intervals with one mobile
and one fixed population.

The twelve configurations span D1–3, both clock policies and both
precisions. Each release gave the following upper bounds on observed
errors in units of the storage epsilon. The limit was 96.

| Precision | Velocity | Position | E | B | Raw J | hJ | Work |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Float32 | 1.452 | 0.057 | 0.0313 | 0.0221 | 0.197 | 0.0148 | 0.0478 |
| Float64 | 21.976 | 4.000 | 0.227 | 0.125 | 1.954 | 0.178 | 0.952 |

The first run of the formatted driver failed because the formatter
joined two block rows in a matrix literal. The driver now constructs
both rows explicitly and checks all 36 matrix dimensions. The 372
dense checks passed. [Additional checks](extras.jl) passed 389
assertions and compared 4,620 integer-bin mean quotients with a
high-precision reference. Live GPU memory stayed at 13,676 bytes for
the small Float32 replay and 15,344 bytes for Float64 at every
sample. This is storage reported by CUDA.jl within one process.

## Wave phase and clocks

[The unequal-step study](wave.jl) uses repeated h, 3h pairs ending
at time one, with two, four and eight cycles. The midpoint phase
increment is 2 atan(ωΔt/2). Against the continuous wave, electric,
magnetic and velocity orders ranged from 1.9380 to 1.9839. The
largest errors against the summed discrete phase were 7.46 × 10⁻⁷
in Float32 and 1.09 × 10⁻¹² in Float64. Relative energy drift
stayed below 2.97 × 10⁻⁸ and 8.55 × 10⁻¹⁵ respectively. The test
rejects substituting a uniform step of the same mean duration.

## Physical runs

These are one-device results on an RTX PRO 4000 Blackwell under
Julia 1.13.5. The test tree was `5f2353e4` plus the volume repair
from `fcedd568` and this spectral implicit change. Use a matching
developed project from the root of that tree, one Julia and BLAS
thread, `--startup-file=no --threads=1,0 -O1 --check-bounds=yes --heap-size-hint=1G`,
and no MPI launcher.

| Driver | CUDA.jl 6.4.1 | CUDA.jl 6.6.0 |
| --- | ---: | ---: |
| [checks.jl](checks.jl) | [3,710](mp330checks641.txt) | [3,710](mp330checks6.txt) |
| [independent.jl](independent.jl) | [761](mp341dense641.txt) | [761](mp341dense6.txt) |
| [Cell volume and Poisson](../../../../test/device/cuda_cartesian_scale.jl) | [264](mp330volume641.txt) | [264](mp330volume6.txt) |
| Historical readers, schemas 1 and 2 | [504](mp330old641.txt) | [504](mp330old6.txt) |
| Current writers, schemas 3 and 4 | [216](mp330write641.txt) | [216](mp330write6.txt) |
| Current readers, schemas 3 and 4 | [504](mp330read641.txt) | [504](mp330read6.txt) |

The [restart driver](restart.jl) accepts `write DIR3 DIR4 3` and
`read DIR3 DIR4 3` in fresh processes on opposite releases. Supply
new directories per writer. Use `read DIR1 DIR2 1` for the original
[historical wave writers](../response/README.md#verification-and-compatibility).
Each schema and direction tests 36 file restores at the initial state
and after one and two intervals. Both formats must restore to changed
counts, preserve the state at zero duration and reproduce the next
step. Variable files exercise 1/10, 3/16 and 1/7. The comparison
validates both CUDA and cuFFT version fields separately before
requiring exact agreement of the other state.

## Residency and cost

The two-trial uniform oscillation used 94 kernels and 4,040 bytes
of transfers on every grid, with zero measured device allocation
after warmup. This matches the earlier transfer volume. Host
allocation increased slightly. Each cell gives the [preceding](../response/README.md)
and current medians per interval.

| CUDA.jl | Precision | 9³ ms | 17³ ms | 33³ ms | 33³ host bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| 6.4.1 | Float32 | 2.35 → 2.98 | 15.28 → 10.29 | 11.90 → 18.56 | 161,663 → 164,111 |
| 6.4.1 | Float64 | 2.41 → 2.51 | 10.31 → 11.09 | 14.74 → 19.42 | 159,599 → 162,319 |
| 6.6.0 | Float32 | 2.29 → 3.02 | 12.87 → 17.50 | 10.48 → 15.63 | 80,031 → 81,023 |
| 6.6.0 | Float64 | 2.21 → 18.35 | 8.41 → 51.44 | 11.17 → 12.25 | 77,967 → 79,247 |

The largest changes were on the smaller Float64 grids on CUDA.jl
6.6.0. The device and host were shared. These runs cannot attribute
the regressions to any particular kernel. Throughput and scaling
remain open.
