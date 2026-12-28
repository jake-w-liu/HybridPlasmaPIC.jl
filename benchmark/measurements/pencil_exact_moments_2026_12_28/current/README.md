# Weak longitudinal currents on CPU pencils

A small integrated continuity defect can coexist with a large
current error. On a 9³ unit mesh, a uniform sheet with velocity v
moves from x = 0 toward x = 1. For h = 32 times the least normal
Float32 value and v = 10⁻⁵, the density gain at x = 1 is subnormal.
The decrease at x = 0 rounds away. Write r for the represented
gain divided by h. At node x the longitudinal current is

```text
v/9 − r/π Σ sin(2π m (x−1)/9)/m       m = 1, …, 4
```

Its divergence is r/9 minus r at x = 1, and r/9 elsewhere. The
[direct sine sum](plane.jl) uses the raw mean current and the
represented rate independently of the solver's spectral projection.

| Two-rank result | Maximum current error / r | Maximum divergence error / r |
| --- | ---: | ---: |
| [Original normalization](mp201before.txt) | 0.341427 | 0.378686 |
| [Initial implicit fix](mp201after.txt) | 6.8221 × 10⁻⁸ | 7.9591 × 10⁻⁸ |
| [Shared correction](mp207plane2.txt) | 6.8221 × 10⁻⁸ | 7.9591 × 10⁻⁸ |

The two short logs contain the single comparison above. Their columns
are type, side length, interval, speed, rate, divergence error divided
by rate, current error divided by rate and integrated continuity.
The baseline used `d26b547e`. The original integrated defect of
1.1 × 10⁻⁴⁴ did not expose the error in the rate.

## Additional cases

The first correction selected a binary shift from the peak change
when the change or the interval was tiny. A second review found
that a large steady density or an independent transverse flow could
erase even a normal increment. The explicit solver also used the
original normalization. The shared correction scales the interval
and the density change by the same power of two, reserving transform
headroom. It measures the change in an existing maximum reduction.
The explicit model retains its original finite gain requirement.

[Forty steps and checkpoint round trips](mp207response2.txt)
on two local ranks tested explicit and implicit updates, both
precisions, stationary charge and transverse flow. All accepted.
The largest current error was below 0.954 times ε times the represented
rate. The [driver](response.jl) also checks every restored field and
a zero-duration continuation. The separate sine series checks passed
68 times per rank on [two](mp207plane2.txt) and [four](mp207plane4.txt)
ranks. Parallel stdout can split a summary across lines.

| Tests summed over ranks | 2 | 4 | 8 |
| --- | ---: | ---: | ---: |
| Initial implicit fix | [1,675](mp201impl2.txt) | [3,147](mp201impl4.txt) | [6,091](mp201impl8.txt) |
| Final implicit suite | [1,727](mp207impl2.txt) | [3,251](mp207impl4.txt) | [6,299](mp207impl8.txt) |
| Explicit suite | | [1,309](mp207exp4.txt) | |

The original four-rank [explicit checks](mp201exp4.txt) and
[two](mp201plane2.txt) and [four](mp201plane4.txt) rank plane checks
also passed during the first repair. The [moment measurements](moments.md)
cover the separate storage change.

Use a Julia 1.13.5 environment with this checkout, MPI, PencilArrays
and PencilFFTs and a single BLAS thread per process. From the repository
root, run the two drivers on the same Windows host with MS-MPI.

```text
mpiexec -n 2 julia --startup-file=no --project --threads=1,0 --heap-size-hint=1G -O1 --check-bounds=yes benchmark/measurements/pencil_exact_moments_2026_12_28/current/response.jl
mpiexec -n 2 julia --startup-file=no --project --threads=1,0 --heap-size-hint=1G -O1 --check-bounds=yes benchmark/measurements/pencil_exact_moments_2026_12_28/current/plane.jl
```

Repeat the second command with four ranks. These results cover one
workstation. Multi-node communication and device decomposition remain
open.
