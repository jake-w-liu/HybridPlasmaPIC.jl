# Signed orbit currents and the implicit Yee gather

Two opposing transverse currents can hide a third contribution of
1/32 or −1/16. In a separate case, cancellation in the magnetic gather
hid a Lorentz residual of 0.1875. The first revision adds a signed-bin
retry for the current and bounds each field gather. The host receives
two extra Int64 status words to locate the retry region. The ordinary
path uses existing field buffers. A second audit found an additional
case of cancellation between the two magnetic products even after the
individual field checks. The first revision alone leaves that case open.

The [CUDA 6.4.1](curr78641.txt) and [CUDA 6.6.0](curr786.txt) focused
suites each passed 3,841 checks on Julia 1.13.5 and an RTX PRO 4000
Blackwell outside MPI. They cover the implicit periodic solver, long
orbits, fixed charge, variable schedules and the conducting midpoint
solver. The interval controls include a missing earlier duration that
would have made the response or electric coefficient unrepresentable.

## Wave and continuation

Use a project containing CUDA and the corresponding checkout. From each
repository root, run `cost.jl` by absolute path. Give both processes
the same output directory. The first creates the directory. Repeat
with a new directory for each CUDA version.

```sh
julia --startup-file=no --threads=1 --project=. "$script" before "$dir"
julia --startup-file=no --threads=1 --project=. "$script" after "$dir"
```

The parent uses the solver at `26fcd4cc`. The first candidate uses the
current retry, individual field bounds and schedule checks. A periodic
transverse wave has one marker per cell. Fixed steps use 1/8. Variable
steps alternate 1/16 and 1/8. After ten warm steps the median covers
31 more. All four configurations per runtime reproduced the prior
checkpoint and the next step exactly. These timings on the shared GPU
do not isolate thermal or scheduling effects.

| CUDA.jl | Nodes | Steps | Parent ms | First revision ms | Parent host bytes | First revision host bytes |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [6.4.1](pc78before641.txt) | 256 | fixed | 4.52 | [5.06](pc78first641.txt) | 214,920 | 219,048 |
| 6.4.1 | 256 | variable | 5.21 | 5.18 | 190,656 | 198,408 |
| 6.4.1 | 4,096 | fixed | 5.48 | 6.56 | 267,944 | 272,088 |
| 6.4.1 | 4,096 | variable | 5.24 | 5.42 | 243,304 | 251,240 |
| [6.6.0](pc78before6.txt) | 256 | fixed | 6.39 | [4.52](pc78first6.txt) | 84,104 | 85,272 |
| 6.6.0 | 256 | variable | 4.16 | 4.12 | 77,920 | 84,008 |
| 6.6.0 | 4,096 | fixed | 5.24 | 5.15 | 96,280 | 98,136 |
| 6.6.0 | 4,096 | variable | 4.73 | 4.83 | 91,112 | 95,016 |

A separate 256-node run with eleven timed steps on CUDA 6.6.0 measured
4.63 to 4.65 ms for fixed steps and 4.47 to 10.06 ms for variable
steps. The latter exceeded the 1.5× screen. The larger time did not
recur here. All eight comparisons showed higher host allocations.
