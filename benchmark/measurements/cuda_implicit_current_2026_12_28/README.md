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

## Variable duration check

On a live variable clock, checking all earlier coefficients by binary
search is unnecessary when a safe interval brackets the opening time.
With sufficient range on every coefficient, repeating half and twice
the reference duration bounds the represented schedule. The test
uses the monotonicity of rounded addition. The general search remains
in use outside that bracket and in detached checkpoint reads.

The [6.4.1](fast78t641.txt) and [6.6.0](fast78t6.txt) suites each
passed 455 clock and restart checks. These trials include the additional
check of both gathered magnetic products. They predate the normalized
Gauss admission correction. Each candidate reproduced the original four
ordinary waves, including the next steps. For alternating steps, median
host allocations fell by 4,328 to 4,880 bytes relative to the first
revision. The largest fixed-step time increase was 5.06 to 6.19 ms.
The timings do not establish a general speedup.

| CUDA.jl | Nodes | Fixed ms | Variable ms | Fixed bytes | Variable bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| [6.4.1](pc78fast641.txt) | 256 | 6.19 | 5.07 | 219,104 | 194,080 |
| 6.4.1 | 4,096 | 6.17 | 5.40 | 272,152 | 246,760 |
| [6.6.0](pc78fast6.txt) | 256 | 4.72 | 4.02 | 86,104 | 79,128 |
| 6.6.0 | 4,096 | 4.85 | 4.79 | 97,448 | 90,248 |

## Product cancellation and conducting intervals

A fresh audit set a test particle at x = 2.5 with transverse velocity
(1/4, 1/4). Two large magnetic samples of opposite sign concealed a
small change in the weighted Bz. Although both field checks passed,
subtracting the magnetic products gave a defect of 8.73 × 10⁻¹¹
against a 1.01 × 10⁻¹¹ limit. The new acceptance check retains the
intervals of the gathered fields through both products. The original
scalar check remains. The experiment now rejects the first iterate
and preserves the endpoint. Its exact equilibrium control still passes.

At a conducting wall a variable fine interval one float below twice the
smallest normal rounded up when halved. The step could pass but its
clock could no longer be restored after two or three steps. The
constructor and the variable update now compare before halving. Both
the one- and two-subcycle cases accept the minimum, reject the shorter
interval and preserve state on a failed restore.

The [CUDA.jl 6.4.1](bounds82641.txt) and [6.6.0](bounds826.txt) runs on
the first revision with both corrections each passed 3,894 checks.
These focused runs preceded the separate normalized Gauss check.

## Gauss receipt at a rounding boundary

With an alternating background of amplitude 1.01541 and initial mean
field 2²⁰, the absolute residual equaled the rounded local threshold.
Its normalized value, 7.1906842987067345 × 10⁻¹², exceeded the restart
bound by one ulp. The [earlier solver](gauss_before.txt) allowed a step
but refused the resulting snapshot and save. The repair enforces both
bounds at admission. Independent [CUDA.jl 6.4.1](gauss_fixed641.txt)
and [6.6.0](gauss_fixed660.txt) tests rejected the smaller bound and
continued exactly at equality. The test checks the unrounded inequality
with BigFloat.

## Force from endpoint means

The [probe](endpoints.jl) reconstructs the actual balance from the
represented endpoints in BigFloat. Run it in the project root with
the CUDA extension active on one NVIDIA device. The [original](endpoint_before.txt)
and [revised](endpoint_after.txt) probes ran outside MPI in CUDA.jl
6.6.0 and Julia 1.13.5 with one Julia and one BLAS thread. The original
production files matched `1aab6da7`.

With Bᵧ = B𝓏 = 2³⁰, one Faraday update changes the central B𝓏 by a
single spacing. Its rounded midpoint equals the opening value. At
x = 5/2 the three face weights are (1,6,1)/8. The magnetic product
difference lost 3/8 of that spacing, giving a classical Lorentz defect
of 8.94 × 10⁻⁸ against a limit of 1.01 × 10⁻¹¹. The proper momentum
case gave 8.09 × 10⁻⁸. The single- and multi-cell kernels now also
enclose the means before interpolation. Each refused the first trial
and preserved the previous state. All four equilibria passed.

## Gauss and continuity from stored values

For alternating charge 1.1 and spacing 0.625 the reported Gauss
residual was zero. The exact product differed from the field jump by
2⁻⁵⁴. The solver now refuses this initialization at 2 × 10⁻²³ and
accepts it at 2 × 10⁻¹³. A second example with spacing 13/16 and
mean field 2¹⁷ exceeded the default tolerance by a factor 1.00000179.
It also fails before publication. The GPU bounds both terms in each
local balance, rounds down the tolerance using the lower bound for
the scale, and rounds up the defect. The saved normalized residuals
have their previous meaning.

The [minimum](endpoint85t641.txt) and [current](endpoint85t6.txt) CUDA
projects each passed 4,067 checks with `test/runtests.jl device/cuda_implicit
device/cuda_pec_midpoint`, including the new production tests.

At `bef7f143`, the CUDA solver files used in the tests also repeated
the eight historical comparisons in `cost.jl` on [6.4.1](endpoint85cost641.txt)
and [6.6.0](endpoint85cost6.txt). Each run restores the older waves
and compares the next state exactly. The four medians on 6.4.1 ranged
from 4.63 to 6.83 ms and the four on 6.6.0 from 4.87 to 5.96 ms.
Relative to the earlier variable-clock measurements above, the host
allocation medians increased by 1,512–8,040 bytes per step. The largest
elapsed ratio was 1.42 for a variable 256-cell case on 6.6.0.
The comparisons include all intervening changes to the solver.
