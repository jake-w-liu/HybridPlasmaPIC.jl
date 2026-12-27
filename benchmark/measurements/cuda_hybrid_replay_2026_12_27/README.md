# CUDA hybrid replay of small species moments

The [diagnostic](replay.jl) places a main population of unit charge
and weight at each unit-volume node of a four-cell line or 4 × 4 plane.
The second species has one marker at the origin. A raw checkpoint
changes its weight or transverse speed from zero to a small normal
value. For the speed probe the main population moves at unit speed
and the second marker has unit weight. Isothermal temperature and
magnetic field vanish. Resistive mixtures use η = 1/16 and all cases
use h = 1/32.

Let μ be the smallest normal number in the grid precision. A charge of
1/8 multiplying μ produces μ/8, and a charge of 2⁻⁷⁰ multiplying 2⁶⁵μ
produces μ/32. Both results are subnormal. The optional ratio case
uses q = 1/8 and weight 8μ, giving normal q w but subnormal q² w.
The other population rounds the tiny contribution out of the total.

On Julia 1.13.5, CUDA.jl 6.6.0 and the RTX PRO 4000 Blackwell, the
[old reader](before-6.6.0.txt) at `1a3051e2` accepted and re-saved 13
of 21 files even though initialization and advancement rejected the same
inputs. The Float64 deposition checks already rejected the eight cases
that use very small marker values with q = 1/8.

The [regression](../../../test/device/cuda_cartesian.jl) checks each of
the three products at μ and μ/32 and exercises both flux signs. Two
extra inactive rows give a nonzero atomic order bound, so the Float64
cases can cross the normal boundary at one endpoint of a valid interval.
They must round-trip exactly.
The invalid cases must fail forward initialization, refuse a damaged
file without changing the destination and refuse a fresh save without
creating the target file.

## Device verification

The [corrected 6.6.0 run](after-6.6.0.txt) rejected all 21 raw files in
the appropriate charge or initial velocity replay. It passed the 72
new checks and 144 neighboring assertions on mixed and single-species
friction, as well as 1,080 scaled drift assertions and the 96 three-species
round trips described in the [co-motion comparison](../cuda_mixed_slip_2026_12_27/README.md).
All six legacy files from that comparison restored their original fields
and friction and advanced successfully.

The [6.4.1 run](after-6.4.1.txt) repeated those checks, ran 63 explicit
assertions on the 21 diagnostic cases and passed 51 more checks on
CIC, TSC, PCS and NGP unprimed checkpoint and archive sources, including
cancellation beyond the unsigned Float64 sum range. The 6.6.0 run
printed the corresponding outcomes before those 63 assertions were
added to the diagnostic.

Run `julia --startup-file=no --threads=1,0 --project=CUDA_PROJECT replay.jl`
from this directory to repeat the invalid-input checks. From the repo
root, `julia --startup-file=no --threads=1,0 --project=CUDA_PROJECT test/runtests.jl device/cuda_cartesian device/cuda_hybrid`
includes the boundary checks and neighboring tests.

## Paired cost

The [same driver](../cuda_mixed_slip_2026_12_27/costs.jl) loaded the
sources at `1a3051e2` and the correction with distinct package
identifiers in one Julia process. CUDA.jl 6.4.1 ran on a shared RTX PRO
4000 Blackwell. The 64 × 64 Float32 grid contained 16,384 markers.
The [measurements](costs-6.4.1.txt) alternate the order of original
and corrected calls over four blocks of eleven synchronized pairs per
operation after three warm-up pairs. Times are in microseconds in the
log. Each paired ratio divides corrected time by original time.

| Flow | Operation | Original median ms | Corrected median ms | Median paired ratio | Paired 25th–75th percentiles |
|---|---|---:|---:|---:|---:|
| Common | Step | 24.72 | 26.45 | 1.028 | 0.944–1.135 |
| Common | Initial restore | 5.72 | 5.83 | 1.035 | 0.945–1.110 |
| Common | Primed restore | 4.94 | 5.05 | 1.012 | 0.929–1.074 |
| Counterflow | Step | 21.46 | 21.52 | 1.014 | 0.868–1.169 |
| Counterflow | Initial restore | 4.99 | 4.34 | 1.019 | 0.852–1.088 |
| Counterflow | Primed restore | 4.06 | 3.85 | 0.966 | 0.865–1.051 |

The middle half of each ratio distribution includes one. Other GPU
jobs were active and the timing differences are inconclusive. The
change affects checkpoint replay only. Step timings provide a control.

Before and after, all samples allocated 1,408 device bytes for a step,
1,998,936 for initial restore and 1,900,608 for primed restore. Median
host allocation for restores changed by at most 48 bytes. Each traced
restore uploaded 1,048,584 bytes in 45 copies. Initial restore downloaded
1,296 bytes in 15 copies and primed restore downloaded 1,272 bytes in 14.
Traced steps uploaded eight bytes once. Common motion downloaded 2,184
bytes in 121 calls and counterflow downloaded 2,232 bytes in 123 calls.
