# Self pairs constrain missing cross visits

For a self-active population a cell with r ≥ 2 rows supplies
floor(r/2) units of U = P − 2T, where P counts self pair events and T
counts triplets. The cell contributes 2U + T rows. It holds at most
floor(n/2) units for population size n. Thus at least ceil(U/c) cells
are needed for capacity c equal to the larger of the two active bounds.
At least T cells are needed too. Subtract their maximum from 2U + T to
bound the surplus beyond one row per occupied cell. This bound increases
or stays constant with each additional unit or triplet, including those
from unobserved third populations. Zero capacity means zero surplus.

With two cells and two rows per species, both self-active, each lost
overlap costs at least one self pair. If just one species stays together
there is one match and one self pair. In every other configuration both
counts are even. Without other self pairs the two accumulated parities
must coincide. Cyclic visits are always even. For example, after five
intervals with three self pairs the only matched totals are seven and nine.

## Verification

Run [two.jl](two.jl) with `b1ee3b0e:ext/device_es_cross_reuse.jl`
beside it as b1ee.jl, from the repository root. Julia 1.13.5 used
`--startup-file=no --threads=1,0 -O1 --check-bounds=yes`. In the
[full enumeration](hs170exact.txt) through 24 prior intervals, the
revised inventory agreed on all 41,648 totals, including the 11,048
attainable ones. The earlier code also admitted 9,160 impossible matched
and 2,150 impossible cyclic totals. A further 98 controls used
4,294,967,294 prior intervals. These exact results apply to two active
two-row species in two cells. For general long histories the inventory
still supplies necessary conditions.

[The device runner](device.jl) passed 5,045 checks on both
[CUDA.jl 6.4.1](hs170641.txt) and [6.6.0](hs1706.txt) on the RTX PRO
4000 outside MPI. This count includes cuda_host, the resident collision
suite and the combined bath and Coulomb suite. A six-step trajectory
checks refusal of invalid earlier visits during reload, live step and
archive publication without mutating accepted results.

The [earlier study](../README.md) drivers also passed on the revised
source. See [enumerate-combined after](hv1700.txt), [more-combined](hv1701.txt),
[stress-combined](hv1702.txt), [enum-long-combined](hv1703.txt) and
[bench-combined](hv1704.txt). Their comparison source remains 144434c8.
