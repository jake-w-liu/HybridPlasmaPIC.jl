# Neutral cells with widely separated length scales

On a 3 × 3 × 3 grid put a stationary unit charge at every node and
set its weight to the exact cell volume rounded to the field precision.
With CIC, the number density is one and the electric field is zero.
For the electrostatic case a uniform −1 charge density cancels the
particles. The hybrid case uses cold isothermal electrons.

For Float32 let h = 2⁷⁵ and l = 1/h. A cell with sides 1.5l, l and h
has volume 1.5l. Its first area rounds to the smallest subnormal,
and multiplying that by h gives 2l. Reversing the axes avoids that
33% error. Two long sides instead overflow the intermediate area.
For Float64 use h = 2⁵³⁸. The constructor now computes the volume
from the exact represented widths when the first product leaves
normal range. The usual product is unchanged on normal areas.

In the Poisson kernel, the component for wave vector (h,l) in the
weak direction has magnitude l/(h²+l²). For the Float64 profile it
rounds to zero in isolation. A Fourier input of 2⁷⁰⁰ produces a
normal field of magnitude 2⁻⁹¹⁴. Combining exponents after the
source enters the product recovers it. A zero source gives zero.
A lost or subnormal field from a nonzero component still fails.

## Checks

Run [cuda_cartesian_scale.jl](../../../test/device/cuda_cartesian_scale.jl)
in each physical test environment. The paired runs used Julia 1.13.5,
one Julia and BLAS thread, startup disabled, bounds checks, optimization
level one and a 1 GB heap hint on an RTX PRO 4000 Blackwell outside MPI.

| Source and check | Passed | Failed | Errored |
| --- | ---: | ---: | ---: |
| [Before, lattice](gb326before.txt) | 74 | 6 | 13 |
| [Area fix alone, lattice](gb328lattice641.txt) | 132 | 0 | 6 |
| [Before, separate Poisson kernel](gb329red641.txt) | 52 | 44 | 0 |
| [Both repairs, 6.4.1](gb329test641.txt) | 264 | 0 | 0 |
| [Both repairs, 6.6.0](gb329test6.txt) | 264 | 0 | 0 |

The failing runs used CUDA.jl 6.4.1. The original source was
`f3350347` with the rational-input correction from `5f2353e4`.
The paired source used `8a9ea8bf` with that correction, the concurrent
implicit solver work and the repairs above. The 168 lattice checks
exercise construction, initialization and an interval in both orders
of each spacing vector. The 96 kernel checks vary component, sign and
exponent, and check the first failing status for lost fields. Both
test groups run in the physical suite.
