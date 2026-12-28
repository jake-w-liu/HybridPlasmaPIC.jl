# Slab crossings at the periodic seam

With period and step one, start at 3 × 2⁻¹⁰⁸ with speed
`-nextfloat(2.0^-54)`. Rounding the unwrapped sum first placed
the marker at zero. The exact wrapped endpoint rounds to
`prevfloat(1.0)`, in the last cell. The distinction determines
which slab receives it. For a positive crossing starting at
`prevfloat(1.0)` with speed 3 × 2⁻⁵⁴ the correct residue is 2⁻⁵⁴.

[Before the correction](initial.txt), the nearest-neighbor kernel
chose the wrong cell for 145 of 1,996 negative cases with each shape.
It also lost two positive displacements per shape. The kernel now uses
the unrestricted router's residue addition at a crossing, keeping the
neighbor path's original represented displacement and half-cell limit.

On the RTX PRO 4000 Blackwell, both [CUDA.jl 6.4.1](seams641.txt)
and [CUDA.jl 6.6.0](seams6.txt) passed all 3,996
[targeted cases](seams.jl) with exact position and cell agreement.
The [randomized packing test](../route.jl) also passed its 30,980
checks on each runtime. The exact rational reference reduces the
sum by the period before it rounds. An [independent 512-bit
calculation](rounding.jl) agreed for all 26,910 coordinates and
identified 663 errors in the old rounded-sum reference. The
unchanged [long-flight controls](../../cuda_slab_rounding_2026_12_28/endpoints.jl)
covered 16,998 arbitrary endpoints and 8,192 products.

Run each Julia file separately with Julia 1.13.5, a CUDA project
containing this checkout, one Julia thread, bounds checks enabled,
`-O1` and no MPI launcher. The logs include the summary of
`test/device/cuda_slab_kernels.jl`. All physical checks used a
single device. Inter-device migration remains open.

## Large and small periodic crossings

A second defect affected the range check before wrapping. For example,
with L equal to the largest finite Float64, x equal to its predecessor
and a drift of 2¹⁰¹⁹, the sum overflows. The displacement is smaller
than half a cell on the eight-cell mesh and its periodic endpoint is
finite. A negative subnormal sum can also reduce to a normal coordinate
or to zero. The old neighbor kernel rejected both kinds of crossing
before reduction. It now validates the displacement first and checks
the coordinate after periodic reduction. A positive subnormal endpoint
still fails before writing any output.

On the same GPU [6.4.1](range230641.txt) and [6.6.0](range2306.txt)
each passed the [range test](range.jl) with CIC and TSC. Both routing
kernels agreed with exact rational endpoints. The randomized control
compared 18,000 additional residues and windings per version. The
[6.4.1](sl226641.txt) and [6.6.0](sl2266.txt) summaries cover another
392 slab, 2,266 source and 30,980 routing checks per version. These
extreme geometry tests isolate the local kernels. Distributed execution
and end-to-end field accuracy at extreme scales remain unverified.
