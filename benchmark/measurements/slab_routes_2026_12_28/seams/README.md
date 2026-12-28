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
