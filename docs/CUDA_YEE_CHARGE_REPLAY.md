# Periodic CUDA Yee charge replay

Raw and archive writers and readers check the stored nodal charge before
publishing a file or replacing the resident state. All schemas retain closing
positions. Schemas with opening positions also allow the opening charge to
be checked after a step. At initialization both field copies must agree.
For these schemas the device also replays each fine orbit. At every
intermediate stage the host checks its stored charge against the
reconstructed positions, reusing one vector per population. Historical
Float64 classical batch records omit opening positions, so after a step the
charge check for those records covers the closing deposit only.

The host reconstructs each Float64 atomic increment with the same rounded
charge times weight, division by cell width and nodal product as the device.
It uses the floor chart for CIC and PCS, the nearest-even chart for TSC and
counts every wrapped stencil slot. It applies the same range checks, including
the zero-density PCS shortcut.

Start each node with the exact stored background and process populations in
launch order. For one population and node let $k$ be the nonzero increment
count and $D$ the exact dyadic sum. Since weights and shape coefficients are
nonnegative, $|D|$ is the sum of absolute increments for that population.
An incoming value $x$ yields an atomic result within

$$
x + D \;\pm\; \frac{k}{2^{53}-k}\bigl(|x|+|D|\bigr).
$$

This is the ordinary sequential summation bound for any atomic order.
Binary64 sums in the subnormal range are exact multiples of the smallest
quantum. Overflow cannot recover with later finite increments. The particle
limit gives $k < 2^{33}$, so both bounds increase with $x$. Evaluate them at
the incoming lower and upper endpoints with exact arithmetic. Nearest-even
conversion preserves enclosure of any representable result by monotonicity.
Discard infinite candidates. A single increment, or a pair added to zero,
has a unique rounded result and requires no summation allowance.

On [Float32 grids](CUDA_YEE_ELECTROMAGNETIC.md#float32-particles-and-fields),
both the original device scatter and the host reconstruction widen the
stored coordinates, spacing, weights, charge and background before the
first operation. They keep the Float64 accumulation through the last
population. Rounding both interval endpoints to Float32 encloses every
stored result by monotonicity. A saved zero additionally requires zero
inside the Float64 interval because the kernel rejects nonzero totals
lost during narrowing.

This check can reject a redistribution even when total charge is unchanged.
Severe cancellation can leave several values inside the bound. Passing does
not establish a particular atomic order, authenticate particles, or certify
the trajectory current.

## Exact accumulation cost

A node starts with a signed integer times a power of two. Each alignment
accepts magnitudes below 2⁷³. Two aligned terms sum to less than 2⁷⁴
in magnitude. For a bound at incoming endpoint x with exact increment
sum δ, the denominator is 2⁵³ − k. In the common binary units the
numerator has magnitude at most (|x| + |δ|) 2⁵³, strictly below 2¹²⁷
when the two inputs fit the alignment limit. The code checks the limit
before shifting or multiplying. A wider node switches to the same
arbitrary precision calculation used previously. Each path rounds once
at the same endpoints.

The [cost study](../benchmark/measurements/cuda_yee_float32_2026_12_29/bounds/README.md) includes
independent endpoint comparisons and file operations after physical steps.
At 4,096 cells the median two-endpoint Float32 batch check fell from
27.96 to 2.71 ms and from 29.62 to 0.78 MB of host allocations.
