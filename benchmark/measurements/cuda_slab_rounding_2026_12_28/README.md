# Winding and cell ownership at a slab boundary

The direct CUDA router first divides the exact binary displacement by
the period and rounds its remainder. Computing the distance to the
seam from the smaller operand can round twice. With period and interval
one, opening position 3 × 2⁻¹⁰⁸ and velocity −nextfloat(2⁻⁵⁴), the
[old device result](wrap_before.txt) gave coordinate zero, winding zero
and cell one. The exact wrapped point rounds to the predecessor of one,
with winding −1 and cell sixteen. A separate positive crossing
from the predecessor of 1/4 with velocity 7/8 reached cell three
instead of cell two.

For a positive crossing the larger of the opening position and the
displacement remainder is at least half the period. Subtracting it
from the period is exact. For negative crossings the device either
uses the same exact subtraction or carries the error of the two
differences through a rounding tie.

The [physical endpoint test](endpoints.jl) first sets the interval
to one and uses rational arithmetic for the entire displacement.
In 16,998 cases the original kernel missed 1,752 endpoints, including
145 winding errors. The [corrected run](wrap_after.txt) had zero
mismatches. A second sweep varies the interval and uses the specified
single rounding of the displacement remainder. It covers 8,192 more
cases, including 2,033 where a native multiplication overflows.
Both [6.4.1](slab74wrap641.txt) and [6.6.0](slab74wrap6.txt) agreed
with the two references throughout.

The electrostatic and slab groups passed all 1,004 checks on
[6.4.1](slab74suite641.txt) and [6.6.0](slab74suite6.txt), including
CIC and TSC destinations, signed winding and the earlier birth limits.
These tests launched physical kernels on one RTX PRO 4000 outside MPI.
They do not qualify transfers between separate GPUs.

Run from the repository root with MPI and CUDA in the active Julia
1.13.5 project, one Julia thread and one BLAS thread.

```text
julia --startup-file=no -t1 benchmark/measurements/cuda_slab_rounding_2026_12_28/endpoints.jl
julia --startup-file=no -t1 test/runtests.jl device/cuda_electrostatic.jl device/cuda_slab_kernels.jl
```
