# A positive position whose cell coordinate rounds to zero

On the grid with spacing 2¹⁰⁰, a marker at 2⁻¹⁰⁰⁰ has a positive
but unrepresentable binary64 cell coordinate. At weight 2⁹⁷⁰ the
neighboring CIC contribution is still a normal number. It is 2⁻¹³⁰
in conductor nodal charge or 2⁻²³⁰ in periodic charge density.
Treating the coordinate as exactly zero drops this contribution.

The [native tests](../../../../../test/device/cuda_yee_geometry.jl)
check the refusal on the device and on replay, including both file
formats. A genuine zero and the smallest normal quotient remain
admissible. Older files with an unresolved position can require
recomputation. The [additional range checks](independent_range.jl)
cover the final position of explicit and implicit plate trajectories,
rejected writes and damaged restores, and the side of the final
periodic face.

## Independent wave and work checks

[The oscillator](fresh.jl) uses two corrected stages per step and a
uniform residual density of 1/4 on 17 cells. For N steps to time
one, the transverse electric field divided by its initial value is
cos(4N asin(1/(4N))). Errors against cos(1) fell by factors of
4.024 and 4.006 in Float64 and 4.024 and 4.007 in Float32. The
test recomputes both fine-step source works in exact rational
arithmetic. A separate vacuum check exercises discrete dispersion
and modified energy on 7, 11, 17 and 32 cells.

CUPTI recorded 664 bytes to the host in 33 or 34 copies with no
single download larger than 24 bytes, plus an eight-byte upload.
The addresses of the owned device arrays stayed fixed. This is
a short uniform trajectory on one RTX PRO 4000 Blackwell.

| Physical runtime | Wave and range | Adjacent device tests | Cross-version reader |
| --- | ---: | ---: | ---: |
| CUDA.jl 6.4.1 | [163](r494wave641.txt) | [2,130](r494test641.txt) | [938](r494read641.txt) |
| CUDA.jl 6.6.0 | [163](r494wave6.txt) | [2,130](r494test6.txt) | [938](r494read6.txt) |

With the [same setup](../README.md) use [run.jl](run.jl) by absolute
path and the selectors `device/cuda_yee_dc.jl device/cuda_yee_geometry.jl
device/cuda_yee_charge_bounds.jl device/cuda_yee_float32_work.jl
device/cuda_pec_` for test/runtests.jl. Run [restart.jl](../../restart.jl)
with `read <directory>` on the 144 files written by the opposite
runtime in the preceding geometry study. All 24 schemas continued
in each direction.
