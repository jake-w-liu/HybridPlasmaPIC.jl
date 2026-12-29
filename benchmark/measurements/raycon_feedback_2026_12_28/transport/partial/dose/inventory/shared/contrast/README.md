# Opening moments on neighboring flux surfaces

For a nonnegative nodal field with integrated amount at most C,
the difference between two averages cannot exceed
C × max(0, maxᵢ((w₂ᵢ − w₁ᵢ)/Vᵢ)). Here w is a normalized quadrature
weight and V is the nodal volume. Reversing the rows gives the other
direction. Restore merges sparse rows, including the separate electron
and ion launch grids. It also accounts for rounding of stored moments.

[The experiment](contrast.jl) halves an opening sample at 0.400 while
retaining its neighbor at 0.401. The density jump was 0.51224685
against an independent upper estimate of 0.01614094. For pressure the
figures were 0.02212918 and 0.00080995. The independent estimates
include a positive margin to keep the bad cases away from the cutoff.
No production tolerance changed.

[Both readers previously accepted all 30 edits](r690contrast.txt).
[Revised readers rejected all 30](r692contrast.txt) without publishing
a change. All 12 original continuations matched the uninterrupted state
in each version. [Registered and sparse tests](r692tests.txt) passed
4,687 and 324 checks. [The alternating validator test](r692validator.txt)
passed six state comparisons and 62 schedule checks. Across the six
configurations the median ratios were 0.786–1.171 for time and
1.003–1.019 for allocations against the earlier individual limits.
These checks still leave a gap for opposing changes in species pressure
and implausible ratios at low amplitudes.

## Cost of a joint raw restore

[restore.jl](restore.jl) loads the same Float32 two-species checkpoint
into a new stepper. Each run checks 26 states. The first sample warms
the code and the remaining 25 determine the median. The original
[shared inventory study](../README.md) missed the 1.5× time screen
on this operation. This repeat preserves that result and records the
variation observed on a shared machine.

| Bounds | Median ms | Allocated bytes |
| --- | ---: | ---: |
| [Individual](r699r665.txt) | 89.0782 | 58,407,795 |
| [Shared](r699r677.txt) | 99.3935 | 58,472,492 |
| [Shared and signed](r699r692.txt) | 86.6724 | 58,546,043 |

No speedup claim follows from independent process timings.

## Reproduction

Use Julia 1.13.6, one Julia and BLAS thread, `-O1 --check-bounds=yes`
and a project resolving the checkout. The individual baseline is
`71fcbbbb`. The shared baseline uses `fe27fc8b` plus the shared
inventory change in `790c6030`. The revised code uses `790c6030`
plus the contrast change. From each checkout run this directory's
`contrast.jl` with a scratch directory argument. The script chooses
the expectation from the presence of the new helper.

For the timing comparison, create the original data with
[the shared study](../inventory.jl), then pass its data root to
`restore.jl` in each checkout. With the revised checkout run
[tests.jl](../tests.jl) and [validator.jl](../validator.jl), passing
the path to the individual baseline and the same data root to the
validator. Local user paths are omitted from logs.
