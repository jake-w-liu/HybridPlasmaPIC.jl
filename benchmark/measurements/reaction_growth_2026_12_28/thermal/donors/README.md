# Which neutral products can a random draw select?

Let M = 2^precision(T). A scalar Xoshiro variate in this sampler is
k/M with 0 ≤ k < M. For two otherwise identical donors with weights
M and 1 the second interval starts at M/(M+1), above the largest
draw. At weights M−1 and 1 the second interval starts exactly at
the largest draw. The latter must remain reachable.

The [earlier reader](r427before.txt) accepted all eight edited states
in [rare.jl](rare.jl). Four were impossible. The [new reader](r433rare.txt)
separates the cases in both precisions for mixed and local donors.
It bounds the total hazard first. If a selected interval might be
narrower than one draw spacing, exact arithmetic tests the first
quantile on or above its left edge against the exclusive right edge.
An index groups active products by endpoint cell only when needed.
Debits remain visible and each new birth step invalidates the index.

For ballistic residence the file retains the clock draw and any
competing donor draw. A consistent event time cannot make a negative
zero or a tiny positive subnormal a scalar Xoshiro sample. In
[68 file cases](draws/files.jl) the [intermediate reader](draws/r431old.txt)
accepted 16 such edits. The [indexed reader](r433draws.txt) passed 252
assertions. All 24 refusals preserved the destination and all 44 valid
cases continued, including a zero step and a positive interval.
The [eight neighboring suites](r433suite.txt) passed 6,693 checks.
These are necessary conditions on recorded products. The reader
cannot recover draws that were never recorded.

## A large donor in another cell

The [first exact fallback](wide1.txt) repeated a position scan for
every ambiguous donor. With 64 occupied cells and one weight of 2²⁴,
validation increased from 3.60 to 10.48 ms and from 3.36 to 12.03 MB.
The [indexed version](wide2.txt) took 3.81 ms and 4.02 MB against
3.26 ms and 3.37 MB. An [independent repeat](r434wide.txt) measured
4.03 ms and 4.02 MB against 3.46 ms and 3.37 MB. The extra checks
still have a measurable cost. Both indexed runs passed all six screens.

The [ordinary repeat](r434normal.txt) consumed all 32 or 128 donors,
mixed or local. The largest changed median ratio was 1.028 and
largest paired ratio 1.071. All 12 same, doubled and changed screens
passed, followed by 936 lifecycle checks. Measurements include GC
on a shared workstation.

## Reproduction

Use Julia 1.13.5 from the package root with startup disabled,
one Julia, BLAS and FFTW thread, -O1 and bounds checks. Use absolute
driver paths. The control was `58ac6c6d` with the thermal change, the
indexed candidate `b3ff0367` with the donor, residence and index fixes.
The first control was also tested against the donor-only change
([classification](r427current.txt), [neighbors](r427checks.txt))
and both checks before indexing ([files](draws/r431new.txt),
[suite](draws/r431suite.txt), [cost](donorcost.txt)).

1. Run the rare donor probe with `before` and `current` respectively.
   Run the file driver with `before` on the donor-only build and
   `after` on the indexed candidate.
2. Run [cost.jl](cost.jl) with `CONTROL 1 wide` and
   `CONTROL 4 ordinary`. CONTROL is the absolute earlier checkout.
   The [stock validator controls](../../probability/survivors/forced/ordered/stock/paired.jl)
   use 11 alternating pairs. They require both doubled time ratios
   above 1.5 and neither same nor changed ratio above 1.5.

## Final replay and compiler checks

The [first static check](r435jet.txt) found that the cell index was
defined only on one branch. JET reported one package issue and 87
total, above the existing cap of 86. The replay loop now explicitly
initializes the optional index for each birth. On `536097f4` with this
change and the indexed reader, [JET 0.13.7](r436jet.txt) found zero
package issues and 86 total. [Both donor boundaries](r437rare.txt),
[all 68 file cases](r437draws.txt) and [2,041 neighboring checks](r437tests.txt)
passed again. Run the two drivers as above, followed by
`test/runtests.jl integrators/ionizing_es_recombination.jl integrators/ionizing_es_removal_moments.jl particles/ionization_bounds.jl`.
The static check includes `test/quality/jet.jl` in a fresh process.
