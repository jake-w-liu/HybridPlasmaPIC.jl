# Elastic impulses at the first subnormal midpoint

A particle at rest can acquire a velocity just larger than half
a subnormal unit. The earlier scaled impulse could round to a tie
before scaling down. With Xoshiro(5) this lost the axial velocity
in [two cold examples](before.txt). At threshold zero the following
ionization then made no pair and left the ionization stream unchanged.
The [corrected repeats](react124runedge.txt) each produce one birth,
advance that stream and leave the next ID at five.

The solver checks whether the scaled rounding interval straddles
a final rounding boundary. For uncertain subnormal components it
combines the exact centre and signed radius before rounding. The
polar cosine is the represented random draw. At eighth turns the
squared angular components are rational. A general azimuth uses
a 192-bit calculation of sine and cosine. This is a numerical
fallback, with no proof of correct rounding for every angle.

The [independent control](stress.jl) uses 256-bit arithmetic and
deliberately selects inputs near the first midpoint. Its mismatch
rate does not estimate the incidence in a physical workload.

| Precision | Cases | Previously lost nonzero | Previously introduced nonzero | Mismatches after change |
| --- | ---: | ---: | ---: | ---: |
| Float32 | 861 | 231 | 41 | 0 |
| Float64 | 861 | 243 | 27 | 0 |

Compare [before](stress-before.txt) with [after](react124stress.txt).
The [finite mass and warm bath test](react124second.txt) passed
all 60 checks, including fresh receivers for both storage formats.
The [moment controls](react124moments.txt) passed 16 checks.
The [focused package suite](react124suite.txt) passed 3,823.
[Case 49](react124case.txt) passed all 64 limits. Its LF CSV has
SHA-256 `d4406e3dc9c608820d0f2a8a7b8019f5636115de0a3f4c12837ed8848574b912`
and reproduces the [local table](../rc110case.tsv) on changing
commas to tabs.

For 16,384 markers with ordinary speeds both versions allocated
448 bytes. Median samples in milliseconds were 0.804 → 0.691 in
Float32 and 0.908 → 0.889 in Float64. On subnormal inputs the
corresponding times were 107.85 → 121.04 and 124.61 → 127.61.
The Float32 subnormal path allocated 57,803,200 → 57,866,704 bytes
and Float64 used 78,774,720 in both runs. These are short runs on
a shared machine. The [earlier measurements](before_moments.txt)
used `4b551fe1` and the repeat used the patch over `3ae52034`.

Use Julia 1.13.5 with one Julia and BLAS thread, from the checkout
root, `--startup-file=no --check-bounds=yes -O1` and a project that
loads this checkout. Run [runedge](runedge.jl), [stress](stress.jl),
[moments](moments.jl) and [second](second.jl) in separate processes.
The focused selectors for `test/runtests.jl` are `particles/collisions`,
`particles/ionization_bounds` and `integrators/ionizing_electrostatic`.
Use [full49.jl](../cold/full49.jl) in a clean copy to repeat Case 49.
