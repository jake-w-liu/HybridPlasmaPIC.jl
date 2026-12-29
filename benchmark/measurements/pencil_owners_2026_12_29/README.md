# Pencil ownership at the integer limit

For a partition of extent N among p coordinates, cut j is floor(jN/p).
A wrapped cell i belongs to ceil(ip/N). Both products can exceed the
native integer range while every cut, coordinate and rank is valid.
The planner now checks the rank product on every constructor path and
widens a multiplication only on overflow. The inverse uses
p − floor((N − i)p/N).

[check.jl](check.jl) uses independent BigInt bounds and inverse cuts.
Each seeded set has 1,024 layouts, three orientations, six interval
comparisons and three owner comparisons per layout. Wrapped points
include both signed limits. No grid storage or MPI launch is needed.

| Run | Disagreements near the limit | Ordinary controls | Median time for 65,536 lookups | Heap bytes |
| --- | ---: | ---: | ---: | ---: |
| [Original](r578original.txt) | 8,708 | 0 | 1,540.9 µs | 0 |
| [Corrected](r578corrected.txt) | 0 | 0 | 1,358.1 µs | 0 |

The lookup test sums 33 warmed passes independently on a 127 × 147 × 237
layout with 13 × 8 ranks. Every sum was 3,454,176. Shared workstation
load limits timing comparisons. [All 317 layout tests](r578tests.txt)
passed. These observations concern integer layout arithmetic only.

Use Julia 1.13.5 and a test environment pointing at the checkout.
Run the retained driver from each checkout root, first on the planner
at `1b9345de` with `original`, then with this change on `05f53841`
and `corrected`. Set DRIVER to the absolute path of check.jl.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --project="$TEST_ENV" "$DRIVER" corrected
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --project="$TEST_ENV" test/runtests.jl parallel/pencil_decomposition parallel/domain_decomposition
```
