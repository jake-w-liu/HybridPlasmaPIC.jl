# Earlier sources and the next ionization

A prescribed supply can be inactive during the entire history
that precedes a stored opening. Even a positive supply during
the most recent step comes too late to change that opening.
With zero transverse velocity, a feed or a drain in another
row cannot affect it either. The earlier reader exempted the
entire grid from the cold mixing checks in all these cases.

The revised reader computes a flag for each connected region
in the pass that checks its mass balance. Only actual integrated
additions, reaction debits or exhaust before the final interval
can set that flag. A nonzero flag still excludes that region
from the unforced bounds. The change leaves the physical source
and the checkpoint representation unchanged.

## Continuation checks

In the [eight-cell experiment](../births.jl), a delayed supply
has zero integral through all four steps. Both readers accepted
the altered opening at `f01b69c6`. At the next step 16 runs gained
a pair and 16 lost a pair. The [two-row controls](regional.jl)
produced four more errors of each kind across the four source
patterns. In total the change rejects 40 invalid histories
and preserves genuine continuations. The two additional active
controls include inventories with nonbinary denominators.

| Run | Before | After |
| --- | --- | --- |
| Independent Julia 1.13.5 study from `6ac2efb9` | [Original](a254-old.txt) | [Both changes](a254-fixed.txt) |
| Julia 1.13.6 with alternating sums enabled | [First change](r648old.txt) | [Both changes](r648fixed.txt) |
| Julia 1.13.5 after formatting the drivers | | [Repeat](r651fixed.txt) |
| Registered stock and target files | [1,504 at the first change](../r636suite.txt) | [1,512 on 1.13.5](r651suite.txt) and [1,512 on 1.13.6](r648suite.txt) |

## Rate checks

The [independent rate calculation](rates.jl) covers 29,400
decisions per run. It assigns each marker to its cell using
rational arithmetic, derives the energy, tests the threshold
and interpolates the table. It verifies the predicted random
draws, event and target index. All runs made 9,000 draws and
selected 3,384 events. Each passed 68,344 assertions.

Using the exact relative speed instead of its grid representation
would change 134 decisions close to the selection threshold.
In all 134, `1 - prevfloat(T(1/2))` lies exactly halfway between
two speeds. The solver rounds the square root to the grid
precision before computing optical depth. That rule rounds
the midpoint to 1/2. The maximum probability difference was
two Float32 spacings and one Float64 spacing. This comparison
leaves the rate policy unchanged.

## Reproduction

Run the [driver](sources.jl) from each checkout with a matching
project and `STUDY` set to this directory. Set one BLAS thread.
Use `baseline delayed` with the first change at `f01b69c6` and
`fixed delayed` after the regional correction. The first change
was tested on a private tree with the same reservoir source.
[Recompute the counts](verify.py) with Python 3.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O1 --check-bounds=yes --heap-size-hint=1250M "$STUDY/sources.jl" fixed delayed
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O1 --check-bounds=yes --heap-size-hint=1250M test/runtests.jl integrators/ionizing_es_cell_stock integrators/ionizing_es_maxwellian_target
python -B "$STUDY/verify.py"
```
