# Mapped-grid transfer and cost checks

## Rotation and work

The [rotation check](rotation.jl) rotates Cartesian positions and
velocities by a whole number of toroidal cells and shifts the oriented
fluxes with them. It compares the rotated and original solutions before
and after three unequal steps. It also integrates the analytic volume
for the charge and field-work comparisons. Each of three meshes uses
181 weighted ions with charge 1.25 and mass 0.85 at each precision.
The toroidal shifts are 2, −3 and 5 cells.

All [504 checks](rotation.txt) passed on the combined change with Julia
1.13.5. The largest normalized errors were 176.77ε and 181.61ε in Float32
and Float64 respectively, below the 2,048ε limit. These tests cover a
discrete symmetry of the periodic mesh. They give no conservation
theorem for arbitrary rotations.

## Resource evidence

[Recompute the three tables](verify.py) with `python -B verify.py`.
The script uses every observation, takes medians of wall time and
allocated bytes and retains the peak process memory. The runs at
`930d6356` and with the three mapped-model changes used Julia 1.13.5
with one Julia thread, one BLAS thread and existing compiled modules.
The uploaded text replaces local path prefixes. A preliminary test
using whole-structure equality failed on separately deserialized
arbitrary-precision records. The completed runs check types, axes and
individual values including signed zero.

| Runs | Before | After | Comparison |
| --- | --- | --- | --- |
| ToroidalGrid at `c1b7edc5` and `930d6356` | [Original](torus-old.txt) | [Revised](torus-new.txt) | [Seven operations](../a251-paired.tsv) |
| Shear, circular and shaped annulus | [Original](costs-old.txt) | [Revised](costs-new.txt) | [21 operations](../a251-paired.tsv) |
| Reverse order and extra circular restore | [Original](costs_repeat-old.txt) | [Revised](costs_repeat-new.txt) | [23 comparisons](../a251-paired-repeat.tsv) |
| Extra shear saves | [Original](saves-old.txt) | [Revised](saves-new.txt) | [Two comparisons](../a251-saves.tsv) |

The primary measurements flagged circular raw restore. The reverse
order flagged shear raw save. The separate 25-pair trials passed both
timing and allocation limits for raw and archive operations. The
[earlier comparison](../README.md#operation-costs) retains the misses.
The limits are 1.5 for time and 1.01 for allocation. The repeated
runs also enforce a 4 GiB peak.

## Fresh processes on Julia 1.13.6

The [first](r641rotation.txt) and [second](r645rotation.txt)
rotation runs each passed 504 checks. The cost comparison starts
from `930d6356` and ends at `9efa5b4c`. Each process used one
Julia thread, one BLAS thread and the same compilation settings.
Both fresh transfers checked the actual deserialized records.

| Trials per operation | Passing comparisons | Largest allocated byte ratio | Peak resident bytes | Logs |
| --- | ---: | ---: | ---: | --- |
| Five, earlier revision first | 19 / 21 | 1.006171 | 1,281,331,200 | [Earlier](r641oldprimary.txt), [revised](r641newprimary.txt) |
| Five in reverse order and 25 extra circular restores | 23 / 23 | 1.000566 | 1,322,770,432 | [Revised](r641newrepeat.txt), [earlier](r641oldrepeat.txt) |
| 25 extra shear saves | 2 / 2 | 1.000382 | 806,543,360 | [Earlier](r641oldsave.txt), [revised](r641newsave.txt) |
| 25 extra shaped steps | 1 / 1 | 1.000000 | 1,192,718,336 | [Revised](r668newshape.txt), [earlier](r668oldshape.txt) |

The first comparison missed the time limit for shear archive
save (2.637) and the shaped step (1.646). The separate 25-pair
medians were 67.212 to 62.887 ms for that save and 113.145 to
98.241 ms for the step. All 26 shaped states in each process,
including warmup, matched the original file. The first timing
misses remain in the record. These trials predate the later
mesh and contact changes.

## Reproduction

Use Julia 1.13 with a project pointing at the checkout being tested.
Run from its root. Use one BLAS thread. Set `STUDY` to the absolute
path of this directory and `DATA` to an empty directory shared by
the two processes. The [driver](cost.jl) combines the original,
reverse-order and extra-save commands. The [fresh-process check](fresh.jl)
uses the two runs of the revised code to write and read the next
state. Run the primary pair in old then new order, the repeat in new
then old order, and the save pair in old then new order. The two older
ToroidalGrid runs use [their original driver](../../../toroidal_grid_hybrid.jl).

```sh
julia --project="$PROJECT" --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --heap-size-hint=1300M "$STUDY/rotation.jl"
julia --project="$PROJECT" --startup-file=no --threads=1,0 --compiled-modules=existing -O2 --check-bounds=auto --heap-size-hint=1300M "$STUDY/cost.jl" "$REVISION" "$EXPERIMENT" "$DATA"
```

Use `old` and `new` for the revision and `primary`, `repeat` and
`save` for the three experiments. For the additional shaped
comparison use the [extended driver](shape.jl) with the same
data directory, first with `new` then with `old`.

```sh
julia --project="$PROJECT" --startup-file=no --threads=1,0 --compiled-modules=existing -O2 --check-bounds=auto --heap-size-hint=1300M "$STUDY/shape.jl" "$REVISION" repeat "$DATA"
python -B "$STUDY/verify.py"
```
