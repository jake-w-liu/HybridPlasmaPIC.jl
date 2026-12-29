# Cold inventory and the accumulated displacement

A cyclic rotation can preserve the mass, histogram, extrema and total
variation of a cold row while disagreeing with its clock.
[probe.jl](probe.jl) rotates just one line in a four-by-two box and
replays the last shift. The unmodified next step has no births and
keeps ID 3. On the earlier reader, both file formats produced a pair
and advanced to ID 5 for both precisions and both cold transport models.
The corrected reader rejected all eight edits, preserved each destination
and reproduced the valid next step.

## Transport bound

Write X for one region of the initial masses and Y for the exact
unrounded result. Periodic overlap transport is a weighted average
of integer translations. Let K be the sum of those random translations
and S the cyclic shift. Then Y = E[Sᴷ X]. The reduction
B = ‖X‖² − ‖Y‖² equals E[‖Sᴷ X − Y‖²]. A fractional sweep with
fraction f dissipates f(1 − f) times the squared adjacent differences
in that direction. Later sweeps cannot increase those differences.

Take an integer shift m within two thirds of the mean displacement
on each moving axis. Integer support gives E[(Kᵢ − mᵢ)²] ≤ 3 Var(Kᵢ).
Writing a for the number of moving axes, telescoping and Cauchy's inequality bound the
mean squared distance of Sᵐ⁻ᴷ Y from Y by 3a B. The triangle inequality
in mean square then gives ‖Sᵐ X − Y‖² ≤ (1 + √(3a))² B ≤ 4(1 + a) B.

The check includes rounding allowances on both sides. Mass totals,
jumps and squares use exact integer multiples of a shared binary unit.
Cold stock carries exact elapsed time. Moment transport also allows
the accumulated predecessor gaps of the native clock. When no nearest
shift can be certified the squared norm still cannot grow beyond the
rounding bound. These are necessary conditions on missing history.

## Reproducing the edit

Use Julia 1.13.5 and a test environment pointing at the checkout.
Set STUDY to the absolute path of this directory and WORK to a fresh
directory. From the original checkout at `7779262b` run

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --project="$TEST_ENV" "$STUDY/probe.jl" "$WORK" original
```

Repeat with the corrected checkout and `fixed` in place of `original`.
The second invocation reads the earlier altered files. The first combined
timing attempt also required creation of its benchmark directories.

## Common drift and binary weights

Inventory sums now reuse one integer accumulator when all denominators
are powers of two. Schedules with other denominators retain exact
rational sums. Truncation of a dyadic inventory keeps its leading 128
significant bits directly. A common drift lets the solver compute
one velocity frame for all the targets and convert the total inventory
to bulk moments once.

The [original](r590original.txt) and [combined](r590corrected.txt)
runs each used 1,024 cells and 65,536 initial markers of each sign.
The combined source includes the clock and arithmetic changes. Each
row below gives the median of five steps and one diagnostic call.
Julia 1.13.5 used a single thread on the shared workstation.

| Model | Step milliseconds | Step bytes | Diagnostic bytes |
| --- | ---: | ---: | ---: |
| Stationary cold cells | 31.442 to 24.867 | 8,363,225 to 3,482,041 | 16,417,140 to 1,344,812 |
| Moving cold cells | 35.937 to 31.245 | 13,807,949 to 8,611,397 | 51,961,510 to 3,813,598 |

The [full comparison](summary.txt) includes warm targets and streams.
Warm cells and streams used 80 and 168 more median step bytes
respectively. Quiet moment restore validation took 234 ms versus
223 ms despite allocating less. These runs measure the cost of specific
operations. They leave the earlier retained-memory misses open.

All six models reproduced the old state, diagnostics, checkpoint size
and next step, including recovery from both earlier file formats.
Two additional zero-reaction controls exercised nonuniform stock.
[Independent arithmetic](independent.jl) checked 1,280 transported
states including 64 uncertain moment clocks. The [14,592 comparisons](r590math.txt)
checked exact sums, truncation, mass, rounding bounds, shifts and
periodic jumps. The [registered selection](r590tests.txt) passed 7,400.

To repeat [suite.jl](suite.jl), set COLD_STUDY to a fresh absolute
output directory and create its empty `before` and `after` subdirectories.
Use the flags above and run `suite.jl original` then `suite.jl fixed`
with the original and combined builds, respectively. Use the same
COLD_STUDY for both runs. The original ionization source was at
`7779262b` and the combined changes were applied to `2c799854`.
Run `independent.jl` and the following registered selection on the
combined build.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --project="$TEST_ENV" test/runtests.jl particles/collisions particles/ionization_bounds integrators/ionizing_ integrators/collisional_electrostatic models/paired_empic
python -B "$STUDY/verify.py"
```
