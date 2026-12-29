# Variation of cold stock before the last transport

A periodic translation averages cyclic shifts with nonnegative weights
that sum to one. It cannot increase the sum of absolute jumps along
any axis. The sum includes the closing edge. Each rounding remainder
can affect two nodes and each node enters two jumps. The existing
absolute rounding allowance for all earlier translations therefore
contributes at most four times that allowance to this bound.

[motion.jl](motion.jl) changes a plateau (1, 1, 2, 2) to the alternating
pattern (1, 2, 1, 2) and updates the last translation to match. These
patterns have the same histogram, mass and extrema. Their total variations
are two and four. The earlier loader accepted the change after three
steps. The next step then created a pair and advanced the next ID to 5.
The unmodified run had no births and kept ID 3.

| Julia | Original | With the bound |
| --- | --- | --- |
| 1.13.5 | [48 accepted edits](r576original.txt) | [48 refused](r576corrected.txt) |
| 1.13.6 | [48 accepted edits](r573original.txt) | [48 refused](r573corrected.txt) |

Each row covers Float32 and Float64, both directions of drift, D1 to
D3, scalar stock and cold moment transport, and raw and archive readers.
Failed loads preserved the destination. Both readers reproduced the
unmodified checkpoint and its next step. The [registered selection](r573tests.txt)
passed 7,378 assertions on 1.13.6. [verify.py](verify.py) checks the
Cartesian product and regenerates the [summary](summary.txt).

This is a necessary condition. Translating one periodic row can
preserve its variation. The [later clock check](clock/README.md) caught a shift
of that kind. Earlier individual translations are absent from the file.
Full history qualification stays open.

## Cost and reproduction

[timing.jl](timing.jl) compares the old and new checks in isolation,
alternating their order over 21 pairs for 1,024 cells. On Julia 1.13.5
[nonuniform stock medians](timing.txt) rose from 0.567–0.937 to
1.975–4.069 ms. Allocations rose from 0.56–0.62 to 1.85–4.38 MB.
Uniform stock allocations were unchanged. The check runs at checkpoint
validation. These timings exclude ordinary stepping and file I/O.

Use a test environment pointing at the source. Run from each checkout
root with STUDY set to this directory. Use `original` at `1b9345de` and
`corrected` with the bound applied on that base. Repeat both commands
for the motion probe with Julia 1.13.5 and 1.13.6.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --project="$TEST_ENV" "$STUDY/motion.jl" corrected
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --project="$TEST_ENV" test/runtests.jl particles/collisions particles/ionization_bounds integrators/ionizing_ integrators/collisional_electrostatic models/paired_empic
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --project="$TEST_ENV" "$STUDY/timing.jl"
python -B "$STUDY/verify.py"
```
