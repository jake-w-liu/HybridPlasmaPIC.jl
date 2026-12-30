# Recovering the first source interval

## Collision schedules

An integer-endpoint EMPIC step splits the represented duration into
equal fast steps. For three substeps the first request 3/32 closes at
3/32. The next larger request closes two representable numbers later.
The same gap remains after adding the three fast steps of a second
request 3/128. A closing time one representable number above 15/128
satisfies the previous duration bounds, but no first request can
produce it.

Persistent and coupled schedules instead carry an exact request
calendar. A total of 15/128 with last request 3/128 implies a first
request of 3/32. A cap of 1/16 rules out that history even though the
total fits two such intervals.

At `31a26636` both raw and archive readers admitted the eight edits
in [clocks.jl](clocks.jl) across synchronous, species-stride, persistent
and coupled schedules. The [before run](r792old.txt) deliberately
requires this behavior. With first-request replay and the exact
calendar bound, [38 checks](r792new.txt) passed, including refusal,
unchanged targets and valid continuation. The
[registered file](r792tests.txt) passed 536 checks.

## Independent clock comparison

[oracle.py](oracle.py) enumerates adjacent floating-point requests,
rounding each division and addition. Monotonicity excludes interior
gaps in this enumeration. For both Float32 and Float64 it tries six
subdivision counts, five powers of two and both single and combined
intervals. Of the [5,650 comparisons](r794oracle.txt), [1,070 are
unreachable](r794python.txt). This checks the shared replay primitive
on selected inputs. Longer histories generally lack every earlier
request.

Run with Julia 1.13.6 in the package environment. For each revision
use its own Julia project and the driver from this directory.
Use `before` on the baseline and `after` with the fix. Generate the
comparison table locally before running the Julia reader.

```
python -B oracle.py
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes oracle.jl
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes clocks.jl after
```

## Pair supply

[pairs.jl](pairs.jl) uses the largest represented rate strictly below
2560/63. The three macro requests are 3/32, 3/128 and 3/512. The
unaltered final time is 63/512, just before the fifth pair. Changing
the recorded opening and closing of the second macro by one unit in
the last place leaves its last three additions consistent, yet the
new opening is unreachable from zero. The next macro then creates an
extra pair. The same effect occurs in Float32 and Float64.

The [old readers](r794old.txt) admitted all 16 edits across shared and
per-species namespaces, schemas 1 and 2 and raw and archive formats.
The [updated readers](r794new.txt) rejected every edit, preserved the
destination and retained the correct four births. The two runs passed
116 and 132 assertions with the respective before and after expectations.
The [registered test](r794tests.txt) passed 460 checks. Run the same
Julia command as for the collision driver, substituting `pairs.jl`.
