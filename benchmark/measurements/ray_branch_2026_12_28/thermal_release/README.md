# A scheduled release must fit the ion heating clock

A sector can retain its entire pending dose or release it on an
accepted step. With a prescribed spatial map, each partial balance
therefore identifies the integrated exposure at an earlier release.
For a linear ramp the gain at that release satisfies

    g(t)² = g(t₀)² + 2 slope × (exposure(t) − exposure(t₀)).

The gain must have a rational square root and the inferred clock value
must be representable. A flat prefix can allow an interval of release
times. If two steps precede the opening, some allowed first release
must leave a representable positive second duration and advance time.

The [previous reader](schedule-before.txt) accepted two redistributions
with unchanged totals. On a ramp, halving the first dose required
a release at h/√2 and changed the next ideal work from 3/32768 to
5/65536. Under constant power the second duration fell between
representable values and reduced the next work by about one third.

On Julia 1.13.5, copy the scripts into one directory and run them from
the package root with one BLAS thread and
`--startup-file=no --threads=1,0 -O1 --heap-size-hint=1G --check-bounds=yes`.
Use `schedule.jl original` on the prior code. Run thermal.jl with
the repair. The [new reader](rf157stage.txt) rejected both histories,
preserved the live run and reproduced the next work and velocities.
It passed 24 scheduled-history assertions, 160 package checks and
6,874 independent clock checks. The last group includes 4,916
brute-force comparisons in narrow representable windows and 1,958
exact integrated ramps and plateaus across both precisions.
