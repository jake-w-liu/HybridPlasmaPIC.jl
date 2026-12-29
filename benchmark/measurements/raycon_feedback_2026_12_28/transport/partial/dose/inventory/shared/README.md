# Plasma available to several flux surfaces

## Shared inventory

Let qᵢ be a nonnegative opening density or pressure and vᵢ the
volume of ring i. Row r of the surface map has weights Wᵣᵢ that
sum to one. Each sampled value is a weighted average of q.
Adding the samples first gives a necessary bound on all rows.

    Σᵣ (Wq)ᵣ ≤ maxᵢ (Σᵣ Wᵣᵢ / vᵢ) Σᵢ vᵢ qᵢ

An independent [surface calculation](surface.py) uses bisection
and a radial finite difference of the equilibrium geometry.
At labels 0.35 and 0.52 it gives individual factors 2.675919 and
2.434327 and a shared factor of 2.743089, in units of the mean
over the mesh. See the [numerical values](surface.txt). Doubling
both density samples needs 149.95% of the particles, although
neither individual bound uses more than 83.59%. Doubling both
electron pressures requires 145.82% of the opening pressure.
The short ray at 0.62 does not enter the blend. Its power
partition alone cannot reveal the edit.

The [original experiment](r677before.txt) at `71fcbbbb` loaded
all 32 impossible histories through the two readers. The
[revised experiment](r677after.txt) refused all 32 without
changing the destination. Each version passed 150 checks on the
measurements and decisions. The unchanged records from both
writers gave the same subsequent state, including the original
particle arrays, deposition and energy reports. The six setups
cover both precisions, two deposition laws, one and several ion
populations, material walls and different electron and ion
quadratures. The checks leave the schema and individual bounds
unchanged. The summed bound alone does not establish that every
difference between surfaces is possible.

[Registered tests](r681tests.txt) passed 4,676 assertions plus
324 exact sparse row controls, including reversal and duplicate
observations. [Independent schedules](r681validator.txt) passed
62 checks across both precisions, with separate launches that
switch on and off over five steps.

## Costs on one CPU thread

The [comparison](verify.txt) excludes warmup and uses 11
measurements per operation and setup. It retains both the ratio
of the medians and the median of paired ratios. Raw and archive
file sizes were unchanged. All 42 allocation ratios passed the
1.5 screen. Median allocated bytes across the comparisons rose
by a factor of 1.00104. Time passed in 41 of 42 comparisons.
The two-population Float32 raw restore took 79.12 ms before
and 169.85 ms after. Its ratio of medians was 2.147, with
a paired median of 1.242. The timing miss remains recorded.
Peak process size rose from 1,606,995,968 to 1,656,463,360
bytes. The in-process comparison alternates the two validators
on one detached record for six pairs of three calls each.
All twelve median time and allocation comparisons met the
same screen. The operation timings include shared system load.

## Reproduction

Julia 1.13.6 used one compute thread, one FFTW thread and one
BLAS thread on Windows. Use the [driver](inventory.jl) from
an absolute `STUDY` path and a new `DATA` directory. Run the
first command from the earlier checkout, with its project.
Switch to the revised checkout for the remaining commands,
keeping `OLD` pointed at the original checkout.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$BEFORE" -O1 --check-bounds=yes --heap-size-hint=1550M -L "$STUDY/check.jl" "$STUDY/inventory.jl" before "$DATA"
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O1 --check-bounds=yes --heap-size-hint=1550M -L "$STUDY/check.jl" "$STUDY/inventory.jl" after "$DATA"
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O1 --check-bounds=yes --heap-size-hint=1550M -L "$STUDY/check.jl" "$STUDY/validator.jl" "$OLD" "$DATA"
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O1 --check-bounds=yes --heap-size-hint=1550M -L "$STUDY/check.jl" "$STUDY/tests.jl"
python -B "$STUDY/surface.py"
python -B "$STUDY/verify.py"
```

The [validator comparison](validator.jl) uses the original
function under a private name in a disposable Julia process.
An initial attempt looked for the saved records in the driver
directory. The successful run used their actual location.
