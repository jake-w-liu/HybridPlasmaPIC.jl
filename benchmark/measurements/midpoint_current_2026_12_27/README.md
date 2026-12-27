# Midpoint current from moving neutral distributions

A rearrangement of markers in two identical, oppositely charged
populations must leave a zero field unchanged. The particles have
weights `[2^p,1,1]` in one population and the reverse order in the
other, with `p = precision(T)`. Both populations start at the origin
and move at one along the same axis. The three-cell periodic line
uses CIC and a step of 1/32. Every signed charge and current cancels
at each node, including the mean and the transverse current.

[Before the change](jmpre.txt), the planar and general solvers produced
a transverse current of 2 and an electric field of 0.0625. The planar
longitudinal current was 0.5 in Float32 and 1 in Float64. Three of the
four implicit cases stopped on a linear residual. The fourth returned
a nonzero current. The same [probe](compare.jl) also measures two
populations of 16,384 markers each. In the heavy case, equal leading
markers of opposite charge cancel. A separate rational sum over the
remaining markers gives all three CIC currents at the origin.

The original run passed 24 checks, failed 15 and errored three times.
[All 42 passed](jmfast.txt) with the shared midpoint deposit. Both
precisions gave zero current and field in each moving test, and all
six heavy marker controls matched the rounded rational vectors.
[The paired controls](jm2pair.txt) passed 48 checks, and the
[regression tests](jm2test.txt) passed 2,697. [JET](jmjet.txt)
passed the 12 existing electromagnetic inference checks after a
direct guard on optional charge storage.

## Work and cost

Compute all velocity products and unsigned sums in the same traversal
of each stencil. Revisit only severely cancelling components, using
integer sums of the represented products. The implicit residual uses
the same operation. The planar mean uses exact triple products on
demand. The general solver can use the uncorrected field workspace
for each population's current and the upcoming curl for magnitudes.

These are single-thread CPU measurements with Julia 1.13.5 on a shared
Windows host. Each time is the median of seven batches of four calls.
Times varied with concurrent work. Allocations below are bytes per
warmed call. The [first implementation](jmnew.txt) allocated new arrays
for magnitudes. Reusing scratch arrays cut allocations in every row.
The previous solver did no cancellation screening here and allocated
zero bytes. The extra exact work can cost more than the original pass.

| Type, grid | Heavy | Previous µs | First µs | Reuse µs | First bytes | Reuse bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Float32, 128 | no | 1283.0 | 1338.4 | 993.9 | 10528 | 8800 |
| Float32, 128 | yes | 847.5 | 1240.1 | 1253.3 | 14656 | 12928 |
| Float32, 16 × 16 | no | 3166.8 | 3468.2 | 2728.7 | 16238 | 12862 |
| Float32, 16 × 16 | yes | 2462.8 | 4329.8 | 3598.1 | 23221 | 19861 |
| Float32, 8 × 8 × 8 | no | 6718.6 | 4982.6 | 7444.5 | 38666 | 32165 |
| Float32, 8 × 8 × 8 | yes | 5227.4 | 5029.8 | 5086.2 | 41010 | 34509 |
| Float64, 128 | no | 1520.1 | 685.4 | 514.9 | 5168 | 1808 |
| Float64, 128 | yes | 871.3 | 1269.4 | 1760.2 | 14168 | 10808 |
| Float64, 16 × 16 | no | 3606.8 | 1432.8 | 1271.6 | 8709 | 2224 |
| Float64, 16 × 16 | yes | 2174.8 | 3472.0 | 2992.4 | 23314 | 16829 |
| Float64, 8 × 8 × 8 | no | 7586.2 | 3108.7 | 3082.0 | 15237 | 2608 |
| Float64, 8 × 8 × 8 | yes | 5547.2 | 5216.9 | 7539.4 | 38202 | 25605 |

## Pair injection and continuation

The paired wrapper previously computed an absolute sum separately for
each population. Its new screen uses the combined absolute sum. It can
therefore select additional nodes. The [earlier](jmoldpair.txt) and
[new](jmnowpair.txt) complete-step samples include every stage of
paired injection. Each median covers five successive steps as the
populations grow.

| Case | Earlier ms | New ms | Earlier bytes | New bytes |
| --- | ---: | ---: | ---: | ---: |
| Line | 13.02 | 17.08 | 5,901,824 | 5,894,912 |
| Plane | 35.06 | 20.91 | 13,299,458 | 4,490,374 |
| Box | 981.72 | 1052.48 | 267,328,796 | 267,302,626 |

The [fresh process](jmpairload.txt) loaded each old checkpoint and
archive and reproduced the stored state and diagnostics. The two
imports gave identical next states. The line and box also matched the
earlier solver's next state. The plane differed by 7.45 × 10⁻⁹ in J
after resuming. New files repeated their own next step exactly.

## Reproduce

Use one Julia and one OpenBLAS thread, Julia 1.13.5 and projects with
HybridPlasmaPIC and FFTW. The earlier project points to sources
matching `0bcc61bb`. The tested implementation used `67e8d79f` plus
the charge storage guard from `58d4e9f3` and the midpoint changes here.
The separately versioned coupled controller was outside this comparison.
The first implementation was an intermediate build. Run from this
checkout with fresh directories `old` and `new`.

```sh
d=benchmark/measurements/midpoint_current_2026_12_27
pairs=benchmark/measurements/paired_current_2026_12_27
models='pair_line pair_plane pair_box'
julia --startup-file=no -t1 --project="$earlier" "$d/compare.jl"
julia --startup-file=no -t1 --project="$revision" --heap-size-hint=850M "$d/compare.jl"
julia --startup-file=no -t1 --project="$revision" -O0 "$pairs/controls.jl"
julia --startup-file=no -t1 --project="$revision" test/runtests.jl models/empic_species models/implicit_em models/paired_empic coupling/moments
julia --startup-file=no -t1 --project="$earlier" --heap-size-hint=800M benchmark/empic_restart.jl measure old $models
julia --startup-file=no -t1 --project="$revision" --heap-size-hint=800M benchmark/empic_restart.jl measure new $models
julia --startup-file=no -t1 --project="$revision" -O0 "$pairs/continue.jl" old replay new $models
```

The first command should fail on the earlier sources. For JET use
`test/runtests.jl quality/jet` in a project that also includes JET.
The local JET log is limited to the electromagnetic test block.
