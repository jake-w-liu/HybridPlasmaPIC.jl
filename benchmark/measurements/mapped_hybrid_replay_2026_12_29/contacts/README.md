# Exact times of wall contact

## Numerical comparison

The [profile of the rotating gas](r633gas1.txt) recorded
7,558 samples during its fourth step. Of those, 701 reached
the integer Horner update on line 129 of the earlier search.
That operation formed fresh arbitrary-precision integers
at each coefficient of every bisection.

The revised search keeps three private integers per flight.
All inputs remain read-only, including coefficients that share
numerators with the polynomial. The comparison of a midpoint
with its nearest float also gives the two directed roundings.
Only the moving end of the bracket needs an update. The
bisection points, exact root tests and stopping rule are unchanged.

The [differential test](roots.jl) loads the original functions
directly from `9efa5b4c`. For each precision the test constructs
64 polynomials with known crossings. It includes adjacent
complex roots, both orientations, nonbinary durations,
coefficient sharing, roots near underflow, exact midpoints
and zeros at the two ends. Direct sums of rational powers
check 896 signs. Both exact and floating bounds must match
the previous search for all 128 cases.

| Julia | Checks with direct sums and comparisons | Wall motion and restart tests |
| --- | --- | --- |
| 1.13.5 | [1,608 passed](r649roots.txt) | [1,783 passed](r649walls.txt) |
| 1.13.6 | [1,608 passed](r647roots.txt) | [1,783 passed](r647walls.txt) |

## Cost of 48 ordinary crossings

Each row has eleven alternating pairs. The table uses medians
in milliseconds and exact median bytes per batch. The [reduction
script](verify.py) also computes the median of paired time ratios
and checks the identical and double-work controls.

| Julia | Type | Earlier ms | Revised ms | Earlier bytes | Revised bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| 1.13.5 | Float32 | 5.1413 | 1.6726 | 3,968,920 | 1,122,304 |
| 1.13.5 | Float64 | 12.4521 | 3.8950 | 9,298,200 | 2,363,064 |
| 1.13.6 | Float32 | 6.0553 | 2.0488 | 3,968,920 | 1,122,304 |
| 1.13.6 | Float64 | 13.5556 | 4.0363 | 9,298,200 | 2,363,064 |

Both time ratios fell between 0.297 and 0.339. Allocated bytes
fell by 71.7% for Float32 and 74.6% for Float64. The two
Julia versions used different compiler settings. The relevant
comparison is across each row.

## Rotating gas

The [benchmark](../../../annulus_gas.jl) used the original
17,280 ions, mesh, seed and wall law of Case 44. The earlier
runs with [one thread](r633gas1.txt) and [two threads](r633gas2.txt)
used the combined mapped model changes before the new contact
search. The revised code used `8daaab52` with the new search.
The saved state after four steps and the fifth step from the
original serial checkpoint must agree exactly with the earlier
serial run. Measurements of the second and third steps exclude
setup, the first step, the separately reported wall sum and
the fourth step.

The first [two](r647gas1.txt) [attempts](r650gas1.txt) with
the revised search reported a Windows access violation in
`RtlVirtualUnwind2` at the profiling stage after three steps.
The two failed processes stopped making progress and were
terminated. These runs have exit code −1 and provide no
restart result. The benchmark now accepts
`HPIC_ANNULUS_PROFILE=false` to time the full fourth step
without sampling stacks. The default still collects the profile.
All the energy and restart comparisons run in both modes.

The [revised one-thread run](r653gas1.txt) matched the original
serial trajectory and continuation. The two measured steps took
37.91 and 36.42 seconds, compared with 45.29 and 43.80 seconds.
Allocated bytes fell from 14.43 and 14.27 GB to 11.31 and 11.20 GB.
The time measurements are individual observations under shared load.
The [two-thread run](r653gas2.txt) also agreed through the
restart and continuation. These steps took 28.40 and 27.47 seconds,
compared with 31.46 and 34.88 seconds before the change.
The [four-thread run](r653gas4.txt) took 25.053 and 25.055
seconds and matched the serial reference exactly after four
steps and after the continuation. A [four-thread baseline](r670gas4.txt)
using the same unprofiled driver took 26.935 and 27.013 seconds
on steps two and three. The revised four-thread run allocated
11.318 and 11.211 GB on these steps, compared with 14.437 and
14.281 GB before. Both wrote 35,336,038 bytes and agreed with
the serial continuation. The comparison covers individual steps
under shared load. The [earlier profiled attempt](r633gas4.txt)
encountered a Windows access violation in RtlVirtualUnwind2.
That process was stopped after the exception. Its partial times
are excluded. Full statistical qualification of the rotating gas
uses 320 steps.

## Reproduction

Run from the revised checkout with a project pointing to it and
one BLAS thread. Set `OLD` to the earlier checkout and `STUDY`
to the absolute directory of this file. The 1.13.5 comparison
uses `-O1 --check-bounds=yes --heap-size-hint=1280M`.
The commands below give the 1.13.6 configuration.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O2 --check-bounds=auto --heap-size-hint=1430M "$STUDY/roots.jl" "$OLD"
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" -O2 --check-bounds=auto --heap-size-hint=1430M test/runtests.jl models/toroidal_annulus_walls models/toroidal_annulus_hybrid_walls models/toroidal_annulus_hybrid_wall_restart models/toroidal_solid_electrostatic
python -B "$STUDY/verify.py"
```

For the full steps, first run the earlier tree with both filenames
set to the same absolute path and one thread. Set `REFERENCE`
to that path, `OUTPUT` to a new filename and `N` to the thread
count. Use a separate file per run.

```sh
HPIC_ANNULUS_PROFILE=false julia --startup-file=no --threads="$N,0" --project="$PROJECT" --heap-target-increment=1G --gc-sweep-always-full --compiled-modules=existing benchmark/annulus_gas.jl --scale "$OUTPUT" "$REFERENCE" "$N"
```
