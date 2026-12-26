# Implicit electromagnetic restart on the CPU

The serial writer used Julia 1.13.5 and the source at `0f8800cf`. The
second project used the same `src`, `ext` and `Project.toml` with two
replacement files. The Git blobs for
[`implicit_yee_em_orbits.jl`](../../../src/integrators/implicit_yee_em_orbits.jl)
and [`implicit_yee_em_pec.jl`](../../../src/integrators/implicit_yee_em_pec.jl)
were `2dc3ba52` and `506b1f8a`. The changes affect serial Yee history
validation. The distributed solver uses a separate spectral discretization.

The runs used Windows on an Intel Core Ultra 7 265K, one Julia thread and
one BLAS thread per rank, FFTW.jl 1.10.0, SpectralOperators 0.1.10,
MPI.jl 0.20.29 with Microsoft MPI, PencilArrays 0.19.13 and PencilFFTs
0.15.4. All timing samples include the operations named in their logs.
Process peak memory includes compilation. Other jobs shared the workstation.

## Clock and plate controls

[The writer](yee.jl) produced six pairs of raw and archive files at each
precision. Each read used a fresh process relative to the writer. The
[first reader](yee-before.txt) accepted all 18 altered histories and failed
18 checks. The log keeps each observation and omits repeated test stack
traces. The [second reader](yee-after.txt) passed all 72 checks, including
continuation from every original pair. The [six writer checks](yee-write.txt)
reject an initial step just below the shortest admissible interval.

* In each clock case three steps of length `d = 2N * floatmin(T)` precede
  a step of length one. N is the largest number of legs per marker.
  Both `d/2` and `prevfloat(3d)` give the correct closing time under
  floating addition, yet neither can be the opening after three such steps.
  These controls distinguish a test for positivity alone, a missing step
  count and a missing factor N. The [unit tests](../../../test/models/implicit_yee_em.jl)
  also check the first step beyond the exact accumulation range in each precision.
* A neutral marker starts at x = 1 with normal velocity −1. In free flight it
  hits the left plate at t = 1 and leaves with velocity +1. A perturbation
  invisible in the public coordinate can erase this contact and leave the
  velocity at −1. At step zero the altered exact coordinate has more bits
  than the stored input. At step one the same small shift affects both
  the opening and closing coordinates, so replay of the last displacement
  alone agrees. At step two the shift has a factor of three in its reduced
  denominator. No admitted leg can introduce this factor.

Only the latest interval is available. Other internally consistent edits
to an earlier trajectory can escape detection. The raw format has no
checksum. Use archives to detect byte changes.

The [test runner](tests.txt) passed 2,307 checks in 89.8 s on the changed project with
`test/runtests.jl models/implicit_yee_em models/implicit_em integrators/abstract_integrator`.
An earlier draft failed one check by testing a position before rejecting
excess history at step zero. The reader now reports the excess history
first, preserving the existing diagnostic.

## Charged cavity

[The cavity](cavity.jl) has eight cells, two charged species of eight
markers each, two and four legs per step, and reflecting plates. After
steps of 1/8 and 3/32, the second interval has one right contact and
zero wall work. The largest residual is 1.66 × 10⁻¹² or less against a
limit of 10⁻¹⁰. The signed energy defects sum exactly to the change in
energy. A first trial assumed that adding the conductor and plasma
charges would give exact zero. The stored field has a rounding error.
The measured sum of −1.03 × 10⁻¹⁸ equals the negative sum of the interior
Gauss defects exactly, as required by the closed grid. The script also
checks a separate absolute limit of 256 machine epsilons.

After a further step of 1/16, uninterrupted continuation, raw restart
and archive restart produced identical raw checkpoint bytes in every
trial with [the original](cavity-before.txt) and [the changed](cavity-after.txt)
project. The table gives medians of trials 1 through 5. The two steps
allocated 10,672 additional bytes with the checks enabled. Process peaks
were 0.828 and 1.009 GB. The changed run included a 205 ms step pair and
a 159 ms save. Shared load and the small sample limit timing comparisons.

| Operation | Original ms | Changed ms | Original allocated MB | Changed allocated MB |
| --- | ---: | ---: | ---: | ---: |
| Initialize | 1.602 | 1.751 | 0.4468 | 0.4520 |
| Two steps | 16.885 | 20.179 | 11.2207 | 11.2314 |
| Diagnostics | 1.231 | 1.355 | 0.4846 | 0.4858 |
| Save | 22.323 | 33.868 | 6.3509 | 6.3510 |
| Archive | 82.431 | 93.812 | 6.3932 | 6.3933 |
| Load | 10.783 | 8.364 | 5.8147 | 5.8147 |
| Load archive | 7.944 | 10.254 | 5.8325 | 5.8326 |

## Historical pencil records

[The two-rank run](pencils.txt) used the actual December 26 files from
the [six-marker experiment](../../../docs/DISTRIBUTED_IMPLICIT_EM.md#local-verification).
Those files came from the staged implementation before `f9dc31ec`. Their
manifest hashes identify this particular run. The writer published the
two-rank snapshots at times 3/8 and 1/2. A four-rank process loaded the
first snapshot, took the same step on pencils along the other axis and
saved its result.

The new reader reproduced the two-rank continuation exactly for all
14 arrays, marker values and provenance, clock and every report field.
Each rank passed 487 checks. Loading the historical four-rank result
on two ranks gave maximum differences of 3.45 × 10⁻¹⁵ or less in fields,
charge and currents, and 1.15 × 10⁻¹⁴ or less in positions and velocities.
After another step of 1/16 the bounds were 2.20 × 10⁻¹⁴ and 2.36 × 10⁻¹⁴.
The limit was 128 times the nonlinear tolerance of 10⁻¹⁰. Only two
ranks ran in this new check. A [second run](pencils-regenerated.txt)
regenerated both two-rank files with the earlier project and kept the
historical four-rank file. It reproduced the same differences and passed
all 487 checks on each rank.

The five warm repetitions gave the following medians of independent
rank maxima. Process peak was 1.082 GB. Setup took 1.34 s including
compilation. This small sample measures local costs only.

| Operation | Time in ms | Allocated MB |
| --- | ---: | ---: |
| Load | 5.276 | 0.859 |
| Step | 12.698 | 7.249 |
| Diagnostics | 1.662 | 0.622 |
| Save | 53.426 | 0.875 |

## Reproduction

From this directory set `before` and `after` to Julia project directories
containing the respective sources. Set `records` to a new empty directory.
Use separate invocations for the original and changed readers. The first
check on the earlier project is expected to exit with a failing test.

```sh
julia --startup-file=no --threads=1 -O0 --check-bounds=yes --project="$before" yee.jl write "$records"
julia --startup-file=no --threads=1 -O0 --check-bounds=yes --project="$before" yee.jl check "$records"
julia --startup-file=no --threads=1 -O0 --check-bounds=yes --project="$after" yee.jl check "$records"
julia --startup-file=no --threads=1 -O0 --check-bounds=yes --project="$before" cavity.jl
julia --startup-file=no --threads=1 -O0 --check-bounds=yes --project="$after" cavity.jl
```

For [pencils](pencils.jl) use the same Julia options under the MPI launcher
and a separate record directory. To generate equivalent records, run
`pencils.jl write DIR` first on two and then on four ranks with the
earlier project. Run `pencils.jl check DIR` on two ranks with the second
project. Recreated generations have different directory names and manifest
hashes. The reader leaves the original files intact.

## Type of a saved position

The [compiler check](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51997053394/job/160768585469)
at `f36c8551` reported that an integer or complex input to the
coordinate predicate could reach a conversion defined for
`Rational{BigInt}`. The predicate now rejects other representations
before inspecting the denominator. This preserves the requirement
for exact dyadic coordinates and a representable initial position.
On Julia 1.13.5 at `4f29c6e1` with this check,
[1,689 periodic and cavity assertions](cjetyee-2.txt) passed with
bounds checks. [JET 0.13.7](cjet-1.txt) reported zero package errors
and 82 external reports. The checks and cap are unchanged.
