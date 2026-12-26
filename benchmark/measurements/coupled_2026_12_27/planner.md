# Coupled EMPIC replay after FFTW planning

**On one Windows host, training FFTW changed whether a saved step could
be replayed.** Each of two independent Julia readers restored all 40 files
with empty wisdom. Each restored eight with trained wisdom and refused
32 because an accepted trial no longer agreed with its stored values.
Every refused read left the destination's checkpoint state unchanged.
Each successful read reproduced the entire saved state and the next
step. Both formats made the same decision in every case.

## Reproduce the replay

Use a new, absent output directory under an existing parent. Start each
command in a separate process. These experiments forget FFTW wisdom
for **both** precisions in the process. They leave the user's wisdom
files untouched.

```sh
study=benchmark/measurements/coupled_2026_12_27
julia +1.13.5 --startup-file=no --threads=1 --project=. "$study/planner.jl" write records
julia +1.13.5 --startup-file=no --threads=1 --project=. "$study/planner.jl" check records
julia +1.13.5 --startup-file=no --threads=1 --project=. "$study/planner.jl" check records
```

The [writer](planner-write.txt), [reader](planner-read.txt) and
[repeat](planner-read2.txt) used an Intel Core Ultra 7 265K, Julia 1.13.5,
FFTW.jl 1.10.0, FFTW_jll 3.3.12+0 and SpectralOperators 0.1.10. Julia,
BLAS and FFTW used one thread. The coupled solver and checkpoint reader
had Git blobs `c064eb7e` and `89363e25` as in `bcd783c8`.

The [driver](planner.jl) uses a unit periodic line with two mobile
populations of 16 markers each. The charges are −1 and 1, the masses 1
and 4, and the weights 1/16. Initial positions, transverse field and two
velocity components use `Xoshiro(30)`. The step is
`h = 1 / (8 * nextpow(2, n))`. The two nominal intervals are 2h and 3h.
The writer saves after one step in both formats and retains a second
uninterrupted step for comparison. The Euler and accepted charge deposits
differ in every saved trial.

For each precision and size the two models are `EMPIC1D` with CIC and
Euler–Heun (schema 4) and `EMPIC` with PCS and the additional Maxwell
correction (schema 20). Each model writes a raw checkpoint and an archive.
The table gives the number of files per reader. In each precision the
listed sizes apply to both models and formats.

| Precision | Empty wisdom, continued | Trained, continued | Trained, refused | Sizes refused after training |
| --- | ---: | ---: | ---: | --- |
| Float32 | 20 | 0 | 20 | 8, 12, 64, 100, 1024 |
| Float64 | 20 | 8 | 12 | 64, 100, 1024 |

For each control the reader forgets wisdom before it builds a
`FourierGrid`. For each trial it first forgets wisdom and creates in-place
forward and inverse `MEASURE` plans on scratch of the same size and type.
The production grid still constructs its own default `ESTIMATE` plans.
The driver hashes the forward and round-trip outputs of the grid plans
on one complex probe from `Xoshiro(1)`. Training changed eight of ten
fingerprints in each reader. Three trained fingerprints also differed
between readers, on Float32 lengths 12 and 1024 and Float64 length 1024.
Plan selection can vary with timing.

The fingerprint is diagnostic. The [state comparator](../../source_restart.jl)
checks typed values, including signed zeros, independently of object
sharing. Each refusal had to raise the error for a noncanonical accepted
trial with a changed probe after training. Controls, state mismatches,
different continuation values and all other errors fail the run. A
refusal protects the recorded history but leaves the file unusable with
that reader plan. The tests cover one processor and two coupled policies.
Portability across machines, other schemas and bitwise continuation over
longer histories remain open.

## Can the native plan be fixed by flags?

The [flag probe](planner-flags.jl) tests the nine grids from
[transform_bits.jl](../../transform_bits.jl) in each precision. It uses
the same array address for each pair of plans, with or without prior
`MEASURE` training under the same constraints. It counts differing
complex entries in the forward and round-trip arrays. Both
[runs](planner-flags.txt) [agreed](planner-flags2.txt) on which probes
changed.

| Flags added to ESTIMATE | Float32 changed / 9 | Float64 changed / 9 |
| --- | ---: | ---: |
| None | 5 | 3 |
| NO_SIMD | 3 | 3 |
| UNALIGNED | 6 | 6 |
| NO_SIMD and UNALIGNED | 3 | 3 |

All four settings changed results on 64, 100 and 1024 in both
precisions. The coupled spectral signature checks Fourier metadata
including the wave numbers. It cannot distinguish native plans with
different arithmetic on that metadata. Clearing process-wide wisdom
inside the solver would affect unrelated FFTW users and would still
leave differences between processors unresolved.

## Cost of moving the existing recovery transform into every step

The [timing driver](planner-cost.jl) measures one ordinary forward
complex transform from fixed input into preallocated output. The FFTW
time includes copying the input and applying an existing plan. The
fixed-point time includes conversion to rationals, the solver's
`_em_wide_transform` at zero extra gain and conversion back. The
[14 measurements](planner-cost.txt) use the median of 11 warmed batches
on Windows logical CPU 5. Each line records repetitions per batch, time
and allocated bytes per transform.

The fixed-point path cost 2,757–116,602 times the native transform time.
On a 16³ Float64 box it took 42.9 ms and allocated 40.24 MB, compared
with 15.6 μs and zero measured bytes for FFTW. Repeating the fixed-point
calculation after FFTW training reproduced every result. The discrepancy
column gives the maximum absolute difference from FFTW divided by the
largest FFTW coefficient. These are transform costs only. The current
integer recovery option keeps ordinary in-range transforms on FFTW.

## Fixed arithmetic on power-of-two lines

A [standalone radix-2 probe](planner-radix.jl) constructs one permutation
and one table of roots from the solver's integer series with
`2precision(T) + 64` fractional bits. It converts the roots to the target
type once and applies the same ordered real products and sums on every
call. The inverse uses conjugation and division by the line length.

The [default build](planner-radix.txt) and [generic CPU target](planner-radix2.txt)
produced identical forward and inverse fingerprints on lengths 8, 64 and
1024 in both precisions. Rebuilding the tables after FFTW training gave
identical arrays in each process. The direct reference sums all DFT
coefficients with 256-bit arithmetic and independently computed
`cispi` roots. Each error is the maximum absolute difference divided by
the largest reference magnitude. The round trip uses the input as the
reference.

| Type | Largest forward error | Largest round-trip error | Forward time / FFTW |
| --- | ---: | ---: | ---: |
| Float32 | 6.17 × 10⁻⁸ | 2.17 × 10⁻⁷ | 1.29–3.74 |
| Float64 | 1.13 × 10⁻¹⁶ | 3.61 × 10⁻¹⁶ | 1.23–1.95 |

Errors are rounded up. Both forward transforms allocated zero measured
bytes after setup. Timings exclude planning, table construction, the
inverse and the reference. Both Julia targets ran on the same processor.
These line tests support trying a separately versioned fixed arithmetic
policy. They do not exercise that arithmetic inside the coupled controller,
establish cross-processor portability or cover non-power-of-two lines.
No existing replay rule, policy or schema changes in these experiments.

Run the transform probes in separate processes with the same `study`
directory as above.

```sh
julia +1.13.5 --startup-file=no --threads=1 --project=. "$study/planner-flags.jl"
julia +1.13.5 --startup-file=no --threads=1 --project=. "$study/planner-cost.jl"
julia +1.13.5 --startup-file=no --threads=1 --project=. "$study/planner-radix.jl"
julia +1.13.5 --startup-file=no --threads=1 -Cgeneric --project=. "$study/planner-radix.jl"
```
