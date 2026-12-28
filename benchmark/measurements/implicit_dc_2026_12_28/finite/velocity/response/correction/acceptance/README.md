# Implicit step acceptance and weak streaming forces

Use Julia 1.13.5 with one Julia, BLAS and FFTW thread and the test
environment. Run [check.jl](check.jl) with `-O1 --check-bounds=yes`.
For a full failure inventory, put the include inside one outer test set
as in this command from the repository root.

```sh
julia --startup-file=no --threads=1,0 --project=ENV -O1 --check-bounds=yes \
  -e 'using Test; @testset "Energy, rounding and Fourier action" begin include(only(ARGS)) end' \
  benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/acceptance/check.jl
```

The [original solver](wk298before.txt), matching the serial files at
`71893a2c`, passed 389 of 402 assertions. The [corrected solver](wk298after.txt)
passed all 402. The same 256 direct comparisons against rational maxima
of the divergence, continuity and Gauss defects passed in both runs.

## Three measured differences

* For 16 mobile markers per cell the first line trial exceeded three
  quarters of the opening defect by 2⁻²⁵ in Float32 or 2⁻⁵⁴ in Float64.
  Rounding the admissible bound first allowed that trial. Comparing the
  represented residuals to the exact Armijo bound rejects it with zero
  accepted iterations. The independent absolute tolerance gate remains.
* A separated Fourier mode could lose its direct coefficient before
  multiplication by a large field, or a cross term before multiplication
  by a large ratio. All eight previously lost direct and cross responses
  now meet the four-epsilon relative error test against the mode formula.
* In a three-cell plasma with unit streaming velocity and density,
  initial transverse field 3/64, mass 32,768 and h = 1/8, both native
  half kicks can round away. The exact uniform Float32-input solution
  has closing speed 1 − 1/16,777,218. A moving trial now prompts a
  full-kick proposal even when the native target equals the opening
  speed. With the default budget the saved speed is the preceding
  Float32 value below one. The tests reconstruct the work from the
  represented endpoints, repeat a zero step and continue from a file.

| Float32, default budget | Original | Corrected |
| --- | ---: | ---: |
| Kinetic energy change | +0.023437503 | −0.005859375 |
| Work at the particles | −0.005859339 | −0.005859339 |
| Linear iterations | 1 | 3 |
| Residual evaluations | 5 | 7 |

At linear budgets one and two the same Float32 sign error persists.
The extra proposal consumes the existing budget and may be unavailable.
In 32 warmed repeats, workspace stayed at 13,082 and 18,754 bytes.
Heap allocations per step were about 310 and 327 kB, respectively.
These measurements apply only to the three-cell model.

## Regression scope

[Serial tests](wk290serial.txt) passed 3,962 assertions across Krylov,
hybrid, spectral EM, moments, Yee and plates. The shared arithmetic
was checked separately in the [two-rank](wk282impl2.txt) and
[four-rank](wk282impl4.txt) pencil tests with 1,759 and 3,315
assertions. The pencil runs did not need the serial curl changes.

The [75 FFTW cases](wk290plan.txt) passed. The [grid sweep](wk290grid.txt)
and [676 attempts](wk290workload.txt) reproduced the earlier 192 and
676 result rows exactly. Of the latter, 632 completed. The
[496 histories](wk290split.txt) retained 380 complete solves.
[Individual histories](wk290named.txt), [timings](wk290timing.txt),
[nonuniform work](wk290energy.txt) and [quantization](wk290quant.txt)
keep the remaining budgets and storage limits visible.

Across the [1,440 shifted streams](wk290scan.txt), relative to the
solver before the [curl change](../planes/README.md), 58 refusals
became accepted and three previously accepted cases now fail the linear
reduction test. All three used component forcing, unit turns and
middle-plane weight 3 on 7 × 7 × 3. They used negative streams at
weight 4,096 and shifts 1 and 2 and a positive stream at weight 8,192
and shift 2. Nineteen cases in total still fail linear reduction.
Of the successes, 949 are strictly axial and 472 have nonzero transverse
fields. As before, 36 of the latter retain at least one stationary
marker. No reversed axial kick was recorded in this sweep.

The [control with the axial curl change alone](wk300scan.txt) gave
exactly the same 1,440 output rows as this revision. The three newly
refused histories above are present in that control.

The [eight-rank run](wk282impl8.txt) on one Windows host passed
6,427 pencil implicit assertions across the ranks on the acceptance
candidate based on `759e3ed9`. This is a CPU MPI check.
