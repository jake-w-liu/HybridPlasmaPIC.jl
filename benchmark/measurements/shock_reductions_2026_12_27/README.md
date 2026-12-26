# Shock comparisons on 27 December 2026

**Case 25 still fails.** Prescribing the inlet pressure improves the
Mach 10 potential and increases the Table 1 overshoot past its limit.
Fixing the field and imposing zero inlet pressure slope leaves the
Mach 10 potential above its limit. Extending the downstream region
changes which quantity fails. These are P26 diagnostics on frozen
source `476d349ce28d0ce41d550a6f236d40eda27b916e`. The production
integrator, defaults and acceptance criteria are unchanged.

## Pressure and field

[Leroy et al.](https://doi.org/10.1029/JA087iA07p05081) specify fixed
magnetic endpoints and two alternatives for upstream electron pressure
in [section 2](https://citeseerx.ist.psu.edu/document?doi=68609dffdcd1440b80899e0bf42cae1888f636d0&repid=rep1&type=pdf#page=3).
The [Case 25 deck](../../../validation/25_leroy1982_perp_shock/published.jl)
puts the inlet on the right. It uses a frequency ratio of 7800, so
the Table 1 resistivity of 0.00012 gives a diffusivity of 0.936.
We kept the [Table 1 window on p. 5086](https://citeseerx.ist.psu.edu/document?doi=68609dffdcd1440b80899e0bf42cae1888f636d0&repid=rep1&type=pdf#page=6)
from 2 through 9.6 and the [section 4c window on p. 5088](https://citeseerx.ist.psu.edu/document?doi=68609dffdcd1440b80899e0bf42cae1888f636d0&repid=rep1&type=pdf#page=8)
from 2 through 10.2 for the Mach sweep. All uncertainties below are
standard errors across eight seed means. They do not cover discretization
or model errors.

| Treatment | Table 1 overshoot, upper limit 1.32 | Mach 10 potential, upper limit 0.695 |
| --- | ---: | ---: |
| Default | 1.306941 ± 0.002391 | **0.697464 ± 0.001177** |
| Fixed field | 1.305860 ± 0.002313 | **0.698635 ± 0.001244** |
| Constant pressure | **1.345866 ± 0.002014** | 0.684271 ± 0.001397 |
| Fixed field and constant pressure | **1.344999 ± 0.001961** | 0.685891 ± 0.001417 |
| Fixed field and zero pressure slope | 1.316749 ± 0.002359 | **0.696544 ± 0.001187** |

[Table 1 histories](table1.tsv) contain 2,464 samples. In the
[paired experiment](contract.md) the default and both-fixed runs
reproduced every archived triple. The [four Mach 10 histories](../leroy_2026_12_27/boundaries)
were reduced again. All failures in the table survive deleting any
single seed. Changes in overshoot relative to the default are
−0.001081 ± 0.000205 for field alone and +0.038925 ± 0.000630 for
pressure alone. The interaction is +0.000214 ± 0.000082.
One correction to the plan follows from the measured endpoints.
The outlet electron pressure stayed at 16.029667 in **all four**
treatments. Prescribing pressure changed the inlet, whose mean
fell from 0.793411 to 0.5. Fixing the magnetic field affects both ends.

For the default Mach 10 run the first 77 potential samples average
0.690088 and the last six average 0.792129. Including those six raises
the result by 0.007376 ± 0.001036. The shorter interval cannot replace
the published one. The [default](check-none.txt) and
[both-fixed](check-both.txt) campaigns each miss one of 24 checks.
The two single interventions above cover selected observables only.

## Zero inlet slope

The paper leaves the discrete stencil unspecified. The
[pressure experiment](gradient_contract.md) uses the one-sided
derivative in the force calculation. A [benchmark module](gradient.jl)
sets the last pressure and its rate equal to their neighbors at
each stage. The magnetic field remains fixed at both ends. The
outlet pressure uses the existing bath. Package methods are unchanged.

The [independent reduction](gradient-check.txt) covers 14,360 rows,
including the four short prefixes, and all 24 original gates.
It reproduces the summaries within 2.23 × 10⁻¹⁶.
The Mach 10 potential alone fails. Its eight leave-one-out means
range from 0.695823 to 0.697100. Halving the step raises Table 1
overshoot to 1.330764 and halving the cell size gives 1.267750.
The nominal pass of this observable is sensitive to resolution.

An independent electron internal-energy sum uses the boundary fluxes,
Ohmic heat, compressional work and changing inlet half cell at the
same RK weights. Over 677,376 pressure substeps the largest normalized
residual was 1.43 × 10⁻¹⁵ rounded up. No pressure floors activated.
The inlet pressure ranged from 0.4503 to 7.2185 across the full suite.
The budget checks the discrete electron update only. It gives no
guarantee of a physically correct reservoir or total energy balance.

## Downstream distance

The [distance experiment](distance_contract.md) extends the downstream
region only. For the perpendicular jump, compression 3.65867 gives
downstream speed 2.73323. At length 30 the estimated transit time
is shorter than the averaging interval's end. At lengths 45 and 60
it falls beyond that end. At length 30 all 664 triples matched the
preceding zero-slope calculation exactly.

| Length in ion inertial lengths | Transit time | Potential | Equation (7) potential | Reflected fraction, upper limit 0.277 |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 8.05 | **0.696544 ± 0.001187** | 0.697631 | 0.266545 ± 0.001199 |
| 45 | 13.54 | 0.659174 ± 0.001758 | 0.660120 | **0.278754 ± 0.000641** |
| 60 | 19.03 | 0.668367 ± 0.001406 | 0.669228 | **0.280979 ± 0.000685** |

The [separate equation (7) integral](../../../validation/25_leroy1982_perp_shock/boundary_controls.jl)
uses magnetic and electron pressure differences and transverse ion
drift. It agrees on the potential verdict in each box. The mean outlet
density during the final six samples is 4.709, 3.618 and 3.709
respectively. All three failures persist after dropping any one seed.
The [histories](distance.tsv) and [reduction](distance-check.txt)
show substantial sensitivity. They do not determine its cause.
Box length changes the initial random loading. The fixed-count
recycling rule also connects losses at either end to new inlet ions.
A controlled follow-up could hold the shared initial region and
arrival stream fixed, record crossing counts and separately vary
downstream extent and bath coupling.

## Other external comparisons

The [analysis](analysis.txt) reuses existing profiles and strips.
In [Case 41](../../../validation/41_open_hall_shock/run_51974675496/profiles.tsv),
the 49-point errors in density, magnetic field and pressure are
7.753%, 6.670% and 7.753% against the zero-rate comparison. They
are 1.957%, 1.711% and 1.957% against zero flux. Positions at least
three ion inertial lengths behind the front account for 98.73%,
96.61% and 98.73% of the decrease in **unnormalized squared**
residuals. The original zero-rate failures remain.

In [Case 42](../preisser_strips_2026_12_27/aligned_strips.csv), the
same 800 overlapping strips of width 32 give the following counts
above the 5% magnetic threshold. For 1% helium the count falls from
516 to 216 after alignment, with 328 recovered, 28 new failures and
188 persistent failures. For 10% helium it falls from 660 to 518,
with 149 recovered, 7 new and 511 persistent. Both aligned density
comparisons stay within 10% on every strip. Overlapping strips of
one snapshot cannot establish convergence.

## Reproduce the checks

From the repository root, Python 3.12.10 needs only its standard
library. The analysis reports successes and failures. Each
`verify_*.py` call returns **1** on these data after printing the
failed physical gates. Invalid data raise an exception. The
[negative controls](test_reductions.py) alter 11 inputs in memory.

```powershell
$case = "benchmark/measurements/shock_reductions_2026_12_27"
python -B "$case/reduce.py"
python -B "$case/verify_gradient.py" "$case/../leroy_2026_12_27/run-none"
python -B "$case/verify_gradient.py" "$case/../leroy_2026_12_27/run-both"
python -B "$case/verify_gradient.py"
python -B "$case/verify_distance.py"
python -B "$case/test_reductions.py"
```

## Reproduce the simulations

Recorded on a shared Windows 11 Core Ultra 7 265K with Julia 1.13.5,
FFTW.jl 1.10.0, FFTW_jll 3.3.12+0, MPI.jl 0.20.29 and
SpectralOperators 0.1.10. We used a separate Julia project pointing
at the frozen package. The following commands instantiate that
source directly. Dependency resolution can differ.

```powershell
$case = "benchmark/measurements/shock_reductions_2026_12_27"
$work = Join-Path $env:TEMP ("hpic-shock-" + [guid]::NewGuid())
$src = Join-Path $work "source"
New-Item -ItemType Directory -Path $src | Out-Null
git archive --output="$work/source.tar" 476d349ce28d0ce41d550a6f236d40eda27b916e -- src ext Project.toml validation/common.jl validation/mode_history.jl validation/25_leroy1982_perp_shock
if ($LASTEXITCODE) { throw "Archive failed" }
tar -xf "$work/source.tar" -C $src
if ($LASTEXITCODE) { throw "Extraction failed" }
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$env:JULIA_NUM_THREADS = $env:JULIA_NUM_PRECOMPILE_TASKS = "1"
$options = @("--startup-file=no","--threads=1","--heap-size-hint=2G","--heap-target-increment=512M","--project=$src")
julia @options -e 'using Pkg; Pkg.instantiate()'
if ($LASTEXITCODE) { throw "Instantiation failed" }
julia @options "$case/table1.jl" "$work/table1.tsv"
if ($LASTEXITCODE) { throw "Table 1 run failed" }
python -B "$case/reduce.py" "$work/table1.tsv"
julia @options "$case/gradient.jl" "$work/gradient"
python -B "$case/verify_gradient.py" "$work/gradient"
julia @options "$case/distance.jl" "$work/distance.tsv"
if ($LASTEXITCODE) { throw "Distance run failed" }
python -B "$case/verify_distance.py" "$work/distance.tsv" "$work/gradient/25_leroy1982_table4_MA_10_histories.csv"
```

The [full run](gradient1.txt) returned [status 1](gradient1-time.txt)
after reporting its [failed limit](gradient1.err). The [retained
tables](gradient) preserve every CSV field with tab delimiters.
After the run a command-line guard was added to `gradient.jl` for
inclusion by `distance.jl`. The latter generated the exact repeat.
The logged line number is from the original entry point.

| Job | Wall seconds | Timed seconds | Cumulative timed allocations, bytes | Largest sampled process high-water mark, MiB |
| --- | ---: | ---: | ---: | ---: |
| [Table 1](table1-costs.txt) | [64.81](table1-time.txt) | 57.32 | 84,388,687 | 840 |
| [Zero slope](gradient1.txt) | [417.63](gradient1-time.txt) | 412.62 | 1,231,007,766 | 1,197 |
| [Distance](distance-costs.txt) | [81.88](distance-time.txt) | 74.41 | 99,645,151 | 828 |

Memory is rounded up. Timed regions cover individual histories for
Table 1 and distance, and the full case call for zero slope. They
include different compilation costs.
