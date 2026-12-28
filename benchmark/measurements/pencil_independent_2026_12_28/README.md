# Independent spatial sampling in distributed implicit EM

The [experiment](curvature.jl) starts from independently drawn electron
positions. Each fixed positive marker cancels one initial electron.
Unlike a uniform layer, this population has density fluctuations in all
three directions. The starting electric field is transverse and the
magnetic field and particle velocities vanish. We measure the second
derivative of the kinetic energy from a coupled step and compare it
with the CIC force at every initial position.

The [contract](contract.md) specifies the distribution, limits, time
steps, controls and seeds. Each rank ran 1,831 assertions over 288
fresh states. This is a test of the initial response. The fixed
partners are correlated with the mobile population. It does not
establish independent ion and electron sampling or long-time heating.

## Projection and stopping

At `aa456fa9`, both [the default solve](rep1152.txt) and
[component forcing](rep115b2.txt) ended with a final residual error
after 110 successful steps on two ranks. The failing member had
1,024 pairs, seed 89105, negative polarization and h = 1/128.
The two Newton updates passed the raw tests. Projecting onto the
constraints raised the largest electric row to 1.0191448490620778e−11,
above 1e−11. Final validation correctly refused the candidate.

The line search now includes the projected endpoint in a trial's
maximum when the local raw rows are small enough to converge. The
signed rows driving the Krylov solve still use the raw coordinates.
The opening guess, probes, final verification, exact tie handling,
iteration limits and tolerances are unchanged. Projected checks reuse
the endpoint, current, curls and existing collective maximum. The
previous failure now gives 3.33e−14 on two ranks. The first 110
curvatures remained identical to both earlier runs.

## Results

The following values use the same 32 seeds at each resolution.
Extrapolation combines h = 1/64 and 1/128. RMS is about the exact
uniform mean, with deviations divided by the standard errors in
the contract. The results agree at the displayed precision across
[2](rep115c2.txt), [4](rep115c4.txt) and [8](rep115c8.txt) ranks.

| Pairs | Orders | Predicted RMS | Measured RMS | Mean deviation | Mean square deviation |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | 1.9981, 1.9995 | 0.002180 | 0.002183 | −1.085 | 0.011 |
| 1,024 | 1.9985, 1.9996 | 0.001090 | 0.001012 | 0.596 | −0.553 |
| 4,096 | 1.9986, 1.9997 | 0.000545 | 0.000634 | 1.080 | 1.409 |

The RMS decay exponent was 0.4461 with paired jackknife standard
error 0.0683. The largest change in measured curvature relative to
two ranks was 2.57e−13. Over 864 steps, the nonlinear norm stayed
below 9.665e−12 and the largest constraint below 7.37e−18. The maximum
finest-step bias was 1.005e−4. The velocity discrepancy was below
7.35e−5 in units of A h. The smallest maximum discrepancy in the
three deliberately incorrect force controls exceeded 0.0603.

## Measured costs

For each loading and rank count we discarded the first solve and
took the median of 95 maxima over ranks. Values include solver
work and exclude construction and diagnostics. In the two-rank
comparison on common seeds the time rose from 22.4 to 32.9 ms for
256 pairs (95 solves) and from 52.0 to 67.2 ms for 1,024 pairs
(13 solves). Median allocation changed by less than 2.2 kB per
rank in those comparisons.

| Ranks | 4,096 pairs, median ms | Median allocated MB per rank | Maximum process GB, including compilation |
| ---: | ---: | ---: | ---: |
| 2 | 261 | 37.04 | 1.227 |
| 4 | 428 | 25.57 | 1.123 |
| 8 | 439 | 19.12 | 1.088 |

The extra ranks reduced the largest local allocation by 48% at
4,096 pairs. The time data show no speedup. With concurrent test
jobs, one 256-pair solve on eight ranks took 21.28 s and the median
for that loading exceeded 4 s. These measurements cannot qualify
scaling on an idle machine or across nodes.

## Reproduction

The three full studies used the solver change alone over `aa456fa9`
with default forcing. To repeat, use Julia 1.13.5, Microsoft MPI,
MPI.jl 0.20.29, PencilArrays 0.19.13 and PencilFFTs 0.15.4 with
one BLAS thread and the developed package in the MPI environment.
From the project root, set the environment in `JULIA_PROJECT`.
Use each of 2, 4 and 8 for N.

```text
mpiexec -n N julia --startup-file=no --threads=1,0 --heap-size-hint=1G -O1 --check-bounds=yes benchmark/measurements/pencil_independent_2026_12_28/curvature.jl
```

The [test wrapper](../implicit_history_2026_12_28/suite.jl) selects
`../benchmark/measurements/pencil_independent_2026_12_28/curvature`
and emits per-rank summaries. For the second failure control set
`component_forcing = true` alongside `memory = 5` on the original source.
Run `python verify.py` here to recompute the [statistics](summary.txt)
from all archived observations independently of Julia.

## Integrated regression

The regression used `81962ad2` with both the [common midpoint
check](../implicit_common_work_2026_12_28/README.md) and the stopping
change. The [serial selection](ic116serial.txt) passed 858 assertions.
The [two](ic116n2.txt), [four](ic116n4.txt) and [eight](ic116n8.txt)
rank runs of `mpi/pencil_implicit_empic` passed on every rank, including
the exact nested draw at seed 89105. Assertion counts differ with
local ownership. The test checks the coupled result against the
initial force and the unchanged constraint and residual limits.
