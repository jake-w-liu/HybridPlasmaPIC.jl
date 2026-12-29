# Axial shock reference tests and inlet timing

All comparisons use HybridPlasmaPIC source from `c4ccdbaa`, Julia 1.13.5
on a CPU, one Julia thread and one BLAS thread. The standard errors below
describe differences across seeds. They omit numerical and model
uncertainty. The interventions keep the original limits and sample
windows. They do not replace a production run.

## What the references specify

For [Case 41](../../../validation/41_open_hall_shock/README.md), the
[archived campaign](../../../validation/41_open_hall_shock/run_51974675496/README.md)
passed 89 of 92 checks. The original set passed 78 of 81 checks.
The separate three-point reference with zero exterior resistive flux
passed all eleven added comparisons. The retained reference seeds and
profiles allow independent reduction of these results.

For [Case 25](../../../validation/25_leroy1982_perp_shock/README.md),
[Leroy et al. (1982)](https://doi.org/10.1029/JA087iA07p05081) use the
jump-state field for the overshoot ratio and normalize potential by
the incoming kinetic energy per charge. Their [boundary argument on p. 5083](https://citeseerx.ist.psu.edu/document?doi=68609dffdcd1440b80899e0bf42cae1888f636d0&repid=rep1&type=pdf#page=3)
assumes the outlet remains Maxwellian during the observation period.
The reflected population and a second smaller magnetic maximum both
belong to the physical picture on pp. 5084–5085. We retain the search
window used by Case 25. [Table 1](https://citeseerx.ist.psu.edu/document?doi=68609dffdcd1440b80899e0bf42cae1888f636d0&repid=rep1&type=pdf#page=6)
uses times 2 through 9.6. Section 4c and Figure 10 on pp. 5088–5089 use
times 2 through 10.2 for the Mach sweep. Simulations sample every 0.1.

The [jump and Gaussian calculation](source.py) checks two
normalizations. For unit upstream pressure, density and field with
adiabatic index 5/3, write `a = 2 M² + 15`. The perpendicular compression
is `X = 16 M² / (a + sqrt(a² + 32 M²))`. Substitution closes the three
fluid flux equations. At Mach 6 this gives downstream total beta
4.144 and a convective time of 11.71 from the initial ramp to the
outlet. At Mach 10 that time is 8.05, inside the measurement interval.
An estimate of propagation time alone cannot determine the boundary
effect.

For normalized potential `q`, the magnetic-field-free reflection estimate
α′ in [Table 4 on p. 5089](https://citeseerx.ist.psu.edu/document?doi=68609dffdcd1440b80899e0bf42cae1888f636d0&repid=rep1&type=pdf#page=9)
uses the Gaussian probability below `M sqrt(q)`, with mean `M` and
standard deviation `1/sqrt(2)`. For this check only, assume nearest
rounding to the last printed digit in the table. The Mach 10 reading
of 0.657 gives α′ of 0.369%, consistent with the printed 0.4%. Inversion
gives 0.655–0.665, overlapping the existing digitization range.
The Mach 4 estimate gives 19.85%, in tension with 22% in the indexed text.
That comparison needs a fresh reading of the figure. No threshold or
reference value changes. The [output](source.log) includes all four Mach
numbers. The measured reflected flux α includes magnetic effects.

## Two separate tests of arrival timing

The [first replay](inlet.jl) uses fixed field and inlet pressure, with
the time left in each Boris drift. It records every arrival position
and velocity and replays the outlet arrivals unchanged. The first seed
of each run reproduces its own two-sided stream. The native runs
reproduce all 1,280 observation triples in the
[production trajectories](../shock_boundary_2026_12_27/production/campaign).
The other arms permit the active marker count to vary with true
particle exits. Each checks count, deposited mass and marker IDs.

| Upstream arrivals | Table 1 overshoot | Mach 10 potential | Mach 10 reflected fraction |
| --- | ---: | ---: | ---: |
| Native | 1.344294 ± 0.001856 | 0.684492 ± 0.001532 | 0.269227 ± 0.000979 |
| Evenly spaced within each step | 1.344562 ± 0.001947 | 0.684297 ± 0.001508 | 0.268908 ± 0.001085 |
| Nominal constant flux | 1.338925 ± 0.001286 | 0.670113 ± 0.000662 | 0.284030 ± 0.000571 |
| Original upper limit | 1.32 | 0.695 | 0.277 |

The middle arm preserves the velocity order and the exact number of
arrivals in each step. The last arm meters arrivals at `n₁ V₁`, placing
each event halfway through its marker interval. It uses the original
velocity stream in order. For Table 1 it consumes a prefix. At Mach 10
it extends the stream by 319 markers on average, sampled from the same
flux law using separate random seeds. In the last six intervals at
Mach 10, the native upstream rate was 71.17% of nominal. The two changes
in potential relative to the native run were −0.000195 ± 0.000152
and −0.014379 ± 0.001029. The Table 1 overshoot fails throughout.
The nominal-flux Mach 10 reflected fraction exceeds 0.277 in every
leave-one-out average. [Histories](inlet.tsv) and [checks](inlet_check.log)
retain both failures.

### The same particles admitted at a steadier rate

The [second replay](rates.jl) preserves every inlet arrival in order
with exactly its recorded position, velocity and weight. It also keeps
every outlet arrival at its original step. For a recorded total of
`N` incoming markers over `K` steps, it admits the first
`floor(k N / K + 1/2)` markers by the end of step `k`. Only the integer
step of each inlet event can change. This diagnostic needs the final
event count in advance. The number of live markers varies as the shock
responds. Neither property is part of the published recycling rule.

In the historical Mach 10 run the mean inlet rate over the full
trajectory was 100.08% of nominal. The last six sampling intervals
received only 74.08% ± 1.48%. Changing the timing lowered the mean
potential over those intervals from 0.79213 to 0.71070. Over the whole
measurement window the paired difference was −0.011416 ± 0.000927.
The full-window potential moved below 0.695. The reflected fraction
rose above 0.277. Both outcomes survived leaving out any single seed.

The independent integral of equation (7), evaluated from the same
moments, gave 0.698645 and 0.686664. The change comprised a magnetic
term of +0.000649, an electron pressure term of −0.008988 and an ion
drift term of −0.003642. This distinguishes the effect of the inlet
schedule from a change in the total number or velocities of admitted
ions. It leaves the terminal changes in downstream losses and shock
motion free to develop.

| Boundary choices and inlet schedule | Table 1 overshoot | Mach 10 potential | Mach 10 reflected fraction |
| --- | ---: | ---: | ---: |
| Historical, native | 1.306941 | 0.697464 | 0.263956 |
| Historical, even rate | 1.300306 | 0.686048 | 0.280643 |
| Fixed states and remaining drift, native | 1.344294 | 0.684492 | 0.269227 |
| Fixed states and remaining drift, even rate | 1.338232 | 0.675917 | 0.285199 |

With the fixed boundary states the Table 1 overshoot still exceeds
1.32. The [histories](rates.tsv) contain all 6,732 sample rows,
including the startup intervals and first-seed replays. The
[reduction](rates_check.log) verifies the 2,560 native observation
triples against the two original archives. It reports all five
comparisons per treatment, paired changes and leave-one-out ranges.

## Which resistive boundary changes the profile?

The [reference runs](wall.jl) reuse the 768-cell [base Hall ensemble](../../../validation/41_open_hall_shock/run_51974675496/profiles.tsv)
and advance four new `PerpShock` realizations per treatment. The labels
name the faces changed to zero exterior resistive flux. Each other face
keeps a zero diffusive rate at its endpoint. Every run uses the same
three-point interior difference, four loading and injection seeds, 100
markers per cell and 200 steps per inverse gyrofrequency.

The table gives RMS gaps to Hall as percentages of the default reference
jump over all 49 distances. Electron pressure tracks half the density.

| Faces with zero exterior flux | Density and pressure | Magnetic field | Speed |
| --- | ---: | ---: | ---: |
| Neither | 5.707% | 5.115% | 1.8259 ± 0.0180 |
| Wall | 2.128% | 1.616% | 1.7805 ± 0.0043 |
| Inlet | 5.581% | 5.126% | 1.8257 ± 0.0189 |
| Both | 2.319% | 1.614% | 1.7807 ± 0.0045 |

The [independent reduction](wall_check.log) finds that changing only
the wall removes 86.09% of the squared density difference and 90.01%
of the magnetic difference. Distances at least three ion inertial
lengths behind the front account for 97.26% and 95.94% of these
reductions. Leaving out any one reference seed keeps the wall-only
density error between 2.065% and 2.350% and the magnetic error between
1.196% and 1.915%. These ranges hold the four-seed Hall average fixed.

The [ledger](wall_ledger.tsv) checks 512,000 RK stages. For spacing
`h`, each face contributes to the resistive rate of change of
volume-integrated magnetic field. With zero endpoint rate those
contributions are `L = −η (B₂ − B₁) / h` and `R = η (Bₙ − Bₙ₋₁) / h`.
For zero exterior resistive flux the corresponding contribution is
zero. With half-cell endpoint volumes in `H`, the two identities are

```text
η 1ᵀ H D₂ B = L + R
η Bᵀ H D₂ B = L B₁ + R Bₙ − η sum(diff(B).^2) / h
```

The largest absolute stage residuals were below 3.0×10⁻¹⁴ and 1.6×10⁻¹³,
respectively. The exact rational check in [source.py](source.py) also
covers 1,404 small configurations. With the default reference the
integrated resistive contributions through time 20 were −4.651 ± 0.889
at the wall and −0.00474 ± 0.00112 at the inlet. These terms describe
flux of magnetic field. They exclude advection and the magnetic penalty.

Compare the [base profiles](wall_profiles.tsv) to the corresponding
archived 1,536-cell reference. The default gives 1.758% in density and
1.081% in magnetic field. With zero flux at both ends the same changes
are 1.362% and 0.799%. Those comparisons use the fine reference scale.
The smaller change upon joint refinement and the separate wall test
both implicate a mismatch in the reference boundary condition. The
1,536-cell Hall disagreement with the original reference remains.

## Reproduction

Run from a checkout with the package environment instantiated. The
examples below use a fresh working directory for output. Julia 1.13.5
with a single CPU thread and Python 3.12 were used for these records.
Startup rows use quoted empty fields for observations outside the
measurement window. The Julia scripts permit smaller screens, while the independent
reductions require all eight Case 25 seeds and all four Case 41 seeds.

```powershell
$case = "benchmark/measurements/shock_controls_2026_12_29"
$work = Join-Path $env:TEMP ("shock-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $work | Out-Null
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
$options = @("--threads=1", "--startup-file=no", "--compiled-modules=existing",
             "--gcthreads=1", "--heap-size-hint=1400M", "-O1", "--check-bounds=yes", "--project=.")
julia @options "$case/inlet.jl" "$work/inlet.tsv" 8
julia @options "$case/rates.jl" "$work/rates.tsv" 8
julia @options "$case/wall.jl" "$work/wall" 4
python -B "$case/source.py"
python -B "$case/inlet_check.py" "$work/inlet.tsv" .
python -B "$case/rates_check.py" "$work/rates.tsv" .
python -B "$case/wall_check.py" "$work/wall" .
python -B "$case/check_reductions.py" .
```

The optional third argument to `wall.jl` selects `wall` or `inlet` on
the 1,536-cell mesh with 200 markers per cell and 400 steps per inverse
gyrofrequency. It requires four seeds and a separate output prefix.

The last command tests the retained reductions and malformed variants.
The Julia runs invoke the package's field and particle routines.
The Python checks read each exported history and the original archives.
Successful checks establish internal consistency of measurements,
including the failed physical comparisons.
