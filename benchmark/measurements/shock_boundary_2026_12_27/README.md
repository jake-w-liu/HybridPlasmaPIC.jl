# How the two boundaries affect Case 25

The **upstream arrivals determine which Mach 10 limit fails** in
these controlled simulations. Moving the downstream end also changes
the arrivals because the model reuses every escaping ion. Separately,
placing all returning ions at one distance inside the face creates a
predictable density error in a uniform stream. Accounting for the
remaining drift removes that error. Both corrected pressure treatments
still fail the Table 1 overshoot limit. These results leave P26 open.

The [plan](contract.md) uses the conditions of
[Leroy et al., section 2](https://citeseerx.ist.psu.edu/document?doi=68609dffdcd1440b80899e0bf42cae1888f636d0&repid=rep1&type=pdf#page=3)
and the [previous zero-slope comparison](../shock_reductions_2026_12_27/README.md).
The paper's flux argument assumes a Maxwellian downstream reservoir.
Here the production rule chooses the entrance face probabilistically
for each loss. It conserves marker count exactly. An unsteady loss
rate can change the incoming flux.

## Transplanting the arrivals

The [experiment](replay.jl) translated all 20,000 original ions by
30 ion inertial lengths and appended 24,807 downstream markers with the
same weight. Rounding the count changes the added mass by −0.000612,
less than half one marker. Both lengths use the original absolute
insertion distance 0.00003. The short calculation reproduces all 664
original triples. We retained every inflowing velocity in memory by
face and by step. Replaying each native schedule on its own first
seed reproduced all 102 rows including the initial transient.

Each row below uses all 83 samples from 2 to 10.2 for each of
eight paired seeds. The first two rows conserve count. The four
interventions replace the stream at one or both faces, allowing
the active count to vary. They cannot qualify Case 25. The labels
in the middle columns give the source length of the arrivals.

| Length | Inlet | Outlet | Potential, maximum 0.695 | Reflected fraction, maximum 0.277 |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 30 | 30 | **0.696544** | 0.266545 |
| 60 | 60 | 60 | 0.669438 | **0.281415** |
| 30 | 60 | 30 | 0.668164 | **0.279266** |
| 60 | 30 | 60 | **0.698472** | 0.269055 |
| 30 | 60 | 60 | 0.668127 | **0.279175** |
| 60 | 30 | 30 | **0.698472** | 0.269055 |

The [record](replay.tsv) includes each 0.1 interval's exits and
entrances and the ending marker count. There were no upstream exits.
Mean upstream inflow as a fraction of the nominal flux was 0.9881
and 1.0670 for lengths 30 and 60. In the last six intervals the
fractions were 0.7535 and 1.2484. This is a direct path from downstream
losses to the shock through recycled particles.

For each seed we decomposed the length 60 minus length 30 differences
along both paths in the table. Changing the inlet alone at length 30
changes the potential by −0.028380 ± 0.001349. Changing the outlet
arrivals next contributes −0.000037 ± 0.000016. The last change,
extending the box while replaying both long streams, contributes
+0.001311 ± 0.000250. Their sum is −0.027106 ± 0.001515. The reverse
path gives an inlet contribution of −0.029034 ± 0.001489 in the
same orientation. For reflection the inlet contributions are +0.012720
and +0.012360 out of +0.014870. The [full reduction](replay-check.txt)
contains both decompositions, the last six intervals, and standard
errors across seed means. The interventions transfer the full timed
velocity sequence. They leave the separate contributions of velocity
and arrival rate unresolved.

## Time left after crossing

During a Boris drift the normal velocity is constant. For a particle
that leaves a distance `s` beyond a face with speed `u`, the time
available to its replacement is `s/u`. A newly sampled inward speed
`v` places that marker `v s/u` inside the chosen face. The
[benchmark](crossing.jl) uses the package flux sampler, entry
probabilities and particle count without any additional random draws.

Consider a cold uniform stream with unit density, cell size `h` and
displacement `d < h` equal to an integer number of marker spacings.
The incoming mass is `d`. Its mean distance inside the boundary is
`d/2`. Concentrating it at `ε` raises the linear deposition weight
by `(d/2 − ε)/h`. Division by the endpoint volume `h/2` gives a
one-step excess density `d(d − 2ε)/h²`.

At `h = 0.15`, `dt = 0.005` and `ε = 0.00003`, speeds 4, 6, 8 and
10 give measured excesses of 1.7724%, 3.9920%, 7.1004% and 11.0978%.
With the remaining drift the maximum density error over all four
grids falls below 4.2 × 10⁻¹⁴. This exact control isolates the
placement error. It does not predict the entire warm shock response.

The [32 histories](crossing.tsv) use the original length, fixed
magnetic endpoints, both upstream pressure choices and eight seeds.
No sampling window or reference value changed.

| Pressure | Table 1 overshoot, maximum 1.32 | Mach 10 potential | Mach 10 reflected fraction |
| --- | ---: | ---: | ---: |
| Zero slope | **1.343930 ± 0.002373** | 0.685760 ± 0.001546 | 0.268445 ± 0.000955 |
| Constant | **1.344294 ± 0.001856** | 0.684492 ± 0.001532 | 0.269227 ± 0.000979 |

At Mach 10 and zero slope the mean inlet density falls from 1.3231
to 0.9853. The pressure falls from 0.8393 to 0.5292. The
[screen](crossing-check.txt) checks five original gates per treatment.
The two Table 1 failures persist in every leave-one-out sample.

## Reproduction

These commands run from the repository root in PowerShell. Python
3.12.10 needs only the standard library. Both `verify.py` calls
return 1 after reporting the physical discrepancies. Invalid inputs
raise exceptions. The tests independently sum the deposited weights
and check eight deliberately corrupted data sets.

```powershell
$case = "benchmark/measurements/shock_boundary_2026_12_27"
python -B "$case/verify.py" replay
python -B "$case/verify.py" crossing
python -B "$case/test_checks.py"
```

Use Julia 1.13.5. We ran in a separate project pointing to a
frozen tree with FFTW.jl 1.10.0, FFTW_jll 3.3.12+0, MPI.jl
0.20.29 and SpectralOperators 0.1.10. Fresh resolution can differ.

```powershell
$case = "benchmark/measurements/shock_boundary_2026_12_27"
$work = Join-Path $env:TEMP ("hpic-leroy-" + [guid]::NewGuid())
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
julia @options "$case/replay.jl" "$work/replay.tsv"
if ($LASTEXITCODE) { throw "Replay failed" }
python -B "$case/verify.py" replay "$work/replay.tsv"
julia @options "$case/crossing.jl" screen "$work/crossing.tsv"
if ($LASTEXITCODE) { throw "Crossing run failed" }
python -B "$case/verify.py" crossing "$work/crossing.tsv"
```

Timings include different compilation costs on a shared Windows 11
Core Ultra 7 265K. The process memory high-water marks are rounded
up. The Julia measurements cover individual histories including the
two checks of the native schedules.

| Study | Wall seconds | Timed seconds | Cumulative timed allocations, bytes | Peak process MiB |
| --- | ---: | ---: | ---: | ---: |
| [Replay](replay-costs.txt) | [174.26](replay-time.txt) | 166.97 | 671,639,062 | 959 |
| [Crossing](crossing-costs.txt) | [81.01](crossing-time.txt) | 67.84 | 84,945,215 | 845 |
