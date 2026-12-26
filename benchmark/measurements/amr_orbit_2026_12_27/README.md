# Counterstreaming clouds on graded and uniform meshes

The [contract](contract.md) sets the problem and limits. Two oppositely
charged clouds pass through each other and the interface between two
dielectrics. The [Julia driver](orbit.jl) advances both species with
the production 2D solver. The [Python reference](reference.py) uses
one-dimensional Gauss integration at fixed voltage. The clouds are
uniform in y, so this reduction is exact.

The [results](reference2.txt) cover 18 trajectories, [186 samples](trajectory.tsv)
and [1,092 final leaf fields](fields.tsv). With the same spatial projection
and step, the largest orbit, energy, plate work and leaf field errors were
2.23 × 10⁻¹⁶, 2.09 × 10⁻¹⁶, 6.47 × 10⁻¹⁵ and 3.43 × 10⁻¹⁵ respectively,
rounded up. The work check uses the right plate charge from Gauss's law.

| Error at 16 steps | N = 4 | N = 8 | N = 16 | Orders |
| --- | ---: | ---: | ---: | ---: |
| Graded orbit | 1.531e−3 | 3.390e−4 | 7.944e−5 | 2.175, 2.094 |
| Uniform orbit | 3.277e−4 | 7.626e−5 | 1.946e−5 | 2.103, 1.971 |
| Graded versus uniform orbit | 1.207e−3 | 2.635e−4 | 6.014e−5 | 2.196, 2.132 |
| Graded final field energy | 3.813e−4 | 9.372e−5 | 2.402e−5 | 2.024, 1.964 |
| Uniform final field energy | 1.698e−4 | 4.163e−5 | 1.078e−5 | 2.028, 1.950 |

The spatial errors use continuous space at the same kick times. For
the separate time refinement against RK4 on each mesh, the 12 orders
were 1.966–2.002. The largest change on doubling the RK4 steps from
256 to 512 was 2.09 × 10⁻¹². With continuous space and RK4, the maximum
energy residual after charging the plates was below 9.90 × 10⁻¹⁴.
Against that trajectory the finest graded and uniform meshes gave errors
of 8.08 × 10⁻⁵ and 2.12 × 10⁻⁵. Reversing the voltage, using unit
weights and interchanging the permittivities gave errors of 0.06989,
0.00185 and 0.00471 against the graded trajectory.

At N = 8 both meshes reproduced every state and diagnostic value at
steps 8 and 16 after raw and archive restarts from step 8 in a fresh
process. The [first comparison](check-run1.err) failed because the
benchmark helper descended into dictionary storage. [Checking the
entries](probe.txt) showed identical keys and indices for all four
maps after each restore and continuation. The driver now uses exact
dictionary equality for these integer maps and requires changing one
index to break equality. The [original one-cloud benchmark](original.txt)
passed its own unchanged gates. All three writers produced byte-identical
trajectory and leaf tables.

## Resources

On a Core Ultra 7 265K, the [writer](write-run2.tsv) and
[reader](check-run2.tsv) ran in 42.36 and 35.73 seconds. The largest
sampled process high-water marks were 2,533 and 1,725 MiB, rounded up.
The timed calls allocated 4.053 GB and 0.507 GB, including compilation.
At N = 16 and 16 steps, median complete steps took 8.79 ms and 5.60 MB
on 80 graded leaves and 12.78 ms and 8.48 MB on 128 uniform leaves.
The meshes have different errors. These short runs on a shared machine
do not establish a speed ranking.

[Process durations](times.txt) give mode, run, exit status and seconds.
Logs include initialization, steps, diagnostics, saving, loading and
continuation. Elapsed times include compilation. The [first writer](write-run1.tsv),
[first read](check-run1.tsv) and repeat with bounds checks on
[write](write-bounds.tsv) and [read](check-bounds.tsv) retain the
other attempts. The bounds-checked run passed both phases and the same
independent checks.

## Reproduce

These commands use PowerShell from the repository root. The recorded run
used Windows 11, Julia 1.13.5, FFTW.jl 1.10.0, FFTW_jll 3.3.12+0,
MPI.jl 0.20.29, SpectralOperators 0.1.10 and Python 3.12.10. The
Julia project was a separate local environment pointing at this source.
A new resolution can differ. The Python reference needs only the
standard library. The first two commands check the retained data alone.

```powershell
$case = "benchmark/measurements/amr_orbit_2026_12_27"
python "$case/reference.py" $case
if ($LASTEXITCODE) { throw "Retained data failed" }
$work = Join-Path $env:TEMP ("hpic-amr-" + [guid]::NewGuid())
$src = Join-Path $work "source"
New-Item -ItemType Directory -Path $src | Out-Null
git archive --output="$work/source.tar" 476d349ce28d0ce41d550a6f236d40eda27b916e -- src ext Project.toml benchmark/adaptive_dielectric_mode.jl
tar -xf "$work/source.tar" -C $src
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$options = @("--startup-file=no", "--threads=1", "--heap-size-hint=2G", "--heap-target-increment=512M", "--project=$src")
julia @options -e 'using Pkg; Pkg.instantiate()'
if ($LASTEXITCODE) { throw "Instantiation failed" }
julia @options "$src/benchmark/adaptive_dielectric_mode.jl"
if ($LASTEXITCODE) { throw "Original control failed" }
foreach ($name in "normal","bounds") {
    $out = Join-Path $work $name
    if ($name -eq "bounds") { $options += "--check-bounds=yes","--compiled-modules=existing" }
    julia @options "$case/orbit.jl" write $out
    if ($LASTEXITCODE) { throw "Writer failed" }
    julia @options "$case/orbit.jl" check $out
    if ($LASTEXITCODE) { throw "Reader failed" }
    python "$case/reference.py" $out
    if ($LASTEXITCODE) { throw "Independent check failed" }
}
```

This result covers one fixed, graded scalar electrostatic problem under
P27. Independent comparisons of evolving hierarchies, transverse structure
and electromagnetic plasma dynamics remain open.
