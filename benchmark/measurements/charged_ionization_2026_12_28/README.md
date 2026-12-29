# Ionization in a self-consistent electric field

[Case 49](../../../validation/49_reaction_statistics/README.md) isolates
reaction statistics with very small charges. These three independent
checks give the particles unit charge and advance the field and both
species. They cover periodic, serial, one-dimensional CIC coupling with
a cold target and constant cross section.

## Charged wave

See [contract.md](contract.md), [raw samples](verified/wave.tsv), [108 checks](verified/gates.tsv) and [run log](vg476wave.txt). The 400 runs gave 512 observations. All checks passed twice. The time study fixes 32 nodes and compares against a continuous-time CIC limit. Mesh tests hold h=1/16. Noise tests use 64 seeds per marker count. Quoted uncertainty is the leave-one-seed-out jackknife standard error.

| Observable | Fitted levels | Exponent ± SE | Accepted range |
|---|---|---:|---:|
| Electric mode time bias | h=1/8 to 1/64 | 1.05189 ± 0.05835 | 0.8–1.4 |
| Paired electric mesh differences | 4, 8, 16, 32 nodes | 1.95817 ± 0.00150 | 1.75–2.25 |
| Electric mode noise | 1024, 4096, 16384 markers per sign | 0.42828 ± 0.04373 | 0.30–0.70 |
| Birth fraction noise | Same | 0.47602 ± 0.05216 | 0.30–0.70 |

The mesh standard error covers sampling only. The independent modal recurrence predicts 1.95652 on this finite range. Its limiting order follows from the quadratic terms of the CIC factors. The finest absolute time and mesh errors were 0.0011911 and 0.0011551, each below 0.002. The reversed field sign, omitted cooling, missing newborn response and missing back-prime each exceeded the same tolerance accepted by the intended law.

The field reversed for every held-out realization at both amplitudes. The worst absolute error among the means of the normalized field, electron minus ion flux, newborn electron flux, birth fraction and normalized field energy was 0.0053231 against 0.010 allowed. The largest single-run total energy defect with binding restored was 0.0044011 of initial longitudinal kinetic energy. Newborn half-kick reconstruction returned exactly zero in all wave samples.

## Nonlinear and finite-rate tests

[Threshold experiment](threshold-contract.md) and [results](vg476threshold.txt). The field accelerated two separate groups across threshold at steps 2 and 3. Each produced two pairs. The zero-field controls stayed inactive. An 80-digit symmetry reduction predicted both fixed and changing timestep trajectories. The largest absolute error over the 320 slot observations was 2.22e-16 for Float64 and 1.1631e-7 for Float32.

[First-reaction experiment](passage-contract.md) and [12 checks](passage/gates.tsv). A stationary electron accelerated entirely by the self-consistent field. Before any reaction its relative orbit has a closed discrete cosine solution. A first reaction exhausts the neutral stock. We enumerated all six possible outcomes, then sampled 8192 seeds. All six frequencies and all three held-out mixture means were within 1.26 analytic standard errors. The largest endpoint error was 2.50e-16. Tests rejected absent acceleration, opening-speed sampling and an omitted speed factor.

## Reproduction

From the repository root, use a fresh output directory and an environment
with this package and FFTW. These runs used Julia 1.13.5, FFTW.jl 1.10.0,
SpectralOperators.jl 0.1.10 and Python 3.12.10, with one thread each
for Julia, BLAS and FFTW.

```sh
d=benchmark/measurements/charged_ionization_2026_12_28
out=charged-repeat
mkdir -p "$out/verified" "$out/nonlinear" "$out/passage"
julia --startup-file=no --threads=1,0 --project=. "$d/wave.jl" "$out/verified"
python "$d/threshold_reference.py" "$out/nonlinear"
julia --startup-file=no --threads=1,0 --project=. "$d/threshold.jl" "$out/nonlinear"
python "$d/passage_reference.py" "$out/passage"
julia --startup-file=no --threads=1,0 --project=. "$d/passage.jl" "$out/passage"
python "$d/passage_reference.py" "$out/passage" score
python "$d/crosscheck.py" "$out"
```

Run `python "$d/crosscheck.py"` alone to verify the retained results.
The [cross-check](crosscheck.txt) verifies the contract text with LF
endings, reconstructs the CSV files from TSV using [the original line
endings](tables.tsv) and checks their SHA-256 digests. With an output
directory it also requires exact reproduction of all seven CSV files.
This last comparison can depend on the platform.

The original [contracts](contracts.tsv) preceded each experiment.
The first wave launcher tried to hash an open checksum file after the
scientific run passed. Correcting the launcher and repeating the run
reproduced both wave tables byte for byte. A separate run of the
formatted scripts on the solver at `26fcd4cc` reproduced all seven files,
including the two independent reference tables. See the logs for the
[wave](vg476wave.txt), [threshold](vg476threshold.txt) and
[first reaction](vg476passage.txt). The measured costs include work
on a shared machine. These controls leave calibrated cross sections,
other geometries, electromagnetic and device evolution outside their scope.

The [optimization-level comparison](reductions/README.md) isolates a
platform-specific difference in the two field reductions. The documented
launch matched all seven hashes. Adding `-O1` reproduced all 512 field
vectors and 108 decisions but changed two CSV digests.
