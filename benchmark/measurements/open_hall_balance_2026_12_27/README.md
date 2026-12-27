# Case 41 shock profiles and restart energy

## Sensitivity to the reported seed variation

[profiles.jl](profiles.jl) uses the published means and standard errors of
the four-seed [axial campaign](../../../validation/41_open_hall_shock/run_51974675496/README.md).
It checks the original three failing metrics at all 49 fixed distances
from the front, with no shifts or changes in the 5% limit. The
[output](profiles.txt) also keeps the input table digest with LF line endings.

Allow each mean to move independently in either direction by up to
`k` times its own reported standard error. The table gives lower bounds
on the resulting RMS gap, expressed as a fraction of the reference jump.

| Observable | Published gap | Lower bound for k = 1 | Lower bound for k = 2 | Peak location |
| --- | ---: | ---: | ---: | ---: |
| Ion density | 7.753% | 6.483% | 5.385% | −7.5 dᵢ |
| Magnetic field Bz | 6.670% | 5.807% | 5.030% | −9 dᵢ |
| Electron pressure | 7.753% | 6.483% | 5.385% | −7.5 dᵢ |

Let `H` and `R` denote the fine Hall and zero-endpoint-rate reference
profiles. Let `h` and `r` be their respective standard errors. At each
sample the smallest possible absolute gap is
`max(0, abs(H − R) − k(h + r))`. Take the RMS of these 49 minima.
Divide by an upper bound on the reference jump. For that bound take
the original absolute difference of the first and last five sample
means, then add `k` times the sum of the corresponding two means of
`r`. These extremes need not be attainable together, so the result
is conservative. This deterministic sensitivity test assigns no
probability to the simultaneous perturbations. The isothermal law
`pe = 0.5 n` explains the identical relative errors in density and pressure.

Changing the comparison to the zero-exterior-flux reference removes
93.66% of the squared density and pressure differences and 93.91% of
the squared magnetic difference. These fractions use unnormalized
sums of squares on the same 49 points. With the original denominator
the remaining gaps are 1.952% and 1.647%. With each reference's own
denominator the published zero-flux gaps are 1.957% and 1.711%.
The original comparison still fails.

## Flux jumps and energy

Across the base, mesh, timestep, marker and birth refinements, every
individual signed residual in [the 20 Hall runs](../../../validation/41_open_hall_shock/run_51974675496/seeds.txt)
was negative. The four-seed means thus pass without cancellation of
opposite signs. The magnetic flux estimate uses the mean ion flow.
Faraday flux uses the transverse electric field. The energy measure
subtracts magnetic penalty work from the midpoint of the cumulative
residual interval and divides by the net energy of particle exchanges.

| Relative residual | Fine mesh mean | Range over 20 runs | Limit on the absolute mean |
| --- | ---: | ---: | ---: |
| Mass flux | −1.611% | −1.874% to −0.491% | 5% |
| Magnetic flux | −2.600% | −2.943% to −1.509% | 5% |
| Momentum flux | −2.127% | −2.400% to −1.517% | 5% |
| Faraday flux | −2.235% | −2.578% to −1.115% | 5% |
| Created energy | −0.353% | −0.578% to −0.227% | 2% |

## Restart corruption and continuation

[restart.jl](restart.jl) uses seed 1 and the resistive shock driver with
128 × 1 cells, 64 markers and 64 inflow markers per cell. It records a
checkpoint after a step of 0.01 and continues by 1/128. The original
[writer](write.txt) accepted a file with one added to both endpoints
of the first cumulative energy residual while the last report stayed
unchanged. The error propagated to the next step, giving 1.00210268
instead of 0.00210268. The repaired [reader](read.txt) rejected the same
change and preserved its destination. In a new Julia process the reader
restored both versions of the intact raw and archive files. All four
agreed on the digest of every checkpoint leaf before and after continuation.
The two trajectories still agreed at step 18 with 8,283 retained markers.

These short runs test restart integrity. They do not sample the late
shock profiles or rerun the full campaign. The timings below are
local medians on a shared workstation. Each row has one warmup, then
seven samples, or 15 for evolution. The evolution samples are consecutive
steps. The logs include all samples and peak process memory.

| Operation | Original ms | Repaired ms | Original bytes | Repaired bytes |
| --- | ---: | ---: | ---: | ---: |
| Setup | 5.55 | 6.49 | 3,104,101 | 3,104,101 |
| Step | 13.47 | 14.28 | 2,751,799 | 2,755,388 |
| Diagnostics | 0.98 | 0.97 | 411,538 | 411,506 |
| Raw save | 27.52 | 31.69 | 4,340,033 | 4,772,903 |
| Raw load | 16.83 | 19.55 | 5,184,361 | 5,611,324 |
| Archive save | 69.07 | 73.42 | 6,005,169 | 6,438,311 |
| Archive load | 18.40 | 18.99 | 5,728,960 | 6,155,628 |

The extra checkpoint work verifies the latest opening charge, energy
change and enthalpy from the saved moments and magnetic field. Earlier
field states are absent, which limits how much of the cumulative history
can be independently reconstructed.

## Reproduction

Run from this directory. `profiles.jl` needs only Julia. For the two
restart processes, use projects with HybridPlasmaPIC and MPI. Point
`OLD` to the project with the source before the repair at `6ae2c612`
and `NEW` to the repair at `b8eef1a5`. Use the same initially empty scratch
directory `DIR`. The logs record the digests of the two relevant source
files during concurrent work on this checkout. The recorded environment
was Julia 1.13.5 on Windows with an Intel Core Ultra 7 265K. Set
`OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. The script also sets
BLAS and FFTW to a single thread.

```sh
julia --startup-file=no --threads=1 profiles.jl
julia --startup-file=no --threads=1 --heap-size-hint=512M --heap-target-increment=144M --gc-sweep-always-full -O0 --project=OLD restart.jl write DIR
julia --startup-file=no --threads=1 --heap-size-hint=512M --heap-target-increment=144M --gc-sweep-always-full -O0 --project=NEW restart.jl read DIR
```
