# Fixed radix-2 arithmetic in the coupled controller

The [earlier FFTW experiment](planner.md) showed that the same processor
can generate two histories for one input if it plans the transforms
differently. The option `spectral_plan=:fixed_radix2_v1` specifies the
order of the arithmetic for a new run. It has its own checkpoint schemas.
The spectral signature covers the roots and their policy, and the reader
still repeats each recorded trial.

## Workload

The [driver](radix.jl) uses a periodic domain with successive sides
3/2, 3/4 and 3/8. Each surface or volume uses the first two or three
sides. Each of two mobile populations has 16 markers of weight 1/16.
Charges are −1 and 1, masses 1 and 4. Positions, velocity components
and a transverse electric field come from `Xoshiro(30)`. The initial
longitudinal electric field is 4. With `c=1`, the requested step is
`h=1/(8*maximum(n))` and the nominal intervals are 2h and 3h.

An [initial run](radix-pilot.txt) with zero longitudinal seed stopped
at the 1,024-cell Float32 line. The two branches deposited identical
endpoint charge. At that resolution the displacement from a force of
order one over one step is of order 10⁻⁸. The repeated experiment
sets the longitudinal seed to 4 in **all** profiles and retains the
requirement that the two charge arrays differ. This is a restart test,
with a deliberately resolved source difference. It is separate from
the [Case 50 convergence criteria](../../../validation/50_coupled_error_control/README.md).

| Schema | Model | Cells | Shape | Particle tolerances | Second Maxwell correction |
| ---: | --- | --- | --- | --- | --- |
| 28 | EMPIC1D | 64 | CIC | scalar | no |
| 29 | EMPIC | 8 | TSC | per population | no |
| 30 | EMPIC | 8 × 4 | PCS | scalar | no |
| 31 | EMPIC | 4 × 2 × 8 | PCS | per population | no |
| 32 | EMPIC | 4 × 2 × 8 | CIC | scalar | yes |
| 33 | EMPIC | 8 × 4 | TSC | per population | yes |
| 34 | EMPIC1D | 1,024 | PCS | scalar | yes |
| 35 | EMPIC | 64 | PCS | per population | yes |
| 28 | RadiatingEMPICStepper | 8 | CIC | scalar | no |
| 29 | CollisionalEMPICStepper | 8 | TSC | per population | no |

The last two rows use the schema of the inner coupled model. The
relativistic radiating populations have coefficients 1/8 and 1/16.
The Coulomb run uses full-time endpoint collisions and `Xoshiro(5)`.

## Compare in fresh processes

Use one thread, the same dependency versions and a new directory in
each writer command. The probes forget FFTW wisdom in their process.
The runs used Windows on an Intel Core Ultra 7 265K, Julia 1.13.5,
FFTW.jl 1.10.0 and SpectralOperators 0.1.10.

```sh
study=benchmark/measurements/coupled_2026_12_27
julia +1.13.5 --startup-file=no --threads=1 --project=. -O0 --check-bounds=yes "$study/radix.jl" write fixed
julia +1.13.5 --startup-file=no --threads=1 --project=. -O0 --check-bounds=yes "$study/radix.jl" check fixed
julia +1.13.5 --startup-file=no --threads=1 --project=. -Cgeneric -O0 --check-bounds=yes "$study/radix.jl" check fixed
```

The writer separately records the transform fingerprints of the supplied
native grid and the fixed grid the controller actually uses. It saves
the full checkpoint and archive after one call. It then takes a second
step and records that uninterrupted state. Before constructing each
destination, the reader trains forward and inverse FFTW plans on
scratch of the same size and precision. Each load must reproduce all
typed saved values, including signed zeros, and the uninterrupted
second state. The probe fingerprint is an extra check on the plan,
independent of these full comparisons.

The [writer](radix-write.txt) saved 20 distinct histories. The
[trained reader](radix-check.txt) continued all 40 files. The native
probe changed in six Float32 and three Float64 profiles. All nine
were lines. For the plane and box, this training did not change the
probe. The fixed signatures agreed everywhere. On the 8, 64 and 1,024
lines, the production signatures also matched the [direct DFT
study](planner-radix.txt) of the standalone transform.

The [generic CPU repeat](radix-generic-check.txt) read those same files
after moving the shared roots and their digest into a single table.
It continued all 40, again with nine changed native probes. The table
and plans are reconstructed outside the serialized state. Both Julia
targets ran on the same processor.

The [file inventory](radix-files.tsv) lists the SHA-256 digest and size
of each input. Raw files occupied 43,332–642,602 bytes and archives
43,817–643,079 bytes. These identify the files used in this experiment.
The replay comparison operates on the decoded values, so differences
in how Julia serializes shared objects cannot mask a changed state.

## Linux writers and Windows reader

Both writers ran the same [driver](radix.jl) at `d25a8177` with
`write results`, one Julia thread, `-O0 --check-bounds=yes` and the same
Julia 1.13.5, FFTW.jl 1.10.0 and SpectralOperators 0.1.10 as the Intel
reader. The Linux x86-64 job identified an AMD EPYC 7763. The other
job reported an unknown model and stamped AArch64 in the checkpoint.
The two native CPU targets were `haswell,-rdrnd` and `generic` respectively.
The GitHub runs produced these `results-0` archives, verified against
their published SHA-256 digests before extraction.

| Writer | Artifact | SHA-256 |
| --- | ---: | --- |
| [x86-64](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52042777196) | 17949470948 | `d286d3997a91b7b377679efb7fc2b621433a15605cdbffbd5ab90c3ea4b78e03` |
| [AArch64](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52042781714) | 17948214307 | `2515982b94e7a6f7bf56d4ac281066d7862d3c670bf2f0beb46c667974871cfb` |

The ordinary reader stopped at the first Float32 collision composition
for [x86-64](radix-x86-ordinary-reader.txt) and
[AArch64](radix-arm-ordinary-reader.txt). These excerpts retain the
first error and exit code. The stochastic wrapper restricts restore to
the recorded Julia version, architecture, word size and operating
system. The [cross-platform reader](radix_cross.jl) requires this
specific refusal for each foreign collision file and compares the
state of the receiving simulation before and after rejection. All
other profiles use the original full-state comparison, including
the next step. No runtime field is replaced.

| Linux writer | Changed native probes among 18 portable profiles | Exact continuations | Collision files rejected with reader unchanged |
| --- | ---: | ---: | ---: |
| [AMD x86-64](radix-x86-write.txt) | 10 | 36/36 | 4/4 |
| [AArch64](radix-arm-write.txt) | 9 | 36/36 | 4/4 |

The [Windows x86-64 run](radix-cross.txt) used an Intel Core Ultra 7
265K. Each writer supplied nine deterministic profiles at each
precision. The eight controller profiles and the radiation wrapper
passed with both file formats. This establishes one step of exact
continuation in the two directions tested. Foreign stochastic
continuation, different providers and longer runs remain unqualified.
Only deserialize files from a trusted run.

```sh
julia +1.13.5 --startup-file=no --threads=1 --project=. -O0 --check-bounds=yes "$study/radix_cross.jl" rad-x86 rad-arm
```

## Independent checks

The [regression tests](../../../test/models/support/empic_radix_fft.jl)
compare translated complex impulses with their analytical spectra in
both directions. They also evolve a vacuum mode with wave number
`k=6π/L`, a zero-weight tracer and `c=1`. For `z=k*h`, the initial
cosine electric field acquires amplitude `1-z²/2`. The sine magnetic
field starts at zero and acquires amplitude `z` with Euler–Heun or
`z-z³/4` with the second correction. The tests check both fields and
exercise policy mismatches and a modified root.

The [bounds run](radix-verify.txt) passed 9,414 tests in 12 files.
An earlier run found one message mismatch in a setter refusal. Restoring
the expected error phrase in the implementation left the check unchanged.
The coupled restart file took 24.7 s. The collisional file took 68.1 s,
including 56.0 s of compilation, on the busy workstation. Its time
exceeded the [60 s target](../../../test/README.md#budgets) for hosted
runners. Hosted timings remain to be measured.

```sh
julia +1.13.5 --startup-file=no --threads=1 --project=. -O0 --check-bounds=yes test/runtests.jl models/coupled_empic models/empic_species models/empic_schedule_planning models/empic_restart models/full_pic models/radiating_empic integrators/collisional_empic models/empic_ngp_restart models/paired_empic
```

## Earlier native schemas

For the original [planner study](planner.md), the [new reader](radix-legacy.txt)
continued all 40 earlier files with empty wisdom. With trained wisdom it
replayed eight and refused the same 32 noncanonical trials. Each refusal
preserved the destination. No file was converted.

The [native driver](radix-native.jl) exercises every original coupled
schema on an eight-cell Float64 line. Its two mobile populations use
four markers each, a transverse field from `Xoshiro(33)` and one call
of length 1/64 before saving. The comparison checks the whole
checkpoint, diagnostics and one subsequent step independently for
each format. It uses ordinary in-range values for every spectral
policy. The [earlier range study](../../../docs/EMPIC_COUPLED_ERROR_CONTROL.md#replay-of-earlier-coupled-checkpoints)
covers additional extreme amplitudes.

The [pre-change writer](radix-native-write.txt) and
[current reader](radix-native-check.txt) agreed on all 24 raw input
digests. All 48 files reproduced the checkpoint, diagnostic values and
continuation. The writer and reader headers identify the source of the
coupled controller by SHA-256.

Point `prior` to a project for the source at `5a60cdca` and use the same
resolved dependencies as the current project.

```sh
julia +1.13.5 --startup-file=no --threads=1 --project="$prior" -O0 --check-bounds=yes "$study/radix-native.jl" write old
julia +1.13.5 --startup-file=no --threads=1 --project=. -O0 --check-bounds=yes "$study/radix-native.jl" check old
```

## Cost of constructing and advancing a model

```sh
julia +1.13.5 --startup-file=no --threads=1 --project=. "$study/radix.jl" cost
```

The [paired measurements](radix-cost.txt) use default optimization
for the solver on logical CPU 5. Each pair starts with the same native
grid and the same load. Setup includes constructing the particles and
model and initializing the fields. It includes building a private
grid and root tables for the fixed policy. It excludes constructing
the supplied native grid. Step time includes the first macro call and
its internal verification. The FFT column counts transforms through
initialization and that call.

After a warmup for each policy, nine pairs alternate which policy
runs first. The entries give medians as native / fixed. MB counts
allocated bytes in decimal millions. The pairs must have identical
work counters. Their fields can differ from rounding.

| Type | Profile | FFT | Setup ms | Setup MB | Step ms | Step MB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Float32 | 64 | 133 | 0.817 / 1.072 | 0.359 / 0.497 | 7.043 / 7.271 | 5.184 / 5.192 |
| Float32 | 8 × 4 | 194 | 1.524 / 1.683 | 0.705 / 0.851 | 7.303 / 7.175 | 5.508 / 5.706 |
| Float32 | 4 × 2 × 8 corrected | 222 | 2.396 / 2.572 | 1.013 / 1.207 | 18.006 / 17.766 | 11.644 / 11.726 |
| Float32 | 1,024 | 141 | 3.093 / 5.964 | 2.357 / 4.118 | 176.062 / 89.977 | 75.153 / 75.145 |
| Float64 | 64 | 133 | 1.097 / 1.237 | 0.367 / 0.535 | 7.872 / 7.469 | 5.312 / 5.321 |
| Float64 | 8 × 4 | 194 | 1.790 / 1.951 | 0.713 / 0.882 | 8.287 / 8.115 | 5.804 / 5.830 |
| Float64 | 4 × 2 × 8 corrected | 222 | 2.220 / 2.474 | 1.034 / 1.260 | 15.393 / 15.342 | 11.908 / 11.988 |
| Float64 | 1,024 | 141 | 3.517 / 6.474 | 2.584 / 4.639 | 95.154 / 76.992 | 73.460 / 73.533 |

Across the eight profiles median setup allocations increased by
19.2–79.5%. Median step allocations stayed within 3.6% of the native
values. On the six smaller profiles median step times stayed within
5.2%. The 1,024-cell timings varied widely. In Float32 the native
steps ranged from 77.7 to 256.1 ms and fixed steps from 78.3 to
346.7 ms. Other processes were active, and the timings include garbage
collection. The long-line medians provide little evidence of a speed
advantage. Sustained run cost and peak memory remain open.
