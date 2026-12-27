# CUDA heat at the lower end of the Float64 product range

The [driver](temperature.jl) uses two stationary NGP markers, one in
each unit cell, with unit charge, mass 1024, γ = 2, κ = 1/8 and no
magnetic field. Only the Nyquist mode varies, so the odd pressure
gradient vanishes. The opening rate depends on ΔΘ = p₂/n₂ − p₁/n₁.
The independent calculation uses the exact rational values of the
stored inputs before conversion to Float64.

| Operator | First rate | Last rate |
| --- | --- | --- |
| Paired faces | ΔΘ/4 | −ΔΘ/4 |
| Spectral | π² ΔΘ/16 | −π² ΔΘ/16 |

## Failure and correction

The [writer](writer-641.txt) used an export of `bc20c2fa` with
CUDA.jl 6.4.1. It saved six raw checkpoints and six archives before
finishing with 20 passed and 10 failed assertions. Both operators
lost the rate in a direct device evaluation and in stage one of
`step!`. Two checks of the pressure after the step also failed.

* For s = 2⁻⁵⁰⁰ and u = 2⁻⁵², set p = s(1, 1+u) and
  n = s(1+u, 1+2u). The numerator p₂n₁ − p₁n₂ is 2⁻¹¹⁰⁴.
  The two cross products and the denominator are normal. The rate at
  the first cell should be 1.2325951644078301 × 10⁻³² for paired faces
  and approximately 3.041306664850245 × 10⁻³² for the spectral solver.
  The pressure increment at dt = s/32 rounds away even with the
  corrected rate.
* For x = 1.25 × 2⁻²⁸, set p = s(1, 1+3x) and n = s(1−x, 1+2x).
  Use dt = 5s for paired faces and 2s for spectral heat. The two
  intermediate half steps round to the opening pressures. The full
  trial lowers p₁ to `prevfloat(s)`. The weighted RK4 sum lowers the
  final p₁ by the same amount. The original solver gave this result
  for s = 1. At s = 2⁻⁵¹¹, the lost residual was −3x²s². It returned
  unchanged pressures.

The [corrected subtraction](../../../ext/cuda_hybrid/cartesian_heat.jl)
uses an exact power of two to keep the product tails in range and
retains the original normal-product and finite-result checks. A
nonzero gradient must survive the final conversion. The [new policy](../../../docs/CUDA_CARTESIAN_HYBRID.md#spectral-heat-transport)
selects the previous arithmetic only when replaying an older interval.

## Restart and rejection

The [bounds-checked CUDA.jl 6.4.1 reader](reader-641.txt) passed all
150 checks on the same base with the Cartesian heat changes. A fresh
process loaded each old file, checked all saved values apart from
runtime provenance, tested a zero interval and rejection, wrote a
second raw file and restarted again. The next positive step used
policy 2. Giving a policy-1 endpoint the new tag, making the opposite
change or supplying an unknown tag failed without changing the
destination. The four added [device testsets](../../../test/device/cuda_cartesian_faces.jl)
passed a further 42 assertions in the same process.

The [CUDA.jl 6.6.0 reader](reader-660.txt) passed the same 192 checks
using files from the 6.4.1 writer. It also compared 5,085 device
subtractions with independently rounded rational differences. The
sweep spans products near 2⁻⁹¹⁰ through 2⁻¹⁰²² with five density
scales, four perturbations in both directions and a uniform ratio.
All rows were admitted and matched exactly at Float64 precision.

The [first reader trial](initial-reader-excerpt.txt) used 10dt for
each refusal. In the first small-rate case that interval was only
10s/32 and passed the diffusion bound. Four such steps advanced the
models, failing four refusal checks and twelve subsequent state
checks. The driver now uses max(10dt, 10s) for refusal and checks that
10s/32 succeeds separately. The production bound is unchanged.

## Reproduction

Use a project for each tree with CUDA, MPI and the corresponding
checkout. Run the driver from this directory with the old project
first. Retain the output directory after the expected failures.
The measurement used Julia 1.13.5 with one thread on Windows on an
RTX PRO 4000 Blackwell with driver 596.36. Scalar indexing was
disabled. Other jobs shared the device, so timings were excluded.

```sh
julia --startup-file=no --threads=1 --heap-size-hint=900M --project=OLD temperature.jl write DIR
julia --startup-file=no --threads=1 --heap-size-hint=900M --check-bounds=yes --project=NEW temperature.jl read DIR
julia --startup-file=no --threads=1 --heap-size-hint=900M --project=NEW temperature.jl read DIR sweep
```

Run `test/runtests.jl device/cuda_cartesian_faces` at the checkout
root for the full paired face suite. The historical files in this
experiment cover isotropic Float64 schemas 8 and 15.
