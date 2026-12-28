# Moving to an NVIDIA PC

Use a fresh checkout of `main`. The Julia project describes dependencies
for the new host. Leave the previous machine's compiled cache and
machine-specific preferences behind. Record the commit before testing.

```sh
git clone --branch main https://github.com/jake-w-liu/HybridPlasmaPIC.jl.git
cd HybridPlasmaPIC.jl
git rev-parse HEAD
julia --version
nvidia-smi
```

## December 26 workstation

The checkout began at `6b75cade` on Windows 11 Pro 10.0.26300, with
Julia 1.13.5, a 20-core Intel Core Ultra 7 265K, 63.37 GiB visible RAM
and one NVIDIA RTX PRO 4000 Blackwell (SM 12.0, 24,467 MiB, WDDM
driver 596.36). The system compiler is CUDA 12.8.93. The Julia packages
selected artifact runtimes 13.4.0 and 13.5.0, cuFFT 12.4 and 12.5
respectively. Both used MPI.jl 0.20.29. The local test environment uses
two Julia threads, one OpenBLAS thread and three precompile workers.
The [baseline CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51951783015)
passed all 11 jobs. The two device runs each had 2,476 passes,
two failures and 12 errors. See the [defect tracker](DEEP_DEBUG_TRACKER.md)
for the CUDA lowering and thermal fixes and the [workstation comparison](CUDA_HYBRID_COST.md)
for synchronized timings and transfers.

The later [standalone suite logs](../benchmark/measurements/cuda_workstation_2026_12_27/)
at `7b3efdc9` recorded 74,052 passes per CUDA version. These counts
cover one physical GPU. The failed CPU MPI reference on that revision
and the subsequent CI correction are recorded in the [audit log](DEEP_DEBUG_TRACKER.md).

At `0c6d31f0`, [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/0c6d31f0-6.4.1.txt)
and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/0c6d31f0-6.txt)
passed 81,753 checks each outside MPI. Both processes used one Julia
thread and one OpenBLAS thread. The two runs shared the workstation.
Their test times of 35 min 05 s and 33 min 24 s include compilation.

## First device run

Use Julia 1.13 or later on the NVIDIA PC. Run from the checkout root
outside an MPI launcher. Each suite launches its own three-rank host
check. Run the two CUDA.jl environments separately and retain the output
of each.

```sh
julia --startup-file=no tools/cuda_tests.jl 6.4.1
julia --startup-file=no tools/cuda_tests.jl 6
```

[`cuda_tests.jl`](../tools/cuda_tests.jl) creates a temporary project,
develops this checkout, installs MPI and CUDA.jl, prints package versions
and launches the full `device/cuda` selection in a fresh process.
The first command pins the minimum CUDA.jl version. The second resolves
a supported 6.x version. Neither command adds a dependency to this checkout.
Check the exit status and look for `device/cuda_hybrid.jl` in the test
output, with the device and driver information printed by CUDA.jl.
The host tests alone do not exercise a kernel.

The [device workflow](../.github/workflows/devices.yml) provides the
same entry point for a GitHub runner labelled `self-hosted`, `linux`,
`x64` and `cuda`. Once that runner is connected, use
`gh workflow run devices.yml --ref main -f cuda=true -f metal=`.
Check both CUDA jobs and their logs. Each job records the source revision
in its artifact name. A standalone run does not require a registered runner.

## What counts as evidence

| Check | What it establishes |
| --- | --- |
| [Host checks](../test/device/cuda_host.jl) and [three-rank restore](../test/device/cuda_host_repartition.jl) | Extension loading, admission of the six reference trajectories on the CPU, cuFFT handle checks, saved-state compatibility and redistribution up to resident allocation. At `a34fc618` each host job passed 2,474 assertions on [CUDA.jl 6.4.1](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51936386500/job/160576789055) and [6.6.0](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51936386500/job/160576789354). |
| [Hybrid device tests](../test/device/cuda_hybrid.jl) | Require working CUDA and cuFFT, print device information, disable scalar indexing and compare resident hybrid steps, restart, rejection and CAM-CL behavior with the stated controls. The six corrected trajectories ran on both CUDA versions. See the [Cartesian tests](../test/device/cuda_cartesian.jl) for the wider model. |
| [Multi-GPU electrostatics](CUDA_MPI_ELECTROSTATIC.md) | Requires distinct physical GPU parents for ranks on the same host. The three-rank host test supplies no evidence about device transport. Check rebalance and changed-layout continuation on actual devices. |

## Qualification still needed

Follow [P12–P15](OPENCODE_IMPLEMENTATION_HANDOFF.md#p12) and the
[support matrix](OPENCODE_SUPPORT_MATRIX.md#model-family-rows) for the
required model and backend combinations. The first run covers only a
subset. Record the GPU model, driver, Julia and package versions, mesh,
marker count, seed and reference error with each result. Measure setup,
warm steps, diagnostics, saving, loading, peak memory and transfers at
matched accuracy. Repeat on multiple GPUs and nodes where required.
Physical Metal qualification still needs Apple hardware.

## Continuing qualification

Both standalone device runs passed 8,967 checks at `1429063b` and
14,157 at `3086ee84`. The full logs for
[the minimum CUDA.jl version](../benchmark/measurements/cuda_workstation_2026_12_27/3086ee84-6.4.1.txt)
and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/3086ee84-6.txt)
include the on-device tests, the separate host check and the version reports.
At [`2962f46e`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52002553074)
all 11 hosted jobs passed. The standalone [6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/2962f46e-6.4.1.txt)
and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/2962f46e-6.txt)
runs each passed 15,322 assertions in fresh projects. Registry downloads
reported DNS failures, so Pkg resolved against the local registry.
These runs precede the newer explicit Gauss checks and Cartesian CGL.
At `a9498813` both physical suites passed 82,223 assertions.
[CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/a9498813-6.4.1.txt)
took 33m58.4s and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/a9498813-6.txt)
took 31m59.4s in the device test harness. These runs predate the
[change to the implicit work reduction](../benchmark/measurements/implicit_work_2026_12_28/README.md).
The [Cartesian solver](CUDA_CARTESIAN_HYBRID.md) now admits D1–3
isothermal, quadratic, [algebraic CGL](CUDA_CARTESIAN_HYBRID.md#algebraic-cgl-pressure) and evolving-pressure electrons with four ion
shapes at both precisions. Conducting pressure includes constant and
Spitzer transport with optional harmonic saturation.
Resistivity, hyperresistivity and charge-weighted mixtures have
separate restart schemas. The [paired D1 timings](CUDA_HYBRID_COST.md)
include the failed historical drift comparisons and a second run
with the same motion checks on both sides. The [distributed spectral](DISTRIBUTED_IMPLICIT_EM.md)
and [device Yee](CUDA_IMPLICIT_YEE_EM.md) implicit electromagnetic solvers
have different discretizations. Keep independent accuracy, restart and
resource gates for each. One GPU cannot demonstrate multi-GPU migration
or rebalance.

Keep the [package status](OPENCODE_PACKAGE_STATUS.md) and
[scientific limits](DECEMBER_26_AUDIT.md) with the checkout.
No release tag is implied by a passing device suite.
