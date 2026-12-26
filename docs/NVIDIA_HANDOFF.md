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
| [Hybrid device tests](../test/device/cuda_hybrid.jl) | Require working CUDA and cuFFT, print device information, disable scalar indexing and compare resident hybrid steps, restart, rejection and CAM-CL behavior with the stated controls. These need a physical run. |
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

## Implementation work after the first device runs

The [periodic CUDA hybrid](CUDA_HYBRID.md) currently uses D1 Float64
particles with CIC or TSC. After P13 qualifies those paths, P14 still
needs two and three spatial dimensions, Float32 and additional particle
shapes. Record separate trajectory, convergence, restart and transfer
measurements for each extension.

The [coupled implicit Maxwell solver](IMPLICIT_YEE_EM.md#package-gates)
has CPU results. P18 and M034 require domain ownership and device
execution once the corresponding explicit operators qualify. The
[CUDA electrostatic solver](CUDA_IMPLICIT_ELECTROSTATIC.md) solves a
different system and has its own acceptance checks.

Keep the [package status](OPENCODE_PACKAGE_STATUS.md) and
[scientific limits](DECEMBER_26_AUDIT.md) with the checkout.
No release tag is implied by a passing device suite.
