# Device projection on a periodic line

Float64 CIC and TSC use the Cartesian device reduction for both
ordinary and relativistic motion. Two persistent scalars cost 16
bytes per stepper. Both FFT arrays hold partial results before the
forward transform. The reference subtraction, scale, normalization
and restore checks use the same physical definitions as before.

The ordinary solve records the first failure across scatter, charge
assembly and the two transforms. It reads the status once after the
inverse. The relativistic path retains a distinct check of its signed
charge bins. Invalid intermediate modes store zeros to keep the
inverse input defined on a rejected step. A regression makes the
first species overflow, checks the reported category and accepted
state, and then reuses the stepper.

## Physical results

On one RTX PRO 4000 Blackwell under Windows, driver 596.36, the
[CUDA.jl 6.4.1](r386test641.txt) and [6.6.0](r386test6.txt)
runs each passed 9,760 assertions. Each used
`test/runtests.jl device/cuda_electrostatic device/cuda_cartesian_extent`.
This includes projection with short blocks, ordinary and proper
motion, 65,537 cells, failure recovery and checkpoint replay.

For each release, all eight final byte digests agreed across the
two control and two candidate runs. Median step times fell by
26.61–40.63% with ordinary motion and 1.86–23.32% with proper motion.
For example, the 16,384-cell TSC case with ordinary motion on 6.4.1
went from 1.401 to 0.832 ms. The [full table](comparison.txt)
includes observed host and device allocation bytes per step. The
median device allocation fell to zero for all 6.4.1 samples and the
two smaller lines on 6.6.0. On 6.6.0 the larger lines still allocated
524,288 and 8,400,896 device bytes per step, down by 408 and 1,584
respectively. These are allocation counts in bytes reported by
`CUDA.@timed`, independent of memory pool reuse. They do not
measure physical transfer volume.

## Reproduction

Use Julia 1.13.5 with one Julia compute thread, no interactive
thread, one BLAS thread, bounds checks enabled, a 1G heap hint and
optimization level 1. For A use `c056b93f`. For B apply this change to
the line kernels, ordinary stepper and relativistic stepper on A.
Run [line.jl](line.jl) outside MPI in a separate process per
revision and release, with the corresponding package source
developed into each pinned CUDA environment. The chronological
order was [A1](r386costa1.txt), [B1](r386costb1.txt),
[B2](r386costb2.txt), [A2](r386costa2.txt), [A3](r386costa3.txt),
[B3](r386costb3.txt), [B4](r386costb4.txt), [A4](r386costa4.txt).
Indices 1 and 4 used 6.4.1. Indices 2 and 3 used 6.6.0.

Two populations move on a periodic mesh with disjoint supports
within each population. This avoids nondeterministic atomic order
in the endpoint comparison. Hashes cover the electric field,
charge, positions, velocities, weights, identifiers, tags and any
proper velocities after 176 steps. Each process passed 48 checks.
Each trajectory starts with 16 warm-up steps and ten timed batches
of 16 steps each. Run `python -B compare.py` to check the logs and
pool trials 1–9 per revision and release. The reduction excludes the
first batch from every timing. This shared workstation also ran CPU
jobs. The small differences can fall within run-to-run variation.
These cases do not establish a speedup for arbitrary populations.
