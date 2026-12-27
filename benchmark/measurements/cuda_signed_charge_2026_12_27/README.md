# Cancellation in signed electrostatic charge

On an RTX PRO 4000 Blackwell the default Cartesian scatter produced
charge −1 in an exactly neutral node. After an interval of 1/32 the
spurious field moved a charged tracer with zero statistical weight.
With `charge_sum=:signed_bins` the charge, field and tracer velocity
stayed zero in both precisions in D1–3. The default policy remains
available for existing configurations and restart files.

## Neutrality and rounding

Let p be the number of significand bits, a = 2ᵖ, b = 2^round(2p/3)
and c = 2^round(p/3). At the origin deposit the two weights a and 1
with unit charge, then a−b, b−c and c+1 with charge −1 in separate
populations. All are exactly representable. The first sum rounds to
a in field precision and loses the unit that would have cancelled
the last term. A tracer at the next node picks up a speed between
0.0041 and 0.0087. The [original run](bgearly.txt) on `7b3efdc9`
missed 18/18 zero checks. The [signed run](bins1demo.txt) passed all
18 using the same [NGP problem](tracer.jl).

The signed method forms each contribution in Float64 from charge,
marker weight, the stencil factors and inverse cell volume using
exponent scaling. It sums those **represented products** and the
background exactly in integer bins. Product and stencil rounding
remain. Each node rounds once to Float32 or Float64, with ties to
even. Nonzero subnormal or nonfinite final charge is unsupported.
One marker can visit the same node more than once on short axes.
The bound on the number of terms includes these repetitions and
the background. Up to 2³⁸ signed digits of magnitude below 2²⁴ and
their carry fit in an Int64. The storage and marker bounds are
checked before allocation and again on changed counts.

The [rounding experiment](round.jl) reverses 12 contributions in
each of 32,768 rows per precision. Four cancelling pairs span the
admitted exponent range. The remaining entries include midpoints
with a perturbation 72 bits below the half unit. Both
[6.4.1](binexact641.txt) and [6.6.0](binexact6.txt) agreed with
the exact dyadic reference, including the 11,898 Float32 and four
Float64 invalid outputs. In 5,411 Float32 rows, passing through a
Float64 sum would change rounding. A [first reference](binround641.txt)
used the default conversion of a large rational, which missed seven
Float64 roundings. An [intermediate check](binwide641.txt) still
converted back outside the wide precision scope. The final reference
proves equality with the exact sum at 2,200 bits and checks distance
to the original rational for each disputed result.

## Coupled tests and compatibility

The [device tests](../../../test/device/support/cuda_electrostatic_signed.jl)
include repeated periodic visits, direct Fourier sums, the projected
Gauss law, bath dynamics, rejected steps, corrupt restore and replay
of the last deposited charge. The focused signed charge tests passed
898/898 on [6.4.1](bins2dev641.txt) and [6.6.0](bins2dev6.txt).
A first test harness referenced a local outside its temporary directory
scope. Returning the accepted state from that block fixed the test.

The [writer](bins1wr.txt) on 6.4.1 saved initialized and advanced states
with and without a bath, for both precisions and D1 TSC, D2 CIC and D3
PCS. A [fresh 6.6.0 reader](bins1rd.txt) started with empty populations.
For each of the 48 raw and archive restores the state and the following
advance matched exactly after removing the runtime identifier. Changing
the device or Fourier plan can change a bitwise replay.

## Memory, copies and elapsed time

The [coupled trial](coupled.jl) puts four CIC markers per cell in each
of two species. A sinusoidal 1/64 imbalance drives the field. Each row
gives the median of 21 synchronized full advances per policy after
three warmups, alternating the order. Measurements on this shared
workstation include interference from other runs.

| CUDA.jl | type | grid | default μs | signed μs | default host B | signed host B |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [6.4.1](bins1cost641.txt) | Float32 | 64² | 629.7 | 621.7 | 44912 | 43840 |
| 6.4.1 | Float32 | 16³ | 856.9 | 795.9 | 53008 | 52016 |
| 6.4.1 | Float64 | 64² | 731.0 | 721.5 | 41168 | 39888 |
| 6.4.1 | Float64 | 16³ | 820.0 | 972.9 | 46720 | 45440 |
| [6.6.0](bins1cost6.txt) | Float32 | 64² | 662.8 | 631.8 | 23904 | 23504 |
| 6.6.0 | Float32 | 16³ | 805.6 | 754.2 | 28160 | 27856 |
| 6.6.0 | Float64 | 64² | 711.9 | 711.5 | 22192 | 21808 |
| 6.6.0 | Float64 | 16³ | 839.4 | 823.9 | 24832 | 24832 |

Float64 D3 on 6.4.1 took 18.6% longer. Neither policy consistently
wins on elapsed time. Per-step median device allocations were unchanged
at 8–64 B. The traces recorded four downloads totalling 76 or 80 B
and one 8 B upload in both policies. All comparisons passed 64ε
for the Gauss residual and the maximum differences in charge, field
and velocity. The default 8 B per grid node of persistent scatter
scratch becomes 720 B for Float64. For Float32, exponent bounds
reduce 90 bins to 56, saving 37.8% and leaving 448 B per node.
Even this smaller buffer is 56 times the default. No claim of
large-grid throughput follows from these 4096-node measurements.

## Reproduction

Run Julia 1.13.5 outside MPI on a physical NVIDIA device with CUDA.jl
and cuFFT. Use one Julia and BLAS thread. The signed runs used the
production sources of `7b3efdc9` with the signed changes in this commit.
Set the active project to the checkout and requested CUDA version.
From this directory run the following commands. The original tracer
command is expected to fail its exact zero checks.

```text
julia --startup-file=no tracer.jl original
julia --startup-file=no tracer.jl signed
julia --startup-file=no round.jl
julia --startup-file=no coupled.jl cost
julia --startup-file=no coupled.jl write DIR
julia --startup-file=no coupled.jl read DIR
```

Use a fresh DIR shared by the two processes. Switch from 6.4.1 to
6.6.0 between write and read. From the repository root run
`julia --startup-file=no test/runtests.jl device/cuda_electrostatic_cartesian.jl`
in each environment.
