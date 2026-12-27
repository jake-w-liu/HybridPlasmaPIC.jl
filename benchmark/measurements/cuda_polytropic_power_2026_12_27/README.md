# Cartesian polytropic electrons on one NVIDIA device

Julia 1.13.5, RTX PRO 4000 Blackwell, driver 596.36, Windows, outside MPI.
These are focused runs on `4ca238b7` plus the scaled pressure changes. Both
environments used a physical device with scalar indexing disabled. The
[solver description](../../../docs/CUDA_CARTESIAN_HYBRID.md#scaled-polytropic-pressure)
gives the pressure and energy conventions. The original quadratic policy
remains the default.

## Constitutive law and continuation

The added [device cases](../../../test/device/support/cuda_polytropic_power.jl)
passed 823/823 on [6.4.1](pg1dev641.txt) and [6.6.0](pg1dev6.txt). The
selection used the shared helpers from the Cartesian suite followed by
the new cases. These exercise D1–3, Float32 and Float64, all four
particle shapes across the set, dissipative mixtures, value range,
configuration and checkpoint corruption.

[Large binary powers](stress.jl) compares 32,768 positive inputs per
precision with a 256-bit calculation rounded to storage precision. Both
[6.4.1](pg1stress641.txt) and [6.6.0](pg1stress6.txt) classified every
case correctly under the normal-result requirement.

| Storage | Outside range | Largest error in units of eps(reference) | Normal results where direct host power produced zero or a nonfinite value |
| --- | ---: | ---: | ---: |
| Float32 | 12,133 | 0 | 5,426 |
| Float64 | 12,134 | 3 | 6,011 |

A [6.4.1 writer](pg1wr.txt) and [fresh 6.6.0 reader](pg1rd.txt)
covered six configurations in both priming states, each as a raw
checkpoint and an archive. All 24 loads matched the saved state apart
from runtime identification. The largest next-step discrepancy was
1.945 × 10⁻¹⁷ or less.

## Sound wave

For cold ions at unit density with zero magnetic field, use
p = n^γ/γ, γ in {4/3, 5/3, 3}. Write a for the stored reference
pressure and c² = γa. The [initial velocity](wave.jl) is A sin(2πx)
with A = 1/128. The linearized density perturbation divided by A is
−cos(2πx) sin(2πct)/c. Multiply by c² for pressure. The velocity sine
coefficient at the final half step is cos(2πc(t − h/2)). We sampled
four stratified markers per cell, TSC, n = 8, 16, 32, 64 and n steps.

**The quarter-period convergence gate remains open.** At t = 1/4,
[acoustic.jl](acoustic.jl) passed 72/84 checks on both
[6.4.1](pg1acoustic641.txt) and [6.6.0](pg1acoustic6.txt).
All finest errors were below 0.003. Velocity orders were 1.913–2.024.
The minimum adjacent orders for density and pressure were 1.189 and
1.176, below 1.7. All twelve failures are retained.

An [independent discrete calculation](symbol.jl) uses sampled TSC
derivatives D for deposition of particle displacement and TSC values G
for gathering force. For k = 2π the squared frequency is the real part
of i k c² mean(DG). The centered update advances the phase by
2 asin(hω/2) per step. At c = 1 it predicts signed density errors of
−0.003429, +0.000517, +0.000220 and +0.0000608. Cancellation near
the sign change gives an intermediate order of 1.23 even in this linear
calculation. The [phase controls](controls.jl) confirmed the sign at
each mesh. With the same four markers, the maximum discrepancy from
the discrete solution over the two durations was below 5.7 × 10⁻⁵.
At t = 1/8 the spatial orders were 1.846–2.036. This separate result
does not close the t = 1/4 gate.

The controls passed 272/276 on [6.4.1](pg1ctrl641.txt) and
[6.6.0](pg1ctrl6.txt). Four additional single-marker comparisons
exceeded 10⁻⁵ at A = 1/1024. [A nonlinear reference](nonlinear.jl)
uses distance-based TSC weights and the dense periodic derivative
π(−1)^(i−j) cot(π(i−j)/n) off the diagonal. With n = 16, 32 and n
or 4n steps, the largest absolute difference in position, velocity,
electric field, density and pressure was below 6.8 × 10⁻¹³.
At a TSC knot a marker crosses a jump in the second derivative.
As A decreased by factors of eight from 1/128 to 1/8192, the error
after division by A decreased with powers 1.0007–1.0104 there and
1.9998–2.0001 for a marker starting on a node. All 116 checks passed
on [6.4.1](pg1nl641.txt) and [6.6.0](pg1nl6.txt).

## Full step costs

[Rotating 21 trials](costs.jl) on a steady 64 × 64 CIC plasma with
16,384 markers gave these medians. Triples are default quadratic,
scaled γ = 2 and scaled γ = 5/3, in that order. The workstation was
shared. The timing samples do not establish a speed ranking.

| CUDA.jl | Storage | Time (ms) | Allocated host bytes | Device bytes per policy |
| --- | --- | --- | --- | ---: |
| [6.4.1](pg1cost641.txt) | Float32 | 14.220 / 13.777 / 14.728 | 278352 / 278544 / 278864 | 1152 |
| 6.4.1 | Float64 | 8.954 / 9.214 / 8.660 | 283888 / 284384 / 284368 | 2304 |
| [6.6.0](pg1cost6.txt) | Float32 | 5.974 / 6.075 / 6.661 | 118240 / 118432 / 118720 | 264 |
| 6.6.0 | Float64 | 8.366 / 8.889 / 8.531 | 128512 / 128992 / 128880 | 888 |

For each policy CUPTI reported 72 device-to-host copies totalling
1,308 bytes for Float32 or 1,392 for Float64, one 8-byte host-to-device
copy and three device copies totalling 49,152 or 98,304 bytes respectively.
The counts include status checks. No full field crossed to the host.

## Reproduction

Run at the repository root with a Julia environment containing this
checkout and the indicated CUDA.jl version. Use separate processes for
each line. Repeat the tests and probes under each runtime. Run the
writer under 6.4.1 and the reader under 6.6.0 with the same directory.

```text
julia --startup-file=no -t1 test/runtests.jl device/cuda_cartesian.jl
julia --startup-file=no -t1 benchmark/measurements/cuda_polytropic_power_2026_12_27/stress.jl
julia --startup-file=no -t1 benchmark/measurements/cuda_polytropic_power_2026_12_27/costs.jl
julia --startup-file=no -t1 benchmark/measurements/cuda_polytropic_power_2026_12_27/acoustic.jl
julia --startup-file=no -t1 benchmark/measurements/cuda_polytropic_power_2026_12_27/controls.jl
julia --startup-file=no -t1 benchmark/measurements/cuda_polytropic_power_2026_12_27/nonlinear.jl
julia --startup-file=no -t1 benchmark/cuda_hybrid_restart.jl write DIR power
julia --startup-file=no -t1 benchmark/cuda_hybrid_restart.jl read DIR power
```

The first line runs the surrounding cases as well. The original wave
driver was split into a common function and the individual probes after
measurement, so line numbers in the failure logs can differ.
