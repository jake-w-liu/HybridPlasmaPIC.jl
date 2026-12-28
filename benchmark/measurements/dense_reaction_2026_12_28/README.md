# Charge, current and events in a neutral cloud

Place one Float32 marker of weight 2²⁴ and 16,384 unit markers of
each sign at the same position. Reversing the order in only one
population leaves the physical charge and current unchanged. The
[original calculation](dense_before.txt) produced spurious charge
and transverse current of 16,384 and a transverse field of 512
at h = 1/32. Three unit-width cells suffice.
The [resting control](history_before.txt) developed a field of
4,516.4863 one cell away. That field caused ionization, consumed
one of four atoms and used two identifiers.

A relative test based solely on sqrt(eps) can miss the accumulated
roundoff of many additions. Count a node every time a stencil
contributes, including wrapped repetitions. For k operations and
u = eps/2 the forward error against the computed absolute sum is
bounded by k u/(1 − 2 k u) under ordinary arithmetic. This is at
most k eps up to k eps = 1/2. Above that point the screen requires
exact replay. The original small-result and range tests still apply.
This is a trigger for replay, without a general guarantee of correct
rounding of an arbitrary stencil.

The [first corrected run](trial.txt) includes all four built-in
shapes through 32,768 unit markers. Charge, current and the resulting
electric field vanished, and the four atoms remained. A separate
cold subnormal-speed discrepancy appears at the end of the same log.

## Ordinary histories

All six ordinary charge and paired-current histories continued exactly
through raw and archive readers in a new process, including diagnostics,
RNG and a change in interval. A prior record containing an inconsistent
density can fail exact replay. Each measurement below is the median
of seven steps after a first advance on a shared CPU. Float32 added
about 2–4 KiB of scratch. Counts are per sign.

| Model | Grid | Particles | Shape | Precision | Before ms | After ms | Before B | After B |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Ionizing | 128 | 16384 | CIC | Float32 | 4.814 | 2.917 | 110398 | 112638 |
| Ionizing | 16 × 16 | 4096 | TSC | Float32 | 2.034 | 2.206 | 102022 | 106388 |
| Ionizing | 128 | 4096 | CIC | Float64 | 1.109 | 1.182 | 79640 | 79640 |
| Paired | 128 | 16384 | CIC | Float32 | 20.916 | 17.028 | 5457512 | 5459864 |
| Paired | 16 × 16 | 4096 | TSC | Float32 | 16.044 | 14.699 | 4056984 | 4061270 |
| Paired | 128 | 4096 | CIC | Float64 | 8.033 | 7.941 | 4639512 | 4639528 |

## Reproduction

Use this directory in writable scratch space. Put the checkout under
test in the src subdirectory and point the Julia project at that
checkout. Use Julia 1.13.5 with `--startup-file=no --threads=1,0
--gcthreads=1 --heap-size-hint=1000M --compiled-modules=existing
--pkgimages=existing` and one BLAS thread. With source at `31ef65af`
run dense.jl and historyall.jl in separate processes with HPIC_MODE
unset. Retain the old output folder. With the corrected source under
src set HPIC_MODE to trial and run combo.jl. The first trial preceded
the adjustments to individual scalar currents and subnormal collisions.

## Scalar electromagnetic interfaces

After the charge fix the scalar EMPIC and EMPIC1D midpoint paths
still returned a fictitious 16,384 current in the reversed pair.
A single signed population with weights (2²⁴, 1, −2²⁴) could lose
a unit current. Built-in stencils now use the screened midpoint
deposit. The planar mean uses the same product count as the
collection API. Custom stencil deposition retains its general path.

Run scalar.jl on the old checkout from Main with HPIC_SCALAR unset
and the old directory present. On the corrected source run
scalardiff.jl with HPIC_SCALAR set to after and the trial directory
present. [Before](scalar_before.txt) and [after](finish.txt) cover
16 dense controls and an eight-step 128-cell CIC history with
16,384 markers per sign. An [intermediate attempt](scalar_after.txt)
passed the controls but looked for a module-qualified filename.
The rerun used the same Main module for writer and reader.

| Scalar solver | Before ms | After ms | Before B | After B | Largest field change | Largest particle change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EMPIC Float32 | 8.597 | 8.372 | 16816 | 33856 | 2.98 × 10⁻⁸ | 1.49 × 10⁻⁸ |
| EMPIC Float64 | 5.489 | 6.868 | 10760 | 14216 | 0 | 0 |
| EMPIC1D Float32 | 4.535 | 5.072 | 16896 | 22856 | 2.77 × 10⁻¹⁰ | 5.96 × 10⁻⁸ |
| EMPIC1D Float64 | 6.047 | 4.343 | 10840 | 14360 | 0 | 0 |

These differences concern future arithmetic. The largest additional
allocation was 17,040 bytes per step. The shared-machine sample does
not resolve small time differences.
