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
