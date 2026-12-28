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

## Subnormal relative velocities

Let δ be the least positive value and choose v = (δ, δ, 0), nσ =
1/floatmin(T), h = 2^(precision(T)−2). The optical depth is √2/2.
Rounding the speed first gave probability 0.39346934 instead of
0.50693131. [Seed 8](subnormal_before.txt) missed a cold birth in both
precisions, while the stationary stream and zero-temperature Maxwellian
controls agreed with the reference. With positive binding energy seed
26180 gave a false Float32 birth. Elastic seed 3 skipped two angular
draws and seed 6 lost the scattered components.

The cold calculation now forms the full squared optical depth from
exact represented inputs before taking the square root when speed
is subnormal. Elastic scattering uses a scaled center-of-mass impulse.
For the earlier [6,783 checks](testall.txt), rerun subnormal.jl with
HPIC_TINY set to check and select the associated package tests. The
[10,898 later assertions](finaltests.txt) used finaltests.jl with
`-O0 --check-bounds=yes` and include the four amended test files.
The selections overlap.

## Independent science checks

Run case.jl at the baseline in the same writable copy before using
finish.jl. Retain the output CSV. Prepare the two reference inputs
from the [charged experiment](../charged_ionization_2026_12_28/README.md)
in the charged subdirectory. With HPIC_SCALAR set to after, run
finish.jl and then the two Python scoring commands from that experiment.
Julia scripts here were formatted after the runs.

* Case 49 passed all 64 checks [before](case.txt) and
  [after](finish.txt), with identical output bytes.
* [All 108 wave checks](finish.txt) passed on 512 observations.
  The time and spatial orders were 1.05189 and 1.95817. Field and
  birth sampling exponents were 0.42828 and 0.47602.
* The [cross-check](crosscheck.txt) validated 320 nonlinear
  observations and 8,192 first-passage samples. The largest endpoint
  error was 2.50 × 10⁻¹⁶. All [12 passage checks](score.txt) passed.

## Integrated CPU results

A broader run started at `49cb72c4` with the three numerical repairs
above. The [first invocation](dense92tests.txt) selected a nonexistent
integrators/implicit_em file and stopped before testing. With
models/implicit_em as the selector the [rerun](dense92all.txt)
passed 17,421 checks. [JET](dense92jet.txt) gave no package and 86
external reports. All [18 older cases](dense92replay.txt) continued
through their next step from both file formats.

In a second checkout containing the same solver corrections plus
the regression fixtures, the serial CGL change in `9357d12a` and
the implicit EM changes in `19830f57`, all [17,523 checks](ledger92final.txt)
passed. The [same 18 histories](ledger92replay.txt) also passed
on this combination. [Integrated JET](../implicit_history_2026_12_28/ledger90jet.txt)
remained at zero package and 86 external reports. Both runs used
Julia 1.13.5, one Julia and BLAS thread, -O1, bounds checking and a
1300M heap hint for the following selectors.

```sh
julia --startup-file=no -O1 --check-bounds=yes --heap-size-hint=1300M test/runtests.jl coupling/ particles/collisions particles/ionization_bounds integrators/ionizing_e integrators/collisional_electrostatic models/implicit_em models/empic models/paired_empic models/full_pic
```

Use the [earlier 18-case inputs](../ionization_history_2026_12_27/README.md)
for `benchmark/ionizing_electrostatic.jl replay` with -O2.

The second checkout also repeated the [migration exercise](../ionization_history_2026_12_27/migration.jl)
with MPI.jl 0.20.29 and Microsoft MPI on a single workstation.
[Two](mig92r2.txt), [four](mig92r4.txt) and [eight](mig92r8.txt)
ranks each passed all 147 local assertions. Serial reactions generated
the populations. MPI moved the particles and each receiver checked
identities and phase space. These runs cover transport of the result.
They do not distribute the reaction step.

The [hosted Case 49 run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52216387657/job/161479945614)
at `d6979877` passed all 64 reaction statistics checks. The
[artifact](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52216387657/artifacts/18019387760)
has ZIP SHA-256 `ede638ba0168d8d72809669d2e556e656a8be0d9f67229a1174da72ee61c8723`.
The metrics CSV has SHA-256 `86e1aa85ae0b84130216be798e44627dc57a57089e199f0a1fcefaef8ca097d0`.
