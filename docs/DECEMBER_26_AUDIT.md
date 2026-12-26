# December 26 audit of the 44 packages

The starting commit was `28a97b35`. The [package chart](OPENCODE_PACKAGE_STATUS.md)
records the P19 shear and annulus acceptance and reopens P18 for distributed
and device work. This review tracks changes after that baseline.
The [support matrix](OPENCODE_SUPPORT_MATRIX.md) defines the F rows and
the [handoff](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package)
defines G1–G10. Each result below belongs to the indicated revision. A trial
workflow can be green with a failed job, so use the individual job results.

## NVIDIA workstation follow-up

The new [workstation](NVIDIA_HANDOFF.md) began at `6b75cade`. All 11
hosted jobs passed there while each physical CUDA suite failed 14 checks.
The [repairs](DEEP_DEBUG_TRACKER.md#workstation-repairs-on-main) cover
CUDA compilation, coupled fields, restart, CPU histories and publication.
The [hosted run at `3dc167b8`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51973028287)
passed all 11 jobs after the clock-predicate correction. Each device
result and benchmark applies to its own source revision.

The [paired GPU campaign](CUDA_HYBRID_COST.md#four-profiles-against-the-historical-parent)
failed on two older drift checks. A second comparison with the same
motion checks on both solvers passed all four 641-step comparisons.
[Distributed implicit EM](DISTRIBUTED_IMPLICIT_EM.md) now has CPU
pencil results on 2, 4 and 8 ranks. [Resident implicit Yee](CUDA_IMPLICIT_YEE_EM.md)
has a separate device solver and transverse-wave check. These experiments
do not cover distributed GPU implicit EM.

Fresh reviewers continued to find errors. In particular the electrical
response of a cold Coulomb model could be 35% too small, a rejected
species change could alter the next impulse, and a discarded initial
electric field could mask an inadmissible charge residual. Each has a
regression test on main. No successive clean whole-repository reviews
or release qualification have been recorded.

## Review matrix

| Packages | Families | Physical check | State, failure and resource check | Evidence or pending work |
| --- | --- | --- | --- | --- |
| P00–P02 | All, F02 | Compare accepted scope and numerical limits with source | Branch, dependencies, CPU workspaces, compiler and allocations | [All 11 CI jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51936386500) passed at `a34fc618`. Check each revision separately. |
| P03, P08–P11, P39 | F28–F30 | Unequal beam scattering and signed momentum and energy in expectation | Empty peers, RNGs, migration and changed-layout continuation on 2, 4 and 8 ranks | [Beams and repartition](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#unequal-weight-statistics-on-actual-ranks) passed. Multi-node evidence is separate. |
| P04–P07 | F04–F08, F05a | Exact terminal hits and the discretized current path | Empty storage, capture and return, v2 migration, 4→2→4 ranks | [Material wall comparisons](MATERIAL_YEE_PIC.md#measured-rank-changes-on-one-host) passed on one host. [Collector support, mixed-sign ties and zero contact budgets](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51904489153/job/160475343957) passed with bounds checking. Physical devices remain open. |
| P12–P15 | F31–F33 | Resident field, particle and source paths | Device memory, transfers, migration and failure | The [virtual Apple GPU](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51917791866/job/160517678239) passed 3,133 checks in six Metal files at `6d712901` on Julia 1.13.5 with Metal.jl 1.13.0. [CUDA host checks](NVIDIA_HANDOFF.md#what-counts-as-evidence) also passed. G8 needs physical devices. |
| P16–P18 | F12–F14 | Implicit waves and independent residuals | Failed solve rollback, preconditioner cost, restart | [Both implicit solver suites](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51902249068/job/160468190419) passed 2,007 checks at `2f4e61bd`. The [reader checks](CHECKPOINT_MIGRATIONS.md) and CPU solver results stand. P18 and M034 remain open for [distributed ownership and device execution](IMPLICIT_YEE_EM.md#package-gates). |
| P19–P20 | F15–F16, F37 | Exact wall signs, energy, shape and field convergence | Contact budgets, restart, timing and growth of exact sums | [Case 44](../validation/44_toroidal_annulus_walls/README.md#results) passed all 49 checks at `02a7ddb0`. [One, two and four threads](TOROIDAL_ANNULUS_HYBRID.md#rotating-wall-cost-and-reproducibility) agreed on all saved values and the next step. Four threads ran the two warm steps 1.31 times as fast as one. [P19 passed](TOROIDAL_ANNULUS_HYBRID.md#package-gates). P20 still needs long-time balance, matched-error costs and backend qualification. |
| P21–P22 | F17–F18 | Mirror times, radial excursions, finite-ring mode and entropy | Live edits, charge, regrid work and previous orbit on restore | [Orbits](TOROIDAL_GUIDING_CENTRE.md#cost-of-checking-accepted-orbits), [waves](SLAB_GYROKINETIC.md#finite-ring-electromagnetic-wave) and the [elapsed time and turn checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51906016283/job/160480189407) passed. |
| P23–P24 | F19–F22 | Maxwell energy, ion trial counts and projected temperature operator | Regrids before the first step, history, candidate arrays and restart | [Matched orbit error](ADAPTIVE_YEE_HYBRID_PIC.md#orbit-accuracy-and-cost) and [periodic conduction](ADAPTIVE_YEE_HYBRID_PIC.md#conductivity-of-a-periodic-temperature-wave) passed. Both mesh precisions reproduced spatial orders 1.930 and 1.982 and temporal orders 1.042 and 1.021. |
| P25–P28 | F24, F25, F34 | Held-out profiles, normalization and wave reference | Freeze variants, retain failures, measure time and peak memory | [Cold waves](../validation/ERROR_MATCHED_CAMPAIGN.md#serial-cold-waves) met their targets on 32 cells. The [wave and external reference jobs](../validation/README.md#gates-of-the-wave-cases) passed 3,594 checks at `e7d90544`, including all 90 in [Case 28](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51933599882/job/160573057120). [Case 32](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51887761946/job/160437270462) passed all 79. Cases 42 and 46 missed published profile and refinement limits. |
| P29–P31 | F09–F11 | Maxwell residuals, travel bounds, knots and support changes | Rejected-trial replay, FFT budgets, source histories, paired costs | [Case 50](../validation/50_coupled_error_control/README.md#results) missed four original fits. The additional Maxwell correction passed 48 continuous checks and event recovery passed four NGP checks. [Persistent deadlines and restart](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51905732615/job/160479281078) passed with bounds checking. |
| P32–P34 | F23–F24, F35 | Mixed induction, inflow and shock harmonics | Rebuild synchronous fields, retain signed work, compare restart | [Thermal waves](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51898328489/job/160455631727), [walls and restart](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51909059516) and [field evolution and repartition on 2, 4 and 8 ranks](DISTRIBUTED_MIXED_HALL_PIC.md#waves-and-the-start-of-a-shock) passed. The three-seed [Case 45](../validation/45_open_hall_shock_plane/README.md#results) passed all 69 limits. [Case 41](../validation/41_open_hall_shock/README.md) missed three of 81 limits. Its diffusion experiment retains the original comparison. |
| P35–P37 | F02, F09–F10, F27 | Threshold, depletion, recoil, phase and split order | Exhaustion, aliasing, RNG retry, ID namespaces and fresh-process continuation | [Case 49](../validation/49_reaction_statistics/README.md) passed. [Case 48](../validation/48_collision_split_order/README.md#results) passed for the direct Boris split. The joined kick exceeded the unequal-step limit. |
| P38 | F26 | Momentum loss, passive receiver, ray energy and separate refinements | Saturation, prior kick intervals, cooling and all six receiver schemas | [Ray conversion](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877255657/job/160388016424) passed. [Three drive policies](ANTENNA_HYBRID.md) and [six receivers](RADIATING_EMPIC.md#uniform-beam-reference-and-restart-costs) repeated the next step. Broader feedback coverage remains. |
| P40–P41 | F01, F03, F25, F36 | Mobile-ion modes, heat, drag and tensor work | Cold boundaries, Gauss residual, signed entropy, clock and restart | [Three transport references](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51911159073), [weak transverse heat](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51911155144/job/160496514866), [inertial history](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51911155144/job/160496515168) and [opening gyrotropic energy](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51911337356/job/160497095648) passed. Full-scale costs remain. |
| P42–P43 | All | Independent rereading of every accepted scope | Repeat every applicable gate on unchanged source | [Earlier checkpoint writers](CHECKPOINT_MIGRATIONS.md) passed serial continuation. Hardware qualification and the independent review of the complete release remain open. |

### Independent review before the NVIDIA handoff

The review found two transfers of state that needed stronger checks.
Stationary thermal heat and rounding must each be dyadic, even when
their sum looks correct. The [98 annulus checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51915106243/job/160509062112)
include zero-weight markers and a compensating edit to the saved terms.
Archives now identify the computing model as CPU, CUDA or Metal. This
keeps the existing format. Earlier GPU archives can say CPU. See the
[metadata](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51916155467/job/160512428049)
and [restart](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51916155467/job/160512428002)
tests at `db3b6131`.

An independent rereading of the changes from `e314eb1e` through
`db3b6131` found no further confirmed defect in the modified GPU,
annulus, coupled, shock, split or MPI timing paths. The review used
source and test inspection. The [NVIDIA handoff](NVIDIA_HANDOFF.md)
separates the host checks from device execution.

A subsequent review of P19 found that a restart could accept an invalid
clock, local pressure or divergence report on the sheared grid. The
[sheared reader](../src/io/sheared_hybrid_checkpoint.jl) checks all three.
On both mapped grids a restored electric field can differ from the
recomputed field by one rounding unit near underflow. Both fields must
now satisfy the range check. A fresh reading of the corrected paths
found no further confirmed defect. The [full CI run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51923902590)
includes the sheared and annulus restart tests.

The Case 45 review followed the saved seed files back to their producers.
The reader now rejects malformed inputs and impossible density or pressure.
Assembly checks every input before clearing its own previous report.
The [validation suite](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51934330444/job/160570317569)
passed 7,973 checks at `a34fc618`. A fresh reading of the archive path
and the 69 decisions found no further confirmed defect. The review did
not simulate a hosted runner timing out during publication.

### Rereading the MPI measurements

The old timing helper took the maximum of each column independently.
At `e314eb1e` each trial pairs collection time with a rank that attained
the longest wall time. Allocation is still the maximum across ranks,
reported as the smallest such peak across trials. The [eight timing
checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51915634966/job/160510795379)
cover different maxima, ties and restoration of inputs before timing.

At `4d439175` the serial comparison saves a copy of the fields before
the service timings reinitialize the model. On [two ranks and 4,096
markers](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51915477762/job/160510269809)
the relative field errors were 1.53 × 10⁻¹⁵ for ES and 6.22 × 10⁻¹⁵
for EM. Repeated projections now start from the same wave. The relative
errors on two ranks were 1.51 × 10⁻¹⁷ for [four cells per axis](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51915477762/job/160510269826)
and 1.48 × 10⁻¹⁶ for [eight](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51915477762/job/160510269581).

## Reactions and collision splitting

| Gate | Evidence on the current review |
| --- | --- |
| G1, G2 | [ES source and recoil](IONIZING_ELECTROSTATIC.md), [EM supply and phase](PAIRED_EMPIC.md) and [two hybrid split policies](COLLISIONAL_HYBRID.md#direct-boris-half-kick) define the physical transfer separately from the change in stored velocities. |
| G3 | The seeded tests below detected changes to kinetic energy, squared speed and momentum. The third run caught both newly tested faults. Three edits survived. |
| G4 | [Case 49](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874557295/job/160387086568) passed all 64 measurements at `c5173975`. The [direct hybrid field update](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51884351940/job/160410914632) at `0d9e4e88` agreed with the scalar reference to 1.3 × 10⁻¹⁴. Its unequal-step error at 1/4 was 0.927% with idealized mean collisions. The [seeded wave](../validation/48_collision_split_order/README.md#results) gave 0.936% and passed all ten hybrid checks. The joined kick missed the 1.5% limit. |
| G5, G6 | New tests cover exhausted quotas, scratch isolation, recombination and ordered surviving primaries. Legacy records cannot disambiguate identical surviving rows. The [serial source tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877426649/job/160388581408) preceded the most recent checks. |
| G7 | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51936386500) passed at `a34fc618`. The final revision needs its own run. |
| G8 | [Four MPI ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875949113/job/160383814402) redistributed serially injected pairs with both ID policies. [Changed-layout tests](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#repartition-and-scaling-on-one-machine) cover seeded collisions on one host. Physical devices and multiple hosts remain unmeasured. |
| G9 | See the paired measurements below and the [18 ES comparisons](IONIZING_ELECTROSTATIC.md#measured-step-and-restart-costs). The final independent review remains pending. |
| G10 | The guides and support matrix distinguish admitted policies from measured results. Release qualification is open. |

## Seeded faults and CI

At `4c2286be` the [cell and Maxwellian tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51880696654/job/160399114697)
detected 18 of 24 changes. The [paired and recombination tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51880696654/job/160399115054)
detected 19 of 24. Examples include changing the sign of ionization energy,
discarding the squared-velocity loss and adding the injected momentum instead
of subtracting it. The 11 surviving changes were in ES paths. Review each
against the full suite, since each trial ran only its two selected prefixes.

At `1ee45f56`, the [same two ES prefixes](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51885916456/job/160415944657)
detected 22 of 24 and the [paired and recombination prefixes](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51885916456/job/160415944354)
detected 21 of 24. The candidate lines depend on coverage, so the changed
tests also changed the sample. Of the five surviving edits, two concern
negative seed counts and a shortcut for zero exposure. `5a25af55` tests
both. The other three change a zero-mass skip, a scratch resize check
and the use of a bound at equality.

At `e40c18af` the [ES job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51892187829/job/160435981864)
detected 23 of 24 and the [paired job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51892187829/job/160435982121)
detected 22 of 24. Both new tests caught their targeted fault. The three
remaining changes affect these paths.

- In [stream reduction](../src/integrators/ionizing_electrostatic.jl#L1255)
  a zero population multiplies every finite bulk term by exact zero.
  Omitting the skip adds arithmetic with no change to the totals.
- [Newborn scratch](../src/integrators/paired_empic.jl#L154) uses standard
  vectors. Changing the preflight count from zero to one checks for a
  resize method but [does not resize](../src/particles/particle_set.jl#L322).
  An extra slot would matter at the integer capacity limit.
- At equality with the exposure upper bound, the changed shortcut can
  continue to the [exact residence test](../src/integrators/ionizing_es_product_residence.jl#L233).
  That test requires a strictly earlier hit and [reuses the draw](../src/integrators/ionizing_es_product_residence.jl#L300).

These observations concern the admitted inputs and the tested outputs.
They do not establish identical costs or exhaustive fault detection.

The [JET failure](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877426649/job/160388581461)
at `0a756ff0` showed a possible vector in the three-component birth report.
`056d802d` constructs the tuple explicitly. The [formatter patch](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877883251/job/160390069778)
for the earlier radiation stride guard was applied in `af8e0381`.

## Paired step and restart costs

These Julia 1.13.5 comparisons used one thread and matching dependencies
within each job. Rows give the median complete step in milliseconds and
median allocations in decimal MB, before → after. The logs keep the individual
samples, diagnostics, raw and archive costs and process peak. All comparisons
below reproduced the saved values, diagnostics and next step from both formats
in fresh processes. Timing changes on these short trajectories alone cannot
establish production speed or a regression.

| Workload and revisions | Cases | Step (ms) | Allocation (MB) |
| --- | --- | --- | --- |
| [Controlled EMPIC](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51876249563/job/160384770409) `28a97b35` → `3ba5d0a6` | Line, plane, box | 1189 → 31.36, 1900 → 53.19, 2223 → 82.39 | 740 → 30.20, 1097 → 52.05, 1474 → 54.15 |
| [Controlled EMPIC](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51878605401/job/160392407478) `4c76cca1` → `d6ba4d66` | Line, plane, box | 24.31 → 19.05, 41.46 → 30.16, 69.79 → 54.81 | 30.21 → 19.62, 52.12 → 30.53, 54.21 → 32.59 |
| [Paired births](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877429284/job/160388590543) `70a9b2e7` → `0a756ff0` | Line, plane, box | 12.64 → 6.57, 22.10 → 20.76, 105.3 → 105.3 | 10.52 → 3.76, 11.86 → 5.42, 15.89 → 9.29 |
| [Open Hall](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877431997/job/160388600416) `da442055` → `0a756ff0` | Ideal, oblique | 13.54 → 13.53, 7.97 → 8.01 | 4.154 → 4.154, 4.831 → 4.832 |

The first two comparisons used different CPUs. The respective speeds must
be compared within each row. The oblique run saw two births, no exits and 11
right-hand-side evaluations at level zero. The [larger EMPIC steps](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51878605401/job/160392407690)
also reproduced all particles, fields and clocks.

### Radiation and transport

The [receiver job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877081389/job/160387444240)
compared `1bbba1d3` with `c9dc833e`. Orders against the continuum orbit were
0.944 and 0.973 with carried velocities and 2.003 and 2.001 with full-time
velocities. The three transport jobs compared `c0d6efd8` with `c9dc833e` on
[face, joint and gyrotropic](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877078527/job/160387433680),
[drag, fluid, tensor and inertia](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877078527/job/160387433342)
and [four spectral heat cases](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877078527/job/160387433702).
The slower fixed receiver and Float64 drag samples merit longer repeated runs.

| Case | Step (ms) | Allocation (MB) |
| --- | ---: | ---: |
| Fixed receiver | 0.789 → 1.075 | 1.289 → 1.291 |
| Dividing | 0.827 → 0.821 | 1.458 → 1.459 |
| Persistent | 2.147 → 2.228 | 0.742 → 0.742 |
| Carried | 0.596 → 0.611 | 1.275 → 1.282 |
| Waiting | 1.318 → 1.333 | 0.442 → 0.443 |
| Full time | 9.198 → 9.270 | 7.164 → 7.141 |
| Face heat | 272.7 → 157.5 | 125.2 → 125.1 |
| Joint heat | 704.3 → 599.8 | 436.1 → 436.0 |
| Gyrotropic | 79.90 → 80.27 | 0.196 → 0.196 |
| Drag Float64 | 154.3 → 203.0 | 162.0 → 162.3 |
| Drag Float32 | 163.5 → 75.66 | 84.58 → 84.51 |
| Fluid | 81.82 → 86.72 | 83.91 → 83.92 |
| Tensor | 101.8 → 104.3 | 89.34 → 89.37 |
| Inertia | 1197 → 1225 | 129.5 → 129.6 |
| Isotropic | 40.22 → 39.93 | 0.278 → 0.278 |
| Aligned | 54.60 → 54.31 | 0.327 → 0.331 |
| Limited | 72.67 → 72.64 | 0.514 → 0.515 |
| Spitzer | 77.30 → 78.22 | 0.553 → 0.554 |
