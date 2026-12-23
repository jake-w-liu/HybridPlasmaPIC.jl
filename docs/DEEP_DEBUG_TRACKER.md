# Defect tracker

This file lists the defects confirmed by the deep-debug audits. Open defects
have an owner and the work that remains. Closed defects are listed with the
commit that fixed them. Git history holds the full evidence for each finding.

Missing physics, backends and scaling work are capability gaps, not defects.
The [support matrix](OPENCODE_SUPPORT_MATRIX.md) and the
[package status](OPENCODE_PACKAGE_STATUS.md) track those.

A finding gets an ID (`AREA-NNN`) only after a reproducing witness confirms
it. That witness can be a failing test, an independent oracle or a standalone
probe. A defect is closed when its fix is on `main`.

## Numerical accuracy standard

The numerical contract is normwise. For finite inputs, each operation keeps
its documented range and nearest-overflow behaviour. Where native arithmetic
cannot be certified, it falls back to exact or bounded wider replay.
Cancellation is judged at the scale of the operation, not by relative error on
a component that is nearly zero. A certificate may keep the native result only
under its documented range and arithmetic premises. Each model guide owns its
own equations, centering and method-specific limits.

## Current progress

- Implementation and qualification status: [package status](OPENCODE_PACKAGE_STATUS.md).
- Model scopes and unsupported combinations: [support matrix](OPENCODE_SUPPORT_MATRIX.md).
- Hosted CI jobs and how a revision is qualified: [CI](CI.md).
- Continuation notes: [handoff](CLAUDE_HANDOFF.md).

### Current audit coverage

| Path | Numerical or state invariant | Robustness and cost | Evidence and open work |
| --- | --- | --- | --- |
| Joint face heat | Variable-field tensor source, entropy rate and saturated donor demand | Constant and Spitzer mobility, cold cells, strict transport bound and restart | [P40 tensor campaign](FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md#joint-tensor-reference) passed for both mobility laws |
| Yee absorbers | Extended vacuum subtraction, bare PEC return and exact layer budgets | Frequency, resolution, depth, angle and overlap | [P06 packet campaign](../benchmark/yee_layer_characterization/README.md) requires smaller returns and records late signals |
| Neutral Maxwellian draws | Both elastic and ionizing calls use the stored temperature and mass | Variance underflow, overflow and drift cancellation | At `7b829601` the Float64 pair `2^-1022, 2^1022` lost the speed `2^-1022` and the reverse pair overflowed. The fallback now takes a scaled square root. IEEE and compact MPFR cases are in the ionization suite. |
| Open Hall pressure | Finite gas and wall capacities, warm entropy and cold singularity | Coupled ion kick, rejected refinement and checkpoint replay | [P33 finite baths passed](OPEN_HALL_EVOLVING_PRESSURE.md#finite-bath-reference) in both layouts |
| Implicit Yee | Discrete and continuous phases of a charged 2D/3D mode | Unequal widths, two subcycles, signed seam crossings and restart | [P18 mode campaign passed](IMPLICIT_YEE_EM.md#charged-transverse-mode) in both dimensions |
| Radiation attenuation | Match serial MPFR for stored inputs | Fixed precision and rounding per parallel batch, separate destinations | [Group 3 passed on two workers](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49434627153/job/152168260735). The external runtime issue remains open. |
| EMPIC correction and residual | Modal continuity, DC charge and null modes | Cancellation, extreme scales, FFT work and bounded scratch | [PIC-005 oracle and resource results](EMPIC_SPECIES_IMPLEMENTATION.md#cancellation-in-the-range-fallback) |
| Hybrid energy | Round after composing all reservoirs | Finite totals, unchanged ordinary allocations and paired timing | [ENERGY-004 matrices](EVOLVING_ELECTRONS.md#energy-budget-measurements) |
| Cell collisions | Seeded workspace and default calls agree | Imbalance, memory peak and full-call latency | [P02 timing and allocation passed](LOCAL_COULOMB.md#serial-resource-campaign), peak memory open |
| Collision storage | Particle axes agree before unchecked loops and writes are independent | Shortened components, overlapping velocities and repeated scratch indices | At `753a67cd`, velocity reads used the weight length after a velocity was shortened, and two writes could target one component. [Storage checks](PARTICLE_STORAGE_CONTRACTS.md#collision-storage) and regressions added. |
| Ionization IDs | A shared cursor reserves both members of each pair before cooling | Deletion, stale counters, exhaustion, checkpoint replay | At `65c604df` one birth after electron 100 with no ions wrote 102 then 2 to the same cursor. [P36](IONIZING_ELECTROSTATIC.md) now uses a single reservation and publication. IZ-003 covers removal and retry. |
| Full-f slab | Ring transfer, modified electron response, phase and energy | Late solve failure, raw and archive continuation, separate sampling limits | [Nonlinear wave and four refinements passed](SLAB_GYROKINETIC.md#nonlinear-slab-wave). Transport flux and cost remain open. |
| Implicit hybrid | Coupled thermal mode and oblique Nyquist heat | Pressure positivity, work, restart and order | [P17 thermal modes](IMPLICIT_HYBRID.md#coupled-thermal-damping) |
| Periodic shear | Coupled cold Hall wave | Independent grid and time refinements, nonzero work | [P19 circular mode](SHEARED_PERIODIC_HYBRID.md#circular-hall-mode) |
| Toroidal annulus | Cartesian frame, Jacobian and weighted work | Five shapes in each precision | [P19 radial refinement](TOROIDAL_ANNULUS_HYBRID.md#manufactured-annulus-geometry-and-face-work) |
| Toroidal guiding centres | Trapped and passing orbits by invariant quadrature | Mirror time, unwrapped transit, energy rollback, raw and archive replay | [P22 bounce campaign](TOROIDAL_GUIDING_CENTRE.md#independent-mirror-and-transit-reference) passed at 256–1024 steps per period. |
| Composite electrostatics | Triangular charge across a dielectric step | Field energy, plate, material and mesh work, temporal order | [P23 charged interface](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#charged-dielectric-interface) |
| Open Hall | Manufactured D2 and D3 induction | Face work, divergence and projection | [P32 mesh sweep](OPEN_HALL_HYBRID.md#manufactured-hall-induction) |
| Remaining model families | [Model contracts](OPENCODE_SUPPORT_MATRIX.md) | [G1–G10](OPENCODE_IMPLEMENTATION_HANDOFF.md) | [Per-package open gates](OPENCODE_PACKAGE_STATUS.md#packages) |

[The ionizing suite at `16062804`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49457012788/job/152244458227)
passed 51,543 assertions on Julia 1.13.5 including 10 shared-counter,
32 collision-storage and 45 thermal-range checks. The square-root suite
runs compact MPFR exponent limits in a separate process.

[The first packet job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49457879084/job/152247360558)
reported a runner shutdown and exit 143 during `normal-cpml-deep` after
seven completed cases. [Three separate jobs](../benchmark/yee_layer_characterization/README.md#normal-incidence-results)
passed all eight normal cases, with 104 resolved bins and 32 closed budget
checks. M020 still requires oblique, corner and plasma measurements.

## Completeness roadmap

The [support matrix](OPENCODE_SUPPORT_MATRIX.md) tracks the remaining
capability work and the [package status](OPENCODE_PACKAGE_STATUS.md) tracks
its order. This tracker does not.

## Open defects

| ID | Area | Symptom | Owner | Status |
| --- | --- | --- | --- | --- |
| NUM-001 | BigFloat runtime | When several threads call BigFloat transcendental functions (`exp`, `log`, π) at once, the stock Julia 1.12 and 1.13 runtimes can return wrong values. The cause is the shared constant caches in MPFR 4.2.2. | [MPFR upstream report](../handoff/history/MPFR_UPSTREAM_REPORT.md) | Open upstream. The standalone C reproducer and the prepared report cover the shared cache. On `main`, `BigFloat` radiation attenuation uses an integer enclosure in `src/particles/radiation_reaction.jl`. [Group 3 at `e4b44dd0`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49434627153/job/152168260735) passed the five rounding modes and parallel comparisons against serial MPFR. The log records worker IDs 2 and 3. This covers the radiation workaround only. |
| PIC-005 | EMPIC continuity | Density subtraction, FFT materialization and residual arithmetic lose finite results near the floating-point range limits, in both the continuity diagnostic and the current correction. | [EMPIC species](EMPIC_SPECIES_IMPLEMENTATION.md); `_empic_correct_current!` in `src/models/full_pic.jl` | Unmetered range recovery on non-Gaussian grids now uses [fixed-point transforms](../src/models/empic_integer_fft.jl) and exact density projection in the continuity diagnostic. [Julia 1.13.5 on `0a8fb5b4`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49436600556/job/152175072733) passed 313 checks, including 123 transform and 78 current checks. Coupled schemas 12–15 opt into the same recovery with transform caps and continuity receipts. [Metered current checks passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49438507942/job/152181629888). [48 ordinary samples and 18 extreme cases passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49439618504/job/152185389390). [Controller restart passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49439761776/job/152185881011). [The first allocation comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49441228278/job/152190884054) stopped on compilation during baseline correction. [The warmed comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49442334545/job/152194662609) preserved all 18 results and reduced bytes and allocation counts in both operations. [Plan reuse passed 18 cases against each of three baselines](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49457448279/job/152245923609). All eight mixed-mode comparisons passed. The first [coupled range run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50441737532) passed every accuracy, replay and path check in 34 scaled calls, with errors at most 0.21% of the gate. It failed overall because five large-scale calls on the smallest grids stayed in the native range, so they did not exercise recovery. The driver now derives the exponent from each grid's native limit, and [all 34 calls passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50446859145) at `0132ba74`, 24 through recovery, with errors at most 0.21% of the gate. Earlier schemas preserve FFTW replay and its cancellation limit. |
| YEE-IMPACT-001 | Longitudinal Yee walls | A step was refused when a particle reached a wall early in it: the default of `precision(T)` bisections cannot resolve such a contact time to 4 ulp. A contact was also accepted while its time bracket was still wide, which left later contacts of the step unresolved. An exact replay of 600 random runs refused 116 of them. | [Impact longitudinal Yee](YEE_IMPACT_LONGITUDINAL.md); `_yee_longitudinal_cluster_candidate` in `src/models/yee_impact_longitudinal_pic.jl` | Fixed. The default is `2precision(T)`, and a contact needs a narrow bracket. The replay then refuses none. `test/models/yee_impact_longitudinal_pic.jl` covers both cases. |
| YEE-OPEN-001 | Open bounded Yee | A birth that survives its first drift lies at `dt*vx` from its plate. The next step applied the event-free exit tube to it, which needs `dt*abs(v)` below that distance, so every such run stopped after one step. | [Yee particle boundaries](YEE_TERMINAL_CAPTURE.md); `_ye_exclude_exit` in `src/models/yee_electromagnetic_pic.jl` | Capture and open policies now rely on the exact linear drift and strictly interior endpoints, as reflecting and relativistic capture already did. The event-free policy keeps the tube. `test/models/yee_electromagnetic_open.jl` takes the next step and compares it with an independent exact map. Closed. |
| ION-STOCK-001 | Ionizing electrostatics | Neutral stock with residence exhaust or ballistic transport is an exact rational that gains up to about 220 bits per step, so cost, memory and checkpoints grow without limit. A Python transcription reached 91,202 bits for one value at step 400. The physics is unaffected. | [Ionizing electrostatics](IONIZING_ELECTROSTATIC.md); `src/integrators/ionizing_es_cell_reservoir.jl` | Transfers round to 128 bits and donors keep the exact difference. [Bound and fallback](IONIZING_ELECTROSTATIC.md#bounded-exact-stock). Affected checkpoints use `_v2` policies. `test/integrators/ionizing_es_cell_stock.jl` and `ionizing_es_maxwellian_target.jl` cover all four options. The [focused suite](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50444539748) passed all 51,753 checks at `4efba508`. |
| YEE-FLUID-001 | Cold Yee electron fluid | The donor side of each face comes from the velocity of each adjacent node. Where `u_x` changes sign, a converging node gains density at twice the exact rate and a diverging node loses none, so the local density does not converge. In a Python port the largest density error stayed between 0.257 and 0.295 from 32 to 512 cells while the mean error was first order. | [Cold electron fluid](YEE_COLD_ELECTRON_FLUID.md); `_cold_transport!` in `src/models/yee_cold_electron_fluid.jl` | Each face now uses one velocity for its donor number flux, plus an equal-mass swap that removes the kink in velocity diffusion. The same Python port converges at first order at every node (0.0095 to 0.0006). Pressureless files use schema 18 and older ones are rejected. [The hosted run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50445616351) passed `yee_electron_fluid_reference.jl`, and `test/models/yee_cold_electron_fluid.jl` compares each step with an exact map: peak density error 0.0048 to 0.00062 from 64 to 512 cells. Closed. |
| TEST-COVER-001 | Tests | Many exported names, at first 166 and including whole production models, never appeared in `test/`. EXACT-ROOT-001 stayed hidden in paths of this kind. | `test/` | Open. At `83b32a0b`, 67 of 667 exported names are missing: CUDA, Metal and CUDA-MPI entry points that need their own hardware evidence, and report or type names. Two restart tests had compared a model with itself because a nested builder reassigned outer variables; both are fixed. |
| HYB-TRACER-001 | Adaptive Yee hybrid | The adiabatic electron tracer used exact quotients `S/N` and leaf heat diffusion used exact products, and neither stored state was rounded. Each step lengthened every value. In a Python port the tracer grew from 546 to 5,510 bits in six steps on eight nodes, and Spitzer heat from 1,168 to 20,920 bits in four steps on 27 leaves. The physics is unaffected. | [Adaptive Yee hybrid](ADAPTIVE_YEE_HYBRID_PIC.md); `_ayhy_pressure_exchange`, `_ayhym_shorten_heat!` | Each tracer transfer rounds once to twice the mesh precision and sets the pressure field of its edge. Leaf energies and remapped tracers are shortened with the exact remainder kept in one entry. Totals and work balances remain exact, and affected checkpoints use `_v2` policies. `test/models/adaptive_yee_hybrid_pic.jl` checks totals and value lengths. An earlier form [passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50453339617) at `61a17464`. |
| HYB-HEAT-001 | Adaptive Yee hybrid | The adiabatic heater and conduction stored the new tracer at mesh precision, so a steady source below that resolution was almost entirely lost. For one Float32 vertex heated by 2^-27 or 2^-24 of its energy per step, a Python port stored at most 0.8% of the heat over 1,000 steps. The receipt reported the loss as storage rounding. | [Adaptive Yee hybrid](ADAPTIVE_YEE_HYBRID_PIC.md); `_ayhym_adiabatic_heating`, `_ayhym_conduct_adiabatic` | Both now round the root to twice the mesh precision with `_rational_sqrt`. The same port stores the heat to within 3e-9. The same file heats a conducting tracer below mesh precision and checks both receipts. An earlier form [passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50453717646) at `fc343556`. |
| RAY-POWER-001 | Raycon heating | Deposition was weighted by the local `E²`, which also follows focusing and the Maslov transform, so the ledger was not a share of the launched power. In a Python port a fully absorbed ray recorded 1.10 of its launch without a caustic and 8.2e-6 after one. Feedback heating then lost the power or rejected a valid trace. Rays already absorbed at the eighth Maslov switch were also rejected as caustic failures. | [Annulus heating](RAYCON_ANNULUS_HEATING.md); `src/raycon/raycon_amplitude.jl` | The trace carries the tube's log-power `lnP`, which only damping changes, and books each step's loss to the species. An absorbed ray ends with status `:absorbed`. A `deposition_scale` calibrated to the old ledger must be set again. `test/raycon/raycon.jl` checks total absorption with and without a caustic. The [Raycon suite](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50453335860) passed all 788 checks at `61a17464`. |
| RAY-STEP-001 | Raycon ray tracing | Both ray integrators ended a ray with `:left_domain` as soon as one stage of a trial step lay outside the plasma, although a shorter step could stay inside. A ray with a long first step then ended at its launch. | [Ray tracing](RAY_TRACING.md); `integrate_ray` in `src/raycon/raycon_trace.jl`, `integrate_ray_amplitude` in `src/raycon/raycon_amplitude.jl` | Fixed in `714b2900`. Such a step is divided by five until it fits or until it moves the ray by less than the tolerance, which ends the ray at the edge. `test/raycon/raycon.jl` compares rays with a long and a short first step and a ray that leaves a smaller plasma. The [test passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51207075096) at `a7803da0`, and a [trace](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51206513074) shows that it runs the new branch. |
| ACE-REPLAY-001 | Adaptive composite electrostatics | Archive replay of a dielectric or corner-voltage history rebuilt the mesh for each state, while the material work requires both states to share one mesh object. Every such archive failed to load. | [Composite electrostatics](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md); `_ace_replay_material_series` | Replay reuses the prepared mesh. The [composite suite](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50452712419) passed at `40b4f41a`. |
| EXACT-CG-001 | Adaptive Maxwell | Exact rational conjugate gradients solved the mass and Gauss systems with integers that grow at each iteration. One 58-unknown block took 84 s of CPU and reached 29,363 bits. The adaptive Maxwell test file ran past 28 minutes. | [Adaptive Maxwell](ADAPTIVE_MAXWELL_VACUUM.md); `src/utils/exact_linear_solve.jl` | p-adic lifting returns the same exact solution in 0.02 s and checks the original rows. The [solver tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50452708054) and the [adaptive Maxwell suite](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50452710133) passed at `40b4f41a`. The adaptive Yee wall tests [ran out of their one-hour limit](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50451723043) at `e84ea1c3`, before this change, and [took 112 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50458365529) at `e9394ae4`. Three other source commits lie between those revisions, so the gain is not attributed to this change alone. |
| PUSH-COST-001 | Particle kicks | One bound from the slowest particle and the largest fields admits or rejects a whole population. It rejects most thermal ones, and then every particle took an interval or rational check. Complete 3-D shock steps took [2.8 to 3.4 times as long](SHOCK_CN.md#regression-coverage) as at `ce52836` for the same bits. | [CPU Boris accuracy](BORIS_ACCURACY_IMPLEMENTATION.md); `_BorisFirstOrder` in `src/particles/boris_accuracy.jl` | Each particle is first checked with its own first-order rounding error. Python ports against exact references admitted at least 99% of Boris, Euler and relativistic kicks outside near-cancellation. At `438544a3` shock steps took [0.86 to 1.09 times the baseline time](SHOCK_CN.md#regression-coverage) with the same bits. At `fcc9c30c` [all 9473 kick tests passed and the kick benchmark finished](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485018790): a thermal Boris kick fell from 1026 to 117 ns, a relativistic one from 3548 to 347 ns and a hybrid step from 2409 to 1440 ns per particle in Float64. |
| VALID-037 | Validation case 37 | The [first hosted run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50670289886/job/156362071118) at `1e30f5e7` failed 113 of 246 checks. Every ion-acoustic fit and most `m = 5` Langmuir fits were unavailable because the phase jumped by more than pi/2 between samples. The Hammersley load is quiet only at first: under free streaming its density mode rises from 1e-16 at t = 0 to the random-marker level 7.8e-3 by t = 160–480, and the hosted histories with half the amplitude reach the same floor (5.77e-3 against 5.79e-3 at t = 128). In a numpy port of the case, Maxwellian-weighted velocity beams on one shared lattice stay at round-off. With the drift chosen to cancel the backward residue, `m = 4` passed every gate in all 14 profiles. `m = 5` still exceeded the coarse phase step in 6 of 14, and its late-window signal differed between amplitudes 1e-4 and 1e-5. No ion-acoustic variant passed: beams, TSC, kinetic or pole-projected starts, 4 to 16 times the beams, or 128 cells. Slow modes growing at +0.003 to +0.01 and a Langmuir line at 1.17 overtook the decaying wave. | [`history.jl`](../validation/37_production_electrostatic_kinetic_damping/history.jl) load and profiles | Open. The load and the ion-acoustic profile need a redesign; the gates stay as they are. |
| EXACT-SPLIT-001 | Exact product sums | `_add_product!` split a product into its rounded value and an FMA remainder whenever the rounded value was at most `floatmax`. Rounding toward zero or downward turns an overflowing product into `floatmax`, and its remainder is then inexact: an exact-rational emulation of `(2^512 (1 + 2^-52))^2` gives a 54-bit remainder. The triple sum avoided this only by reading the control register for every product. | `src/utils/exact_arithmetic.jl` | Fixed at `ae3ef768`: the split takes only products below `floatmax`, which the same emulation found exact in all 66848 fast splits in every rounding mode. The triple sum no longer asks for the mode, and passes its stored third factor on, so a flushed subnormal takes the exact path. A test sums the edge products in all four rounding modes, with and without flushing. |
| EXACT-DIFF-001 | Exact largest differences | `_note_difference` skipped a pair when its operands compared equal or its rounded difference was below the largest so far. With subnormals flushed, Julia lets operations read subnormal operands as zero, which "can break identities such as `(x-y==0) == (x==y)`" (`base/rounding.jl:299-305`), so a pair of subnormals could be skipped and its exact difference lost. | `src/utils/exact_arithmetic.jl`, `src/fields/mixed_hall_projection.jl` | Fixed at `f201b3de`: the filter runs only in the default mode, and elsewhere every pair is compared exactly. In the default mode the scan of two arrays orders two-sum pairs and forms one rational. A test compares random pairs with ties, signed zeros and subnormals against every exact difference in each rounding mode, flushing or not. |
| HALL-COST-001 | Open Hall ions | Every ion step summed kick work, totals and moments, advanced each ion and rounded each gather in integer or rational arithmetic, also for ions far from a wall. Field stages, work ledgers and projection checks did the same for each cell. | [Open Hall hybrid](OPEN_HALL_HYBRID.md); `_open_hall_advance_ion!`, `_gather_vector_stencil_certified`, `_foreach_certified_deposit`, `_rk4_affine_certified` | Fixed-limb sums, one FMA per coordinate and certified double-double gathers, moments and RK stages return the same bits. A symmetric load whose momentum cancels exactly still takes the integer sums. On a 33×16 grid in Float64 the [step comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50663072145) with `438544a3` gave 5.43 → 0.107 µs per ion for a gather, 3.15 → 0.105 for the totals, 1.27 → 0.81 for the moments and 560 → 331 for a whole step. A Float32 step took 247 → 55 µs per ion. Both revisions ended in the same state. The double-double deposit then ran 1.04 to 1.6 times slower than the exact baseline in five jobs: its weight product was reassigned in a loop and read by a closure, so Julia boxed it and every node visit dispatched and allocated. One binding fixed it at `dbc878ad`, and the [comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50682622465/job/156391436328) gave 1.12 → 0.495 µs per ion for the 33×16 Float64 moments, 1.99 → 0.62 on 17×8×8 and 532 → 3.02 for a whole step. The isothermal energy certificate then took about a third of each step. A step now reuses the previous endpoint's terms and logarithm bounds when the opening densities are identical (`ac6024b7`). Exact product splits no longer ask for the floating-point mode per product (`ae3ef768`, see EXACT-SPLIT-001), and a stored float becomes a rational without a greatest common divisor (`e1b59702`). Each density's terms are summed as dyadic integers (`e2580582`). Against the same-job baseline, the [step comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50691866650/job/156420806151) gave 520 → 2.08 µs per ion on 33×16 in Float64, or 0.40% of the baseline instead of 0.57% at `dbc878ad`; the other three grids and types fell by 23–32% in the same measure. Allocation fell from 1628 to 1070 bytes per ion. The energy change is now formed with in-place integer sums (`b0ec7d64`), and the ion advance returns one concrete type, so an interior flight's result is no longer boxed (`7609114a`). The [step comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50698991180/job/156443262719) at `7609114a` gave 0.34% of the baseline on 33×16 Float64 and 673 bytes per ion, and 634–674 bytes per ion on the other three grids and types. Workspace-owned exact product sums are reused by the mixed Hall projection, rate checks and open Hall field ledgers (`c52eb616`), and the particle-ID uniqueness check reuses a workspace set (`c38832b6`). The [same-job comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50714136128/job/156491224771) at `c52eb616` allocated 569 bytes per ion on 33×16 Float64 instead of 676 at `71b68983`, and 533–589 bytes per ion on the other three grids and types instead of 636–675; step times were 0.31–0.81% of their same-job exact baselines. |
| HALL-PROJ-001 | Mixed Hall projection | The constrained field was found by an iterative solve. The 8-rank controller test never finished within its job, and a Python port of the default solve did not converge on 65×16 nodes. | [Mixed Hall operators](MIXED_HALL_OPERATORS.md); `src/fields/mixed_mode_projection.jl` | `5b151662` solves each transverse Fourier mode directly and keeps every acceptance test. Its 2, 4 and 8-rank tests [passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50477885145), and it is [9 to 31 times faster](DISTRIBUTED_MIXED_HALL_OPERATORS.md#perpendicular-field-and-rate-projection) on 4 ranks where the old solver passed. The old 8-rank controller test ran 38 minutes [without finishing](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50476081399/job/155747685671) and left no stack dump. Its cost alone can explain that: one Float64 projection on the same 9×8 grid took [48.6 s on 8 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50477885145/job/155753284021) with the old solver and 0.40 s now, and one advance needs eight. |
| ENERGY-COST-001 | Kinetic energy, momentum and work reports | The exact kinetic energy and momentum sums shared by most particle models reduced a growing rational for every marker. The implicit EM, implicit hybrid and sheared hybrid work reports did the same for every marker or grid value. | `_kinetic_energy_rational`, `_momentum_rational`, `_implicit_em_report`, `_implicit_hybrid_pressure_work`, `sheared_hybrid_diagnostics` | Finite IEEE values now use fixed 32-bit limbs, and other values keep the rational sums. `test/utils/exact_arithmetic.jl` compares both routes with independent rational sums. It [passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50481318060) at `4d06c588`, as did the [sheared hybrid](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50481322137) and [implicit EM](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50481325924) suites. So did the [implicit hybrid](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50481330012) suite at the same commit. A timing is pending. |
| HALL-HEAT-001 | Open Hall electron conduction | Heat and entropy receipts added exact quotients with a different denominator in every cell. A Python port of one entropy sum grew by 84 bits per cell and took four times as long for twice the cells. The serial cumulative receipt also grew with every step and entered checkpoints. | `_open_hall_heat_edges!` and `_open_hall_bath_stage_power` in `src/models/` | Each term was first rounded once to 128 bits and then summed exactly. The [conduction tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485015426) and the [quasineutral](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50484057213) and [adaptive Yee](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50484060779) suites passed. The quasineutral, adaptive Yee and capped pencil conduction entropies had the same growth and round their terms too. The multidimensional donor now truncates each interior and bath heat term to 128 bits before the candidate update and receipts, so its conduction and entropy sums stay short. Rounding to nearest, as it was done first, ended a step with an error when a cell gave all of its energy to cold neighbors and the rounded parts added up to more ([failing test](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50987207525)). Rational arithmetic still made a conducting 65×16×16 advance take [4105 ms against 201 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485321786) without conduction. The serial and distributed models now share one kernel that stores each transfer as a double-double, and cells with conduction, a thermostat or an x face without a bath no longer need fractions. A Python port agreed with exact arithmetic in every certified case. `test/models/open_hall_pressure_stage.jl` checks both edge laws with exact rationals. The first distributed conduction test passed in the 2-, 4- and 8-rank physical-pencil lifecycles at `3ff3aebe` ([2-rank](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50683006981/job/156400585038), [4-rank](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50683006981/job/156400585123), [8-rank](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50683006981/job/156400584885)). The multidimensional donor now advances each cell in double-double: on 33×16 nodes a stage took 59.7 µs per node at `5126f9bf` and [2.2 µs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50674507445/job/156365873137) at `7e47a910`. With conduction it took 76.4 and 17.6 µs when its energies and transfers were still exact fractions. The truncated terms enter the conduction receipt as short dyadic values. The rates of wall cells with a bath are certified in double-double as well, and their receipts are sums of integers (`254740bf`). On one rank a bath advance then took 0.55 to 0.75 of its former time and allocated 5.4 MB instead of 13.3 on 17×8×8 nodes ([before](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51206391680), [after](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51207775345); both are relative to the unchanged RK4 advance). The planar donor keeps exact stage integrals by contract and took 9.3 µs per node-stage without heat and 12.2 with it. |
| CKPT-COST-001 | Pencil checkpoints | Saving copied every particle before writing it. The first rank then read and hashed the files of all ranks, once for the old generation and once for the new one, while the others waited. | `save_mpi_checkpoint` in the seven `ext/pencil_*_checkpoint.jl` files | All seven models share `_pencil_checkpoint_publish`. Each rank writes its particles without a copy and hashes its own file, and the first rank compares the gathered digests. `test/mpi/pencil_checkpoint.jl` also damages the old generation, which must block a replacement on every rank, and checks that a replacement leaves one generation. |
| CUDA-CKPT-001 | CUDA implicit electrostatics | Saving or restoring a checkpoint called the shared storage check without its context argument, so both raised a `MethodError`. | `_cie_host_state` in `ext/cuda_implicit_electrostatic/checkpoint.jl`; `_mixed_noalias` has one method with two arguments | The call names its context. A comparison of every package call in `src` and `ext` with the argument counts of its methods found no other mismatch. Execution on a CUDA device is pending. |
| HALL-RATE-001 | Open Hall evolving pressure | Every cell and stage formed the pressure flux, the rate and two work sums from exact fractions. | `_open_hall_pressure_rate!` and `_mixed_pencil_thermal_rate!` | Double-double values with an error bound settle ordinary cells with the same rounding, and fixed limbs hold the sums. Faces, cells that receive heat and unsettled cells keep the exact path. A Python port agreed with exact arithmetic in every accepted case, including the ends of the number range. The hosted tests passed on [1](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485015426) and [2, 4 and 8 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485321786). On one rank a 65×16×16 pressure advance fell [from 2734 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50484053842) [to 201 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485321786) in Float64. |
| ANNULUS-COST-001 | Toroidal annulus hybrid | Every RK stage rebuilt the metric and formed each nodal field, wall power and position rate from exact fractions, although nearly all of them round without doubt from a short bounded value. | [Toroidal annulus](TOROIDAL_ANNULUS_HYBRID.md); `_tah_settle` and `_tah_metric` in `src/meshes/toroidal_annulus_mesh.jl`, `src/fields/toroidal_annulus_hybrid_operators.jl` | `8ae6ead1` makes the metric once per step. Each formula is evaluated in double-doubles with an error bound, and in exact fractions only if the rounding is uncertain. Wall powers are sums of integers. The [annulus tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51211052558) passed at `ba96dcb7`. The [step comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51211047441) with `982ed8d5` reached the same bits and took 125 → 14.8 µs per ion with a circular section and 795 → 25.6 with a shaped one in Float64, and 103 → 14.2 and 529 → 21.7 in Float32. A step allocates 10 to 11 kB per ion instead of 82 to 333. |
| AYH-ORBIT-001 | Adaptive Yee hybrid | The midpoint equation of an ion was iterated by substitution. Where the electric field jumps between two cells the iteration could alternate between them, and the step was refused although a solution exists. | [Orbit equation](ADAPTIVE_MAXWELL_SOURCED.md); `src/coupling/adaptive_yee_ion_orbit.jl` | `b67332ee` uses a guarded Broyden iteration with the same acceptance test. An ion that turns back at a jump, solved by hand, [failed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51211621150) before the change and [passes](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51211697300) after it. |
| AYH-COST-001 | Adaptive Yee hybrid | Mass matrices, the Hall form, path clipping and the exact linear solver added and multiplied fractions, and each operation reduced its result by a greatest common divisor. | `_common_integers` in `src/utils/exact_arithmetic.jl`, `src/utils/exact_linear_solve.jl`, `src/fields/adaptive_yee_hodge.jl`, `src/fields/adaptive_yee_hall_induction.jl`, `src/coupling/adaptive_yee_current.jl` | `71e9c94b`, `bcaa5335`, `a496729a`, `3ec241be` and `32cfb77f` form these sums from integers over one denominator. The results are still exact, and the state digests before and after each of these commits agree. A barotropic step took [2.30, 17.8 and 72.9 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51207945366) on 8 cells, with a refined corner and on 64 cells, and takes [0.26, 0.59 and 3.9 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51214232383). A change of the mesh fell from 2.4 to 1.3 s. The [field, coupling, hybrid and sourced Maxwell tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51214237374) passed at `32cfb77f`. |
| IMPLICIT-COST-001 | Implicit hybrid and electromagnetic models | Every residual of a Newton iteration was formed from exact fractions, for each velocity and each grid value. | `_round_each_once` in `src/utils/bounded_double.jl`, `src/integrators/implicit_pic_nonlinear.jl`, `implicit_hybrid.jl`, `implicit_hybrid_heating.jl`, `implicit_em.jl` | `7b1ee4b5` evaluates each formula in double-doubles with an error bound and uses fractions only where the rounding is uncertain. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51216067227) passed. An implicit hybrid step fell from [2696 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51215991613) to [110 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51216061526) with the same state. |
| SLAB-GATHER-001 | Slab gyrokinetics | The gather chose its transverse axes in a way whose result type the compiler could not infer, so each marker allocated memory. | `_sg_other_axes` in `src/models/slab_gyrokinetic_pic.jl` | `7b1ee4b5` gives the axes a fixed type. The same two benchmark runs show [1630 ms and 2704 MB](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51215991613) before and [282 ms and 30 MB](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51216061526) after, with the same state. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51216067227) passed. |
| PENCIL-COST-001 | Distributed hybrid with evolving pressure | The pressure rate, the heat flux and the strain of gyrotropic electrons were formed from exact fractions in every cell and stage. The strain work also added quotients with a different divisor in every cell, so the receipt grew with each step and entered the checkpoints, in the serial model too. | [Distributed hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md); `ext/pencil_hybrid_pressure.jl`, `ext/pencil_hybrid_aligned_heat.jl`, `ext/pencil_hybrid_capped_heat.jl`, `src/electrons/evolving_gyrotropic.jl` | `90e0baed`, `b3aa113a` and `a20fa1fd` round certified double-doubles and add each cell of a work or entropy sum as two Float64 numbers. On 16³ cells and 4 ranks a step fell from [206, 642, 245, 1273, 2492 and 3598 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51215297105) (adiabatic, resistive, conducting, field-aligned, limited, gyrotropic) to [52, 22, 24, 37, 46 and 90 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51218149536) with the same states. The tests passed on [one and four ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51217255927), and those of the limited flux in a [later run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51218144431). Two tests bound the length of the strain receipt. |
| SOLID-COST-001 | Hybrid model of the solid torus | The mass matrix of the electric field was multiplied with vectors of exact fractions in every iteration of its solver. | `_TSHMassOperator` in `src/models/toroidal_solid_hall.jl` | `dd66d6ca` rounds certified sums, with fractions as the fallback. A field step fell from [63.3 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51214934485) to [2.7 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51217516486) and a step with 1000 ions from [120.8 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51214934485) to [32.0 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51217516486). The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51217511955) passed. The loads and energies still added quotients with a different divisor for every ion. `1848f9e1` rounds every geometric factor and quotient once to 128 bits, so the sums stay short. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51234119433) of both models passed. In [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51234124492) a step with 1000 ions fell from 40.7 to 1.27 s and a field step from 3.48 to 0.74 s, with the same state bit for bit. Checkpoints of both models from earlier commits are refused, because their energies have other last digits. |
| SERIAL-HEAT-COST-001 | Spectral heat conduction of the serial hybrid models | The transforms, the heat flux and the pressure rate ran in exact fractions in every cell and stage. In the distributed model the rounded heat flux could exceed its cap at extreme conductivities, which ended the step with an error. | [Evolving electrons](EVOLVING_ELECTRONS.md#constant-isotropic-conduction), [limited conduction](FLUX_LIMITED_ELECTRON_CONDUCTION.md); `src/electrons/spectral_conduction.jl` | `062f760c` rounds each cell formula once from certified double-doubles and shares the formulas with the distributed model. The limited flux gets a margin of two units in the last place, so it always stays below its cap. On 16³ cells a serial step fell from [4,169, 16,015 and 18,748 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51215292377) (isotropic, field-aligned, capped) to [57, 76 and 100 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51220643465) on a slower machine. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51220638902) and the [entropy reference](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51220652534) passed, and six of seven distributed digests are [unchanged](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51220648457). The capped one changed by the margin. |
| QNI-COST-001 | Quasineutral inertial hybrid | Every stage formed the rates of each ion from exact fractions, and the update of each ion added four of them. | [Quasineutral inertial hybrid](QUASINEUTRAL_INERTIAL_HYBRID.md); `_QuasineutralIonRates` in `src/electrons/quasineutral_inertia.jl`, `_qni_advance` in `src/models/quasineutral_inertial_hybrid.jl` | `50c60688` keeps the nodal fields of each stage and forms each new position and velocity once from certified double-doubles, with fractions as the fallback. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51232861700) passed. With 1024 ions on 32 cells a step fell from 1610 to 260 ms in [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51232866043), with the same state bit for bit. |
| GC-COST-001 | Toroidal guiding centre | Each of the five rates per step, each coordinate and the test for turning points were formed from exact fractions. | [Toroidal guiding centre](TOROIDAL_GUIDING_CENTRE.md); `src/models/toroidal_guiding_centre.jl` | `6596fd4a` rounds certified double-doubles. A path whose parallel velocity certainly keeps its sign needs no exact polynomial. Fractions decide where a rounding, the wall or a sign is uncertain. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51232861700) passed. With 1000 markers a step fell from 458 to 48 ms in [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51232866043), with the same state bit for bit. |
| HALL-RETRY-001 | Distributed mixed Hall controller | A trial that failed a projection gate, pressure positivity or the grid range stopped the run, while the serial controller refined the step. | `_mixed_pencil_controlled_advance!` in `ext/pencil_mixed_hall_step.jl` | All ranks now vote on the failure and refine together. `test/mpi/pencil_mixed_hall_step.jl` covers the vote and a step that only level 1 can take. An earlier form of this test passed on [2, 4 and 8 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485321786). |
| HALL-MESSAGE-001 | Distributed mixed Hall derivatives | When one rank refused its input, it still took part in the transform with the old contents of its buffer, which start uninitialized. The other ranks could then report a derivative outside the finite range instead of the failure of that rank. No result was wrong. | `ext/pencil_mixed_hall.jl`, `_mixed_pencil_transverse!` | `57cb3ba6` gives zeros to the transform. `test/mpi/pencil_mixed_hall.jl` fills the buffer with `NaN` first and [passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51090541916) at `743f6973`. |
| HALL-TEST-001 | Axial open Hall | No test, benchmark or validation case set `de2` or `η` on an open Hall model, so current inertia, Ohmic induction and their restart records had no coverage. | [Open Hall hybrid](OPEN_HALL_HYBRID.md#axial-electron-current-inertia); `src/models/open_hall_current_inertia.jl` | `test/models/open_hall_current_inertia.jl` compares the field, the push and the energies with Ohm's law, solves the same field with a dense matrix and replays both restart formats. |
| HALL-TEST-002 | Open Hall walls and heat | No test used reflecting, partly absorbing or sheathed ion faces, the electron thermostat, Robin, relaxing or finite baths, or a donor pressure step inside the model. The distributed solver shares most of this code. | `src/boundaries/open_hall_ion_wall.jl`, `open_hall_ion_sheath.jl`, `src/models/open_hall_thermostat.jl`, `open_hall_multidim_donor.jl` | `test/boundaries/open_hall_ion_wall.jl` compares every wall law with the sum over its single contacts. `test/models/open_hall_centered_pressure.jl` and `test/models/open_hall_donor_pressure.jl` compare steps with a sheath, the thermostat and each kind of bath with the written-out equations and replay a restart. `test/mpi/pencil_mixed_hall_pic.jl` tests the walls, the sheath, the thermostat and the bath laws on pencils. No defect was found. Distributed ion injection, D3 and restart on another rank count are covered by `test/mpi/pencil_mixed_hall_reservoir.jl` and `pencil_mixed_hall_state.jl`. An earlier form passed in the 2-rank extended physical-pencil lifecycle at `3ff3aebe` ([job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50683006981/job/156400585038)). |
| EMPIC-TEST-001 | Pencil EMPIC tests | A marker meant to fail its second kick was deflected by its own charge, so the expected rejection depended on the fields. | `test/mpi/pencil_empic.jl` | `14309937` lowered its weight to `2^-30`, so that its own field no longer matters. The present test of a failed second substep uses `2^-60`. |
| JET-003 | Exact block solver | Untyped constructors and helpers in the new solver raised the package total from 79 to 89 JET reports, above the cap of 86. The change came with `40b4f41a`. | `src/utils/exact_linear_solve.jl`; `src/fields/adaptive_yee_hodge.jl` | `92d898f9` types them. [Group 11](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50458560552/job/155693314776) passed with 79 reports at `0edde19e`. |
| EXACT-ROOT-001 | Exact rounding | `_inverse_root_sum_sign` multiplied by `cmp` of two exact rationals as if it were ±1. Base returns the raw GMP value, so a sum `a + b/sqrt(c)` with opposed signs could round to a wrong value or to zero. Warm [cell drag](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50443739132) had ion velocity errors of 0.858. Relativistic Yee capture [rejected valid arrivals](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50444539705) because their kinetic energy rounded to zero. Annulus thermal walls and ion RF call the same function. | [Cell drag](ELECTRON_ION_CELL_DRAG.md); [Yee capture](YEE_TERMINAL_CAPTURE.md); `src/utils/exact_arithmetic.jl` | The comparison is reduced to its sign. An exact Python port gives the logged cell drag error with the raw value and rounding error with the sign. `test/utils/exact_arithmetic.jl` checks five opposed-sign sums. [Capture passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50445613580) all 516 checks, including the two that had errored. [Cell drag passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50445616351) with one-species errors at most 5.6e-17. [Annulus walls passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50447291397) all 10,166 suite checks. |

PIC-005 passed [both allocation comparisons](EMPIC_SPECIES_IMPLEMENTATION.md#cancellation-in-the-range-fallback)
at `2ff996c7`. All 18 cases retained the stored outputs of each baseline.
The largest measured correction allocated 488,412,536 bytes.
At `16062804` the axis loop built the same roots three times per cubic
transform and replaced two completed Bluestein coefficients with integer
sums on every even line. The [plan comparison](EMPIC_SPECIES_IMPLEMENTATION.md#cancellation-in-the-range-fallback)
passed all 18 profiles against that revision. The largest correction at
`c57ddeb6` allocated 440,141,776 bytes.
The [mixed-mode run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50433920738/job/155613830267)
passed all eight comparisons on unequal axes. Warmup set each process peak.
The complete coupled controller [passed all 34 calls](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50446859145)
near both ends of the exponent range. Its [recovery cost](EMPIC_COUPLED_ERROR_CONTROL.md#cost-of-range-recovery)
is measured on grids up to 6×5×5.

[Group 11 at `e61cb75a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49442319611/job/152196382171)
reported one package finding. JET inferred that the polytropic metadata
merge at `src/diagnostics/conservation.jl:97` could receive a scalar. The
budget now binds the grid to the density type and dimension and requires
the requested interval record at this boundary. [The focused rerun](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49443959388/job/152200172080)
passed 185 checks at `c5541b0d`, including Aqua and JET with zero package
reports and 77 total. No runtime scalar return was observed.

### Clock and Poisson qualification

- `models/electrostatic.jl` compares the periodic field with sums of exact
  waves, also with a background of `2^80`.
- **VERIFIED by the same test.** A density whose mean exceeds its variation used
  to lose digits, because the rounding error of a transform is relative to the
  whole input. In `Float32` the error reached about 500 rounding units of the
  field. The solver now subtracts one of the densities before the transform.
- `integrators/abstract_integrator.jl` refuses a step at `time = 1` with
  `dt = eps(1.0)/4`, and a second fast addition that stalls at a power of two.
- **VERIFIED by control flow.** On [the original scalar path](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/0a8fb5b4b3c22b732199a200012ecaa520af8517/src/parallel/mpi.jl#L794-L812),
  valid but different local timesteps passed the collective status check.
  A [zero-step rank returned](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/0a8fb5b4b3c22b732199a200012ecaa520af8517/src/parallel/mpi.jl#L1056-L1069)
  while positive-step peers proceeded to a reduction. The shared preflight
  now compares values before returning. `mpi/replicated_hybrid.jl` checks that
  ranks with different intervals, subcycles, migration settings or populations
  refuse the call and stay unchanged.

On `1dc9babc`, [Poisson](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49438493506/job/152181617853),
[clock](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49438493506/job/152181618151)
and MPI smoke jobs at [2](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49438493506/job/152181617345),
[4](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49438493506/job/152181618032)
and [8 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49438493506/job/152181617803) passed.

**VERIFIED by data flow.** At [`e61cb75a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/e61cb75af0b2f9dd6c118a4abdf59a1b9d1d41f3/src/parallel/mpi.jl#L861-L883)
the first moment agreement reduced `T[nf, 0]` before comparing precision.
The array reduction then used the local grid size. Neither boundary checked
that every rank supplied the same MPI datatype and count. The new preflight
compares the lengths and bytes of grid and configuration records before any
typed physics reduction. Moment deposition also reports rank-local failures
before the reduction. Multirank cases now vary precision, cell counts, box
lengths, shape and model and check checkpoint rejection before publication.

**VERIFIED in [MPI pressure rollback](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49447619449/job/152213029935).**
The [zero-duration call](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/8d07a1aea98b3440235c7d96b6597987859f184a/test/test_evolving_pressure_mpi.jl#L228-L257)
rejected a rank-local invalid resistivity after the full model was added
to agreement. The zero-step record now compares the pressure mode without
serializing unused physics. Positive steps still compare the entire model
and shape. Both paths use the same collective sequence, so mixed zero and
positive requests still reject.

### Periodic shear coordinates

**VERIFIED by arithmetic.** The [old map](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/2b581134c66b127c20f29bc63f330aa99ac8b615/src/meshes/periodic_shear_mesh.jl#L85-L101)
rounded the sum before taking its remainder. At unit period, x = 1/4 and
a shift of 2^53, the stored Float64 sum equals the shift. A shift of one
period at `floatmax` can overflow. The map now reduces the exact stored
operands at a wrap. Tests exercise the forward and inverse maps in both
precisions.

### Persistent planar NGP

**VERIFIED by constructor dispatch.** The [NGP constructor](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/b18a9648d2ce599e3d828697cea8f8dc7578be59/src/models/empic_ngp_persistent.jl#L131-L142)
used the [public collection's default strides](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/b18a9648d2ce599e3d828697cea8f8dc7578be59/src/models/empic_collection.jl#L972-L988).
Its own [binding check](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/b18a9648d2ce599e3d828697cea8f8dc7578be59/src/models/empic_ngp_persistent.jl#L202-L217)
requires an absent leapfrog schedule. Private planar construction now leaves
the full-time controller in sole control. Ordinary EMPIC1D retains its
default strides. Regression coverage includes fixed and mobile markers
at ties, including the periodic seam. The [jump and calendar campaign](EMPIC_COUPLED_ERROR_CONTROL.md#planar-jump-and-calendar-campaign)
adds nonzero impulse work, simultaneous crossings and continuation after
both retiming and sampled proposals.

### Dividing EMPIC schedule

**VERIFIED by arithmetic.** The [species planner](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/c8afe1b111ee906b649f425a56d5cea9ade5dc1e/src/models/empic_schedule_planning.jl#L129-L148)
checked only the rounded opening kick. With `h = 1/32`, a previous interval
of `nextfloat(h)` and a new interval of `h`, the exact half sum exceeds
`h` by half an ulp but rounds down to `h`. Planning and application now
check both durations. The divisor search retains its best trial without
recomputing it. The regression enumerates a weighted schedule and checks
carried phases on both electromagnetic owners and in both precisions.

### Cartesian communicator creation

**VERIFIED by control flow.** With two ranks and layouts `(1,)` and
`(2,)`, [the local size check](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/11f5972e932137fa8aeb8b4c29722d6efb4a5755/src/parallel/mpi.jl#L119-L139)
threw on only the first rank while the other entered `MPI.Cart_create`.
Creation now compares the dimension count and reorder flag before the
shape and periods. Every layout constructor validates the rank product,
and `mpi_dims_create` checks both MPI integer limits before allocation.
Regression cases vary one argument at a time before creating a valid grid.
[Both ranks passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49454087667/job/152234592370)
all five agreement and recovery checks at `3a1774d8`.

### Migration at rank faces

**VERIFIED by control flow.** [The append fast path](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/86bc1d0020636adf915f5b6af3380954c685178d/src/particles/migration.jl#L62-L69)
read only the weight count before accepting empty input. Clearing just
the weights of a one-marker source left a populated ID and position but
silently skipped the source. Append now checks every source axis first.
Valid empty views still need no destination growth.

**VERIFIED by arithmetic.** The [previous bounds and owner calculations](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/bb44e91d291a55e84364d73a6684629e634b0548/src/parallel/domain_decomposition.jl#L94-L129)
multiplied a box length or particle position by the rank count before
division. At two ranks and `L = floatmax(T)`, the last upper bound used
`(2L)/2`, which overflows. Ownership also recomputed the index independently
of the rounded bounds. Both paths now use the same stored cuts. Tests
exercise neighbors of the 29/100 face, extreme box lengths and both edge
policies in each precision.

**VERIFIED by data flow.** [Outbound packing](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/89657ff2f604ac49aa7a466cff69df1c862a4a21/src/particles/migration.jl#L7-L19)
allocated a fresh set, then copied an indexed temporary into each array.
Dense sends now retain those independent gathers directly. The destination
list is created once per peer. MPI decodes each bounded receive slice
in place. [All four two-rank comparisons passed](PARTICLE_STORAGE_CONTRACTS.md#migration)
with fewer allocations for the complete call including classification and assembly.

### Slab exchange

**VERIFIED by control flow.** At [`e0cdbd2a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/e0cdbd2ae87c82e2bed4715a981c27bcc30af49a/src/parallel/mpi.jl#L1222-L1238)
one short slab threw locally before its peers exchanged counts. The
[count exchange](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/e0cdbd2ae87c82e2bed4715a981c27bcc30af49a/src/parallel/mpi.jl#L1275-L1311)
also admitted equal counts with different datatypes or shapes. The new
protocol checks the entire component tuple collectively and packs both
faces before communication. Local and MPI sizing use `halo ≤ size ÷ 3`
to avoid overflow in `3halo`. The multirank regressions cover incompatible
messages, an invalid second component and subsequent valid exchange.

**VERIFIED by control flow.** The [local field](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/8d07a1aea98b3440235c7d96b6597987859f184a/src/parallel/domain_decomposition.jl#L237-L252)
and [moment](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/8d07a1aea98b3440235c7d96b6597987859f184a/src/parallel/domain_decomposition.jl#L327-L342)
loops committed one component before validating the next. The local reference
now checks all face shapes and storage first. It reads disjoint faces directly,
including unequal slab lengths, and adds the lower contribution first when
both neighbors feed one owned cell. The MPI path also rejects aliased
components collectively. Regression cases cover unchanged data on rejection
and rank-dependent slab lengths.

### Replicated diagnostic reductions

**VERIFIED by control flow.** On [`469ed1ca`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/469ed1ca8b0fd637d3bf4c5f36a91e3cf1f7e876/src/parallel/mpi.jl#L663-L715)
each rank traversed local names in its own order. For `(n=2,e=3)` and
`(e=3,n=2)` the first sum paired 2 with 3, despite different keys.
The new preflight stages the leaves and compares the complete ordered
layout and operation before reducing. The multirank suite exercises
key order, shape, precision, invalid leaves, conflicting operations
and successful reuse. Hybrid moments already have a checked common grid.
They use in-place host reductions to avoid four grid copies per deposition.

**VERIFIED by type and storage rules.** In [the original plan](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/919f6ccca071a34376a0504753a98e22860041eb/src/parallel/mpi.jl#L669-L687)
the send and receive elements both had the input type. Julia 1.13
(`base/bool.jl:169,191`) makes `true + true` the integer 2 and rejects
its conversion to Bool. Both the serial array assignment and MPI.jl's
custom operator store (`src/operators.jl:89–99`) required that conversion.
Both paths now count in `Int`, including singleton and packed inputs.
MPI uses logical AND and OR for Boolean extrema and checks the original
input type across ranks before reducing.

[The Boolean regression run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49451864147/job/152227039548)
passed 456 single-process assertions and 17 diagnostic checks per rank.

**VERIFIED by dispatch.** MPI.jl 0.20.29 (`src/operators.jl:58–67,82–117`)
uses native operators for machine integers through 64 bits, Float32/64
and complex sums. The [earlier leaf](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/67d0aaa099df6f16592a029c83f68b1918b32c59/src/parallel/mpi.jl#L687-L709)
also requested an MPI operator for fixed-width rationals. That selects
a C callback on x86 Linux, where Julia's checked addition can throw
(`base/rational.jl:356–362`). Non-native numbers now use a rank-ordered
host fold. The overflow regression adds one to `typemax(Int)//1`,
then reuses the communicator for exact sums, extrema and empty data.

**VERIFIED by dispatch.** [The old staging decision](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/deef6c8974d62cec1f37ba2f38dff0f95e89d672/src/parallel/mpi.jl#L572-L596)
searched the printed type, including parameters of wrappers. For a
three-row parent, a view of rows one and two has strides (1,3).
MPI.jl 0.20.29 (`src/buffers.jl:388–393`) checks only the first stride
and sends a contiguous count. Direct device buffers now require the
array type supported by the loaded MPI extension. Host regressions
cover CUDA type selection and copying a strided view back without
touching the excluded row. Direct GPU transport still needs hardware.

### Checkpoint migration follow-up

**VERIFIED in [two-rank MPI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49447878515/job/152213661158).**
The [fault injector](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/8d07a1aea98b3440235c7d96b6597987859f184a/test/test_mpi_checkpoint_collections.jl#L240-L260)
looked for an unpublished directory while the agreement buffer was being
serialized. [Generation setup follows agreement](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/8d07a1aea98b3440235c7d96b6597987859f184a/src/parallel/mpi.jl#L416-L457),
so the search found no directory. The fixture now injects independent
agreement and rank-file serializer failures. The cleanup fault runs only
on the file stream. Both captured exceptions, the obstruction contents
and the previous generation must still survive.

[The repaired two-rank run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49449315819/job/152218528396)
passed 429 single-process checks. Each MPI rank passed 31 slab assertions,
52 publication assertions and 100 pressure rejection and rollback assertions.

Source comparison with published `454b7df2` shows that `c3994702` removed
accepted legacy readers for EMPIC collections, adaptive open Yee EMPIC,
implicit Yee EMPIC, CUDA hybrid, MPI/CUDA electrostatics and Metal hybrid.
`f889ef28` restored these readers. The hosted `checkpoint-migrations` suite
exercises raw and archive restores for both serial EMPIC forms, adaptive
open Yee schemas 9/10 and periodic implicit Yee schema 1.
[All 578 checks passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49440629354/job/152188857454)
with reconstructed fixtures. The [MPI/CUDA host checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49442319611/job/152196382094)
passed all 32 migration assertions for legacy manifests and shards,
including changed slab cuts. Device entry points and live redistribution
still need qualification.

## Closed defects

| Area | IDs and fix commits | Resolution |
| --- | --- | --- |
| Hybrid energy total | ENERGY-004 kinetic `850fe46`, field `5df5c38`, CGL `63f2420`, inertia `ffdb522`, complete sum and certificate `d4ca0854`, hosted comparison `a1dc4db7` | Compose all reservoirs before rounding the total. [All 132 large-field profiles passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50434439698), including requested and charged byte parity for 48 inertia profiles. [All five matrices](EVOLVING_ELECTRONS.md#energy-budget-measurements) have passing results across two revisions. |
| Julia 1.13 CI | CI-006, CI-008–017 `c713dc7f`, `fbe0a0b5`, `5e09c77e`, `41c995d3` | Fixed MPI configuration, fixed-source diagnostics, formatting, Yee capture, clock and restore dispatch. [Four remaining reports](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49069529047/job/150941340643) concerned multirate wall replay. Pairing thermal work with its velocity storage and dispatching on event type brought [JET](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49071554623/job/150947035480) to zero package reports and 77 total (limit 86). [All 28 jobs passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49071554623). |
| Time stepping and restart | TIME-001 `def6548` `66ae6f3`, TIME-002 `236d5d9`, TIME-003 `f437600`, CFL-001 `27b4c8d`, SUBCYCLE-001 `c5fef77`, RESTART-001 `1138317`, RESTART-002 `b200c76`, RESTART-003 `9856971`, RESTART-004 `5c47d75`, RESTART-005 `ecb8c86` | Correct half-step and kick intervals after `dt` changes. No clock overflow and no step-counter wrap. Timestep recommendations keep their range. General EMPIC has electron subcycling. CAM-CL, ES, EM, Hall-MHD and multispecies hybrid all have checkpoint and archive support. |
| Checkpoint and I/O | IO-001 `d1db13d`, IO-002 `236d5d9`, IO-003 `c7b1c6f`, IO-004 `b228b3f`, IO-005 `236d5d9`, IO-006 `9397d9b`, IO-007 `5af7a73`, IO-008 `ba7da29`, IO-009, IO-010 `876baf7`, IO-011 `fe519e9`, IO-012 `f3790118`, MPI-001 `230fd58`, MPI-002 `aba03a9` | `save_run` reads back its own output. Restore rejects changed model parameters, aliased or overlapping storage, detached configuration links and invalid clocks. Field reads are bounded and HDF5 handles strided views. A failed serial or MPI save leaves the previous checkpoint intact, and a validation failure on one rank restores no rank. Implicit Yee cavities with unequal cells can be saved; every attempt had [raised a method error](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50448149315). |
| Particle storage and moments | PERF-001 `58fa769`, MOM-001 `d2c3da7`, GROWTH-001 `16c9776`, GROWTH-002 `7c6e1e4`, MOMENT-001 `240f77c`, MOMENT-002 `4cd642c`, MOMENT-003 `6ad7276`, THR-007 `240f77c` | Vector gather evaluates the stencil once. Particle weights are no longer used as scratch. Append and migration reject non-resizable or aliased storage and publish nothing on failure. Per-species and combined charge and current moments keep their finite values. Threaded deposition rejects aliased outputs. |
| Multispecies hybrid | MSPEC-001 `b57d11e`, MSPEC-002 `67f01b7`, MSPEC-003 `ac88424` | Hybrid, CAM-CL and MPI steppers evolve ordered ion collections. Collection energy and momentum budgets handle empty populations. |
| ES/EM PIC fields | PIC-001 `43b6587`, PIC-002 `0f53361`, PIC-003 `8e7d5be`, PIC-004 `4f4fec4`, PIC-006 `b73abfe`, PIC-007 `7b50b51`, VALID-001 `e9c4fa7` | The continuity diagnostic reports changes in total charge. Maxwell curl, Poisson/Gauss projection and the legacy Nyquist and longitudinal current paths keep representable results. Validation case 20 meets its charge-residual tolerance. |
| Energy and closures | ENERGY-001 `bef9802`, ENERGY-002 `240f77c`, ENERGY-003 `2330379`, ENERGY-005 `5df5c38`, ENERGY-006 `6e7fb01`, ENERGY-007 `7104c61`, ENERGY-008 `daea194`, ENERGY-009 `dd539da`, ENERGY-010 `5c2796b`, CLOSURE-001 `0d8c8e8`, CLOSURE-002 `15662e1` | EM, relativistic, isothermal, polytropic, magnetic and shock-flux energies keep finite complete values. True overflow is reported rather than hidden. The energy documentation no longer equates the Ohmic quadratic form with total loss. Polytropic pressure is accurate, and the pressure path rejects union element types. |
| Hall-MHD | HALL-001 `f1f946e`, HALL-002 `d950dde`, HALL-003 `f96502c`, PERF-002 `870b544` | The final projection and Ohm evaluation no longer throw. Density exactly at the floor is accepted, and infinite electric fields are rejected. Forward transforms are reused across gradient axes. |
| Guiding centre | GYRO-001 `2eeecd6`, GYRO-002 `e9991e9`, GYRO-003 `109fe7a`, GYRO-004 `3dd9f24`, GYRO-005 `de6151d`, PERF-003 `bc7e209` | Drift, parallel velocity, position, public drift helpers and ring averages keep finite results. Ordinary ring points avoid repeated expansion work. |
| AMR | AMR-001 `d23dec5`, AMR-002 `06b637a`, AMR-003 `c083043`, AMR-004 `ffb23ae`, AMR-005 `e5b082a` | Affine profiles stay exact, and cell centres, reconstructed children, restriction and output conversion keep their precision. |
| Radiation and relativity | RR-001 `fdca823`, RR-002 `6d9b0b74`, RR-003 `6d9b0b74`, REL-001 `43881de` | Radiation inputs are validated after conversion. For `Float16`, `Float32` and `Float64` particles, drag scales the velocity by a factor in [0, 1], so it stays finite and never heats. Concurrent `BigFloat` use is tracked under NUM-001. Superluminal stored components are rejected. |
| Other models and MPI | KDV-002 `c5d7e94`, RAY-001 `6a6b316`, COLL-001 `b251cb7`, PERF-004 `0f5b205`, PERF-005 `afc324f`, PERF-006 `b3e2eb6` | The KdV filter removes excluded-input and cutoff aliases. Ray-tracing magnetic derivatives are stable. Ionization stays accurate at floating-point boundaries. FFT plans, dyadic digit extraction and rank classification avoid repeated allocation. |
| Whistler allocation | CI-007, [31ee848d](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48983836361/job/150662626393) | Group 1 passed the whistler packet checks with the original allocation limit. |
| CI, tests and packaging | PKG-001 `4b5611d`, CI-001 `68b854d`, CI-002, CI-003 `240f77c`, CI-004 `240f77c`, CI-005 `4c03c87`, FORMAT-001 `cf53bc4`, JET-001 `c76e39c`, JET-002 `6341c4b`, TEST-001 `44f749f`, TEST-002 `15662e1`, TEST-003 `15662e1` | Aqua import errors fail the job. Active automatic runs finish while the latest revision waits. The 8-rank job fits its time limit, and the MPI publication fixture no longer races. Test fixtures are fully initialized, and the prior JET baseline passed. |

## Verification commands

- Hosted CI: `gh workflow run HybridPlasmaPIC-CI.yml --ref <branch>`. It runs
  the package suite on the latest stable Julia 1.x release, with the tests in
  `test/mpi` on 4 ranks. See [CI](CI.md).
- Kernel timing and allocation: `julia --project=. benchmark/benchmarks.jl`.
- Validation: `julia --project=validation validation/run_validation.jl --quick`.
- Before committing: `git diff --check`, and format with JuliaFormatter
  using `.JuliaFormatter.toml`.
