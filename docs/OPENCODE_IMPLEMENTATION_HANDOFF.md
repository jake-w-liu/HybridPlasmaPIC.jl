# OpenCode implementation and acceptance handoff

This document defines the full simulator scope as 44 work packages (P00–P43), their acceptance dependencies and the acceptance gates G1–G10 that every package must pass. It owns scope, not status:

- Current per-package status: [package status](OPENCODE_PACKAGE_STATUS.md).
- The 79 milestones: [acceptance tracker](OPENCODE_ACCEPTANCE_TRACKER.md).
- Supported model combinations: [support matrix](OPENCODE_SUPPORT_MATRIX.md).
- Source recovery, revision boundaries and publication workflow: [continuation handoff](CLAUDE_HANDOFF.md).

The frozen November packet holds the original package records and source reviews: [packet index](../handoff/2026-11-09/README.md), [work-package records](../handoff/2026-11-09/WORK_PACKAGES.json), [issue register](../handoff/2026-11-09/ISSUE_REGISTER.json), and the reviews for [CAP-002–006](../handoff/2026-11-09/reviews/CAP002_006_REVIEW.md), [CAP-001 and CAP-007–011](../handoff/2026-11-09/reviews/CAP001_007_011_REVIEW.md) and [remaining source and transport slices](../handoff/2026-11-09/flux-proposal/REMAINING_CAP010_CAP011.md). They are design evidence, not proof that a method passed execution.

## Working rules

Review each coherent change by source inspection and push it to `main` with its tracker updates. GitHub queues each push under the [branch concurrency policy](CI.md#main-workflow). Check the failing SHA before comparing logs with the current source and repair confirmed defects. Final qualification requires all checks on the exact published revision. Never raise the JET cap (`JET_TOTAL_BASELINE = 86` in `test/quality/jet.jl`), weaken filters, loosen numerical tolerances, remove cases, skip failed jobs or turn errors into success to obtain green CI. Source review alone cannot establish runtime or scientific correctness.

<a id="first-actions-and-parallel-execution"></a>
## Working order and parallel lanes

1. Freeze a short pre-edit contract per slice: equations, admitted inputs, canonical owners and callers, commit point, checkpoint schema, independent oracle, resource targets and matrix rows. Set error, order and noise thresholds from a derivation or pinned reference before seeing results.
2. Implement evolution, diagnostics, rejection, persistence and docs together. Review every caller. Address confirmed failures from automatic CI as they arrive. Run the focused hosted suites after the implementation phase.
3. Update the package status, tracker, support matrix and user guides together at the same revision.
4. After the last implementation, run a fresh whole-code audit, then qualify and publish the final revision under P43.

Acceptance dependencies govern when a package can close; they do not serialize unrelated design or source work. Split a blocked composite package into owned sub-slices with their own evidence and leave the parent open. Every composed row also depends on its serial physics, geometry, schedule, IO and backend prerequisites even when the graph below omits them.

| Lane | Packages | Shared paths that need lead coordination |
|---|---|---|
| CI and integration | P00–P01, central registrations, release qualification | `src/HybridPlasmaPIC.jl`, `Project.toml`, `.github/workflows/`, shared IO unions and codecs, global docs, `test/runtests.jl` |
| Collisions and sources | P02–P03, P35–P39 | `collisional_hybrid.jl`, collision, checkpoint and RNG owners, particle growth |
| Bounded EM and open boundaries | P04–P07, P32–P34 | Yee field, boundary and coupling owners; implicit EM and source/current owners |
| Distributed and device | P08–P15 | Extension registration and shared array/operator interfaces (single writer) |
| Implicit, geometry and AMR | P16–P24 | Shared nonlinear, pressure, current and mesh owners |
| Species and control | P29–P31 | Collection, full-PIC, kinematics and checkpoint paths |
| Electron transport | P40–P41 | Energy equation, closures, collision, integrator and checkpoint owners |
| Physical validation | P25–P28 | Shared examples and case labels |
| Final audit and release | P42–P43 | No concurrent source changes during the final acceptance snapshot |

Never assign two writers to the same path. The integration lead owns imports, exports, registrations, shared docs and merges; other agents propose hunks for shared paths.

## Acceptance contract for every package

Record G1–G10 separately as pass, fail, pending or physically justified N/A. A source-only change is `source reviewed`; it is `complete` only after every applicable gate passes. An unavailable required device, dataset or benchmark stays pending, not N/A. Derive applicability from the model (adiabatic-electron gyrokinetics with a fluid pressure module is not a required combination); missing promised physics is never an applicability exclusion.

| Gate | Evidence required to pass |
|---|---|
| G1 — model | Equations, normalization, centering, geometry, boundary and source exchanges, admitted dimensions, shapes and precision, and limitations. Conservation is derived as exact-discrete, convergent or statistical. A defect ledger does not replace physical accuracy. |
| G2 — architecture | Canonical owners and every affected caller, constructor, diagnostic, extension and checkpoint reader are read. One physical policy owner where equations agree; public API and schema preserved or migrated. No fake fallback, silent host solve or advertised unimplemented mode. |
| G3 — baseline and discriminators | Frozen parent source, dependencies, input, RNG and contract. At least three wrong-method challenges (sign error, omitted term, wrong metric or weight) that compact controls would catch, using existing harnesses. |
| G4 — independent result | Derived, manufactured or independent oracles and pinned external data for production claims. Separate timestep, mesh and particle-noise refinement; declare order, fit range, uncertainty, tolerance and held-out observables before results. Solver claims need self-consistently evolving fields and particles. |
| G5 — failure and publication | Aliases, invalid, nonfinite and out-of-range inputs, empty and boundary cases, budget exhaustion, incomplete solves and IO failure. Before the commit point, a failed operation preserves physical state, time, phase, history, IDs and RNG. Recoverable collective validation is distinguished from fatal transport failure. |
| G6 — persistence | Raw and archive forms, versions and migrations, corrupt and stale input, independent destination objects and fresh-process continuation, retaining every half-step, controller, source, layer, surface, RNG and mesh state. Changed rank or device layouts need declared numerical or statistical equivalence. |
| G7 — language, compiler and CI | Project minimum Julia and latest stable, focused and neighbor tests, full tests, Aqua, concrete inference, whole-package JET trees, formatting and all required exact-head workflows, with resolved versions read from logs. |
| G8 — real backends | Declared paths run on real 2/4/8 ranks, CUDA and Metal hardware, and multiple nodes or devices where claimed, covering ownership, migration, halos, reductions, device failure and restart. Emulation, extension loading and one-rank calls do not count. |
| G9 — resources and independent audit | Paired baseline and candidate workloads with predeclared accuracy targets; whole initialization, evolution, diagnostics, save/restore, allocation, peak memory and transport measured at the required sizes. A fresh reviewer traces final formulas, callers and rejected inputs. |
| G10 — user-facing truth | README, guides, examples, API and schema docs, support matrix and acceptance records updated at the same revision, with limitations and pending backends stated. Publish only the accepted source, with raw logs and data retained. |

For unchanged paths, preserve documented bits, zero-allocation promises and fixed absolute budgets. A paired 1.5× slowdown screen can flag regressions where it already applies; it is not an optimization target and never relaxes a stricter gate. New hotspot targets come from a measured baseline recorded before editing. Optimizing a primitive while full-step time or memory regresses does not pass G9. No finite audit proves global absence of bugs or a global speed maximum.

## Support matrix and evidence records

The [support matrix](OPENCODE_SUPPORT_MATRIX.md) has versioned rows for meaningful combinations of model, geometry and dimension, particle shape and kinematics, electron closure, collision and source law, species schedule and controller, field, material and open boundary, backend, precision and checkpoint schema. Every promised combination maps to a package and a case, and unsupported is kept separate from validated. The required scope cannot shrink to make the tracker green.

Each evidence record stores:

- Milestone and package IDs, owner, domain and applicable gates.
- Parent, candidate and accepted commits; the full command or workflow input; resolved dependencies, actual Julia version, threads, ranks, devices and input or seed hashes.
- The predeclared oracle, expected order, error, noise and resource budgets, and the raw baseline, candidate and rejected outputs.
- Per-gate pass, fail or pending, raw artifact URL and checksum, reviewer disposition and open limitations, with source review recorded separately from executed acceptance.
- For each CI failure: the job, the first failing operation and its raw error, the source owner, the fix, affected callers and the rerun. An unmeasured explanation is labelled a hypothesis together with its decisive test.

Re-resolve the latest stable Julia at the start of work and at release, record the resolved versions from logs, and check dependency compatibility in the resolved environments rather than from `Project.toml` text.

<a id="packages"></a>
## Detailed work packages

Every package inherits G1–G10 and the milestone text in the acceptance tracker. Owners are the current files to read first; new files are added only after architecture review. "Now" names what exists in source; it does not mean the package is accepted. Status and evidence live in the [package status](OPENCODE_PACKAGE_STATUS.md).

<a id="p00"></a>
### P00 — Freeze and reconcile takeover

CAP-GLOBAL · depends on: none · owners: `Project.toml`, `docs/DEEP_DEBUG_TRACKER.md`

- **Deliver:** Inventory refs, worktrees and source packets without losing work; establish the model, support and evidence matrices.
- **Close when:** An isolated checkout, verified packet hashes, exact source, dependency and hardware baseline, named owners, and a matrix row for every required combination.

<a id="p01"></a>
### P01 — Close current CI and compiler regressions

CAP-GLOBAL · depends on: [P00](#p00) · owners: `.github/workflows/HybridPlasmaPIC-CI.yml`, `.github/workflows/benchmarks.yml`, `test/quality/jet.jl`, `src/models/empic_collection.jl`

- **Now:** The November loader and compiler repairs are in place. The whole-tree JET cap stays at 86. Later CI findings and pending evidence are tracked in [Open defects](DEEP_DEBUG_TRACKER.md#open-defects).
- **Deliver:** Triage every failed job from raw logs (compiler trees, formatter findings, focused prerequisites, MPI failures) and keep every numerical, compiler and resource gate.
- **Close when:** Every failure has a raw-log and source disposition, and minimum and latest Julia, focused and neighbor tests, Aqua, concrete inference, whole-tree JET and all required exact-head jobs pass.

<a id="p02"></a>
### P02 — Complete serial collision resources and regimes

CAP-001 · depends on: [P01](#p01) · owners: `src/particles/coulomb_local.jl`, `src/particles/collisions.jl`, `src/particles/coulomb_scattering.jl`

- **Now:** Serial BGK, local Coulomb, MCC and ionization. [Local Coulomb](LOCAL_COULOMB.md)
- **Deliver:** Occupancy, species, weight and exponent-span range work and full-operation optimization.
- **Close when:** Independent drift, diffusion, rate and isolation checks; seeded unequal-weight statistics; empty, singleton and odd cells; paired time, allocation and peak-memory targets frozen before optimization.

<a id="p03"></a>
### P03 — Complete rank/device collision ownership

CAP-001 · depends on: [P02](#p02), [P08](#p08), [P13](#p13) · owners: `ext/pencil_collisional_pic.jl`, `ext/pencil_collisional_empic.jl`, `ext/HybridPlasmaPICCUDAExt.jl`

- **Now:** Pencil electrostatic, EMPIC and every native pencil hybrid closure draw collisions from [global-cell keys](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md) with seeded replay on matching or changed layouts. They use the device-portable keyed Philox4x32-10 stream, or SHA-256 beyond `2^32-1` cells or steps. CUDA and [Metal ES](METAL_ELECTROSTATIC.md) own same-species equal-weight Coulomb pairs and odd triplets and support a matched cross-species channel with unequal masses and a common marker weight. Both accept stochastic unequal weights. With `pairing=:reuse`, each smaller-list marker owns a sequence of kicks with the actual reuse count in every rate. [Counter stream](DEVICE_COUNTER_STREAM.md) · [CUDA electrostatics](CUDA_ELECTROSTATIC.md)
- **Deliver:** Cross-rank pairing or whole collision cells per rank; device pairing, stream and reuse ownership.
- **Close when:** On real 2/4/8 ranks and devices: unique pair coverage, empty peers, imbalance, conservation in expectation, rank-local and device rejection, and advanced-stream continuation.

<a id="p04"></a>
### P04 — Accept current bounded Yee families

CAP-002 · depends on: [P01](#p01) · owners: `src/models/yee_electromagnetic_pic.jl`, `src/models/yee_impact_longitudinal_pic.jl`, `src/models/yee_absorbing_longitudinal_pic.jl`

- **Deliver:** Validate the finite-cloud PEC, event-free EM and longitudinal impact and capture maps before extending them.
- **Close when:** Independent cavity and trajectory oracles; continuity and Gauss; particle, grid and plate work; both polarizations; force-driven refinement, late undo and raw/archive continuation.

<a id="p05"></a>
### P05 — Implement general material particle boundaries

CAP-002 · depends on: [P04](#p04) · owners: `src/models/yee_electromagnetic_pic.jl`, `src/models/yee_impact_longitudinal_pic.jl`, `src/models/yee_absorbing_longitudinal_pic.jl`, `src/models/adaptive_yee_empic.jl`

- **Now:** Bounded 1D3V Yee plates support specular, tangential-restitution and capture contacts, plus relativistic reflecting contacts with transverse damping. A [thin sheath](YEE_TERMINAL_CAPTURE.md#prescribed-thin-sheath) compares single-particle normal energy with the signed electrostatic barrier, then turns or re-emits the marker. Adaptive Yee supports specular, passive-restitution, thermal and prescribed sheath contacts on 3D faces, edges and corners, exact first-wall capture, and prescribed or thermal emission. Only transmitting sheath faces share thermal work. [Mixed rough faces](ADAPTIVE_YEE_EMPIC.md#tangential-restitution-and-drift) apply passive tangential slip, admit different wall velocities, and account for mechanical work in synchronized and multirate updates (27/28). Grounded solid toroidal PIC supports repeated stationary elastic or passive contacts on isolated polygon facets with independent normal, poloidal and toroidal restitution. Stationary thermal walls can set one temperature per facet. [Adaptive 3D thermal stocks](ADAPTIVE_YEE_EMPIC.md#finite-thermal-stock) cap each face or patch independently, retain charge by population and face, and replay grouped thermal cohorts through depletion. [Material Yee PIC](MATERIAL_YEE_PIC.md) splits D2/3 paths at all crossed cells and simultaneous contacts, with charge, impulse and energy transfers for finite births, returns and collection (schema 1). [Plate walls](YEE_TERMINAL_CAPTURE.md) · [Longitudinal contacts](YEE_IMPACT_LONGITUDINAL.md) · [Adaptive EMPIC](ADAPTIVE_YEE_EMPIC.md)
- **Deliver:** Complete 2D/3D crossed-cell, face, edge and corner paths; repeated impact, capture and injection; transverse, material, sheath and emission laws; surface reservoirs and IDs.
- **Close when:** No lost path remainder or duplicated charge or IDs; local continuity including wall flux; impulse and energy in the receiving reservoirs; simultaneous events, late failure and pending-event restart.

<a id="p06"></a>
### P06 — Accept absorbers and implement open plasma coupling

CAP-002 · depends on: [P04](#p04), [P05](#p05) · owners: `src/models/yee_pml.jl`, `src/models/yee_conductive_layer.jl`, `src/models/yee_electromagnetic_pic.jl`, `src/models/adaptive_yee_emission.jl`, `src/models/adaptive_yee_emission_thermal.jl`, `src/io/yee_pml_checkpoint.jl`, `src/io/yee_electromagnetic_checkpoint.jl`, `src/io/adaptive_yee_empic_checkpoint.jl`

- **Now:** Vacuum conductivity and ADE PML, with an optional complex-frequency-shifted stretch (`kappa_peak`, `alpha_peak`) and prescribed 1D transverse current with work replay. Bounded 1D3V charged Yee composes a transverse conductive layer with terminal capture and prescribed or thermal kinetic inflow. Source-free relativistic runs support one terminal or earlier exit per step with both damping halves in replay. Adaptive Yee schedules thermal births on PEC collectors. Resident CUDA and Metal D1 PEC vacuum add graded conductive layers with exact represented loss. Both can drive the layer with transverse current and replay its signed work. The [packet campaign](../benchmark/yee_layer_characterization/README.md) measures graded conductivity, ADE PML and CPML against extended vacuum and bare PEC controls. [PML](YEE_PML.md) · [Terminal capture and inflow](YEE_TERMINAL_CAPTURE.md) · [Adaptive inflow](ADAPTIVE_YEE_EMPIC.md)
- **Deliver:** Measure existing layers; derive charge-compatible particle exits and injection; qualify newborn drift across opposing and adjacent faces, corners, periodic wraps, restart and late rollback.
- **Close when:** Reflection versus angle, frequency, polarization, thickness and resolution; corner overlap and late-time behavior; layer memories and work through restart; plasma charge, Gauss and boundary flux with long-run stability.

<a id="p07"></a>
### P07 — Compose nonperiodic production physics

CAP-002 · depends on: [P05](#p05), [P06](#p06), [P10](#p10), [P14](#p14), [P31](#p31) · owners: `src/models/yee_electromagnetic_pic.jl`, `src/models/full_pic.jl`, `ext/pencil_empic.jl`

- **Now:** Bounded 1D3V Yee resolves tied and successive captures with live current and plate accounting, composes with scheduled species/plate inflow and the conductive layer, and supports relativistic event-free motion, specular reflection, proper-normal passive restitution and Maxwell–Jüttner thermal walls. Each relativistic reflecting law composes with the transverse layer (25–27), as does strict event-free relativistic drift (28). Relativistic terminal or single drift capture runs without the layer (29/30) or with it (31/32). Nonrelativistic diffuse thermal reservoirs can also prescribe tangential flow with separate wall-frame heat and work. [Finite 3D thermal sources](ADAPTIVE_YEE_EMPIC.md#finite-thermal-stock) share contact and birth limits across the active faces. [Cartesian material walls](MATERIAL_YEE_PIC.md) admit relativistic returns and finite scheduled births together. [MPI particle slabs](MATERIAL_YEE_PIC.md#mpi-particle-ownership) exchange live endpoints, exact source contributions and boundary transfers on every fine step. [CUDA PEC particles](CUDA_YEE_PEC_PARTICLES.md) support classical and relativistic specular contacts with replayed plate work. [Capture](YEE_TERMINAL_CAPTURE.md)
- **Deliver:** Compose relativistic and scheduled species, curved material fields, thermal boundaries, domain ownership and device residency with the accepted boundary model.
- **Close when:** Each supported combination has phase, current, impulse, work and full persistent state; an independent bounded-plasma comparison; whole-operation rejection; rank and device acceptance at matched error.

<a id="p08"></a>
### P08 — Close distributed layout and operator contract

CAP-003 · depends on: [P01](#p01) · owners: `src/parallel/pencil_decomposition.jl`, `ext/pencil_fourier.jl`, `ext/pencil_particles.jl`

- **Now:** Periodic physical-pencil spectral operators include half-cell shifts, staggered derivatives and explicit or automatically fitting process grids. A scoped active communicator leaves excess parent ranks with zero ownership and releases all of its MPI handles. Mixed Hall uses nonperiodic SBP operators in the normal direction. Periodic and mixed particle routes include four-node cubic splines with repeated or folded terms. [Distributed Fourier operators](DISTRIBUTED_FOURIER_OPERATORS.md)
- **Deliver:** Qualify owned, permuted and thin pencils, plus ranks with zero ownership in scoped runs; add nonperiodic, wider-shape and staggered support without a global gather in the hot path.
- **Close when:** Independent operator and moment oracles at real rank counts; null, DC and Nyquist checks; collective invalid-input rejection; bounded owned-plus-halo memory; full communicator and plan cleanup.

<a id="p09"></a>
### P09 — Accept actual-pencil solver lifecycles

CAP-003 · depends on: [P08](#p08) · owners: `ext/pencil_electrostatic.jl`, `ext/pencil_empic.jl`, `ext/pencil_hybrid.jl`, `test/mpi`

- **Now:** Production vacuum and charged pencil families restart on matching and changed layouts.
- **Deliver:** Numerical, collective, phase and persistence acceptance for every existing pencil family.
- **Close when:** Nonuniform multispecies charge, real seam migration and empty peers; serial observable comparisons; variable-step phase; asymmetric rejection and IO failure finish collectively without partial publication or hang.

<a id="p10"></a>
### P10 — Implement broader distributed families

CAP-003 · depends on: [P09](#p09), [P35](#p35) · owners: `ext/pencil_hybrid.jl`, `ext/pencil_particles.jl`, `ext/pencil_electrostatic.jl`, `ext/pencil_empic.jl`, `ext/pencil_collisional_pic.jl`

- **Now:** Pencil hybrid evolves scalar pressure, tensor and field-aligned conduction with optional harmonic saturation, Ohmic induction and ideal CGL with CIC, TSC or PCS. Seeded two-sided Coulomb scattering supports fixed or variable steps. Pencil ES and EMPIC route CIC, TSC or PCS forces; EMPIC supports relativistic motion, fixed charge-only populations and synchronous `n_sub` subcycles through checkpoint and repartition. The nonrelativistic [collisional wrapper](DISTRIBUTED_COLLISIONAL_EMPIC.md) composes both Coulomb splits with common fast substeps. Native open Hall owns front reservoirs, births and boundary fluxes. [Pencil hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md) · [Pencil ES](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md) · [Pencil EMPIC](DISTRIBUTED_EMPIC_IMPLEMENTATION.md)
- **Deliver:** Extend tensor closures, shapes, schedules, sources and mixed or open families from accepted serial physics.
- **Close when:** Charge, current and energy, real migration, rollback and full restart for each matrix row; unimplemented ownership cases rejected before collective work.

<a id="p11"></a>
### P11 — Implement repartition and cluster scaling

CAP-003 · depends on: [P09](#p09), [P10](#p10) · owners: `ext/pencil_checkpoint.jl`, `ext/pencil_particles.jl`, `src/parallel/pencil_decomposition.jl`

- **Now:** Vacuum, charged ES/EM and admitted hybrid checkpoints resume on changed layouts; collisional pencil repartition declares how stock RNG streams are redistributed. Bare vacuum Maxwell, ES, EMPIC and hybrid, plus seeded collisional ES, EMPIC and hybrid, transfer live state between layouts on the same ranks. Stock ES/EMPIC support exact same-layout RNG transfer and explicit changed-layout reseeding. The occupancy planner selects among FFT-compatible layouts before transfer.
- **Deliver:** Qualify load rebalancing, changed-layout RNG redistribution and multi-node scaling.
- **Close when:** IDs, weights, charge and streams neither lost nor duplicated; same-layout deterministic and changed-layout statistical contracts kept separate; strong and weak scaling, slowest rank, communication, imbalance and peak storage on named nodes.

<a id="p12"></a>
### P12 — Close actual GPU primitive contracts

CAP-004 · depends on: [P01](#p01) · owners: `ext/HybridPlasmaPICCUDAExt.jl`, `ext/HybridPlasmaPICMetalExt.jl`

- **Deliver:** Verify native lowering, precision and range, gather, deposit, push, wrap, reduction and failure contracts on each real device.
- **Close when:** Scalar indexing disabled; independent primitive and trajectory oracles including empty and block edges and alias failures; synchronized kernels, transfers, allocations and context restoration measured.

<a id="p13"></a>
### P13 — Accept and extend complete resident first solvers

CAP-004 · depends on: [P12](#p12) · owners: `src/models/cuda_hybrid.jl`, `ext/cuda_hybrid/`, `ext/cuda_electrostatic/`, `ext/metal_electrostatic/`

- **Now:** CUDA has D1 Float64 CIC or TSC isothermal hybrid, with variable leapfrog intervals, and electrostatic PIC. Metal has a D1 Float32 resident electrostatic solver with CIC or TSC and an optional seeded velocity bath. [CUDA hybrid](CUDA_HYBRID.md) · [CUDA electrostatics](CUDA_ELECTROSTATIC.md) · [Metal electrostatics](METAL_ELECTROSTATIC.md)
- **Deliver:** Qualify the initial periodic CUDA and Metal solvers. As required by the original P13, the [Cartesian CUDA implementation](CUDA_CARTESIAN_HYBRID.md) adds dimensions, precisions and shapes. Qualify those cases under P13 and their wider closure and source combinations under [P14](#p14).
- **Close when:** On real devices: repeated coupled steps, independent dispersion, constraints and work, late asynchronous rejection, changed-count continuation, and no per-step host solves or full copies.

<a id="p14"></a>
### P14 — Implement resident physics families

CAP-004 · depends on: [P13](#p13), [P35](#p35) · owners: `src/models/cuda_hybrid.jl`, `ext/cuda_hybrid/`, `ext/cuda_yee_em/`, `ext/metal_yee_em/`, `ext/metal_hybrid/`, `ext/HybridPlasmaPICMetalExt.jl`

- **Now:** The CUDA bath can act [before](CUDA_ELECTROSTATIC.md#bath-before-pair-creation) or [after pair creation](CUDA_ELECTROSTATIC.md#bath-after-pair-creation) for finite pair supply or photoionization in D1–3. The [Cartesian CUDA hybrid](CUDA_CARTESIAN_HYBRID.md) supports isothermal, [scaled polytropic](CUDA_CARTESIAN_HYBRID.md#scaled-polytropic-pressure), [algebraic CGL](CUDA_CARTESIAN_HYBRID.md#algebraic-cgl-pressure), adiabatic, [Ohmic electron heating](CUDA_CARTESIAN_HYBRID.md#ohmic-electron-heating) and conducting D1–3/3V including [constant and Spitzer harmonic caps](CUDA_CARTESIAN_HYBRID.md#harmonic-heat-flux), four particle shapes, Float32 and Float64, hyperresistivity and resistivity including charge-weighted ion mixtures. Periodic D1/3V Yee EM supports classical CIC, TSC and PCS particles in CUDA Float32 or Float64 and Metal Float32. Relativistic CUDA Yee particles and CUDA vacuum Maxwell use Float64. Metal vacuum Maxwell uses Float32. [CUDA adaptive Maxwell](CUDA_ADAPTIVE_MAXWELL.md), [slab gyrokinetics](CUDA_SLAB_GYROKINETIC.md) and [solid torus PIC](CUDA_TOROIDAL_SOLID_ELECTROSTATIC.md) cover the documented mesh and orbit models. [CUDA electrostatic PIC](CUDA_ELECTROSTATIC.md#cartesian-velocity-bath) accepts an endpoint velocity bath or [cell-local Coulomb scattering](CUDA_ELECTROSTATIC.md#cartesian-coulomb-scattering), including [a bath followed by scattering](CUDA_ELECTROSTATIC.md#bath-followed-by-coulomb-scattering) and [the reverse order](CUDA_ELECTROSTATIC.md#coulomb-scattering-followed-by-a-bath), on D1–3 grids at both precisions. The [D1 Float64 solver](CUDA_ELECTROSTATIC.md#relativistic-proper-velocity-stepping) also supports fixed-count relativistic collections with proper-velocity replay. [Implicit CUDA electrostatics](CUDA_IMPLICIT_ELECTROSTATIC.md) advances the D1 longitudinal Vlasov–Ampère system with matched TSC orbit current, residual gates and midpoint replay. [Charged CUDA PEC](CUDA_YEE_PEC_PARTICLES.md) admits one specular contact per fine step in D1/3V with classical or proper-momentum Boris. [Synchronized subcycles](CUDA_YEE_PEC_PARTICLES.md#synchronized-subcycles) admit both plate contacts within a published step. The cubic current integrates each chart piece with quadratic longitudinal and cubic transverse weights (schema 3). Both resident Yee PIC solvers also support synchronized subcycles and fine Maxwell replay (4–6). On CUDA, the optional relativistic Boris mover replays each particle kick and drift against the recorded fields (7–12). [Longitudinal current correction](CUDA_YEE_CURRENT_CORRECTION.md) retains mean face current and records correction work for both movers (13–24). Both D1 vacuum solvers support stationary PEC and graded conductive damping with exact device energy receipts. Both also accept prescribed current impulses in the PEC layer step. [CUDA](CUDA_ELECTROSTATIC.md) and [Metal](METAL_ELECTROSTATIC.md) electrostatics add finite pair injection or stationary neutral photoionization at synchronized Verlet endpoints. [Resident CUDA hybrid](CUDA_HYBRID.md) adds quadratic polytropic electron pressure and optional resistive and hyperresistive Ohm terms with frozen magnetic stability bounds. [Field-aligned CUDA transport](CUDA_HYBRID_THERMAL_TRANSPORT.md) couples live pressure to all magnetic stages with conservative face exchange and separate work. [CUDA CAM-CL](CUDA_CAMCL.md) retains both magnetic copies and the midpoint ion moments for restart. [CUDA CGL](CUDA_HYBRID_CGL.md) includes the three force components, pressure invariants and latest magnetic replay. Metal Float32 spectral hybrid has CIC or TSC, isothermal or quadratic polytropic pressure, variable intervals and optional resistive and hyper-resistive Ohm terms. [CUDA Yee EM](CUDA_YEE_ELECTROMAGNETIC.md) · [Metal Yee EM](METAL_YEE_ELECTROMAGNETIC.md) · [Metal vacuum Maxwell](METAL_MAXWELL_VACUUM.md) · [Metal hybrid](METAL_HYBRID.md)
- **Deliver:** Port each required serial family, closure and source to resident storage where valid.
- **Close when:** Each advertised device row passes numerical, scientific, failure, restart and resource gates with declared atomic-order tolerance; host replay or import-only success does not count.

<a id="p15"></a>
### P15 — Implement and accept multi-GPU

CAP-004 · depends on: [P11](#p11), [P14](#p14) · owners: `src/parallel/pencil_decomposition.jl`, `ext/HybridPlasmaPICPencilFFTSExt.jl`, `ext/cuda_mpi_electrostatic/`, `ext/HybridPlasmaPICCUDAExt.jl`

- **Now:** MPI/CUDA D1/3V electrostatic PIC owns Float32 or Float64 slabs and particles on one device per rank, with CIC or TSC, direct or neighbor migration, changed-rank restore and collective occupancy rebalancing (`cuda_mpi_electrostatic_rebalance!`). Each device counts its owned markers and sends a histogram to rank zero. An accepted layout triggers the full remap. An optional resident OU source binds Philox to globally unique marker IDs, with signed work and rank-portable restart. Finite pair injection and neutral photoionization route birth ordinals to slab owners and replay the latest batch on restore. [MPI/CUDA electrostatics](CUDA_MPI_ELECTROSTATIC.md)
- **Deliver:** Qualify owned arrays, accounted host-staged migration, device stream ordering, ID-keyed RNG and repartition on multiple GPUs and nodes.
- **Close when:** Real multiple devices and nodes; unequal occupancy, arbitrary migration, late failure and restart; matched-error scaling, memory and transfer evidence.

<a id="p16"></a>
### P16 — Close implicit solver audit and common numerical owner

CAP-005 · depends on: [P01](#p01) · owners: `src/integrators/implicit_pic_nonlinear.jl`, `src/utils/krylov_solvers.jl`, `src/initial_conditions/shock_cn.jl`, `src/integrators/timestep_bounds.jl`

- **Now:** A common bounded residual, finite-difference Jacobian and GMRES owner for implicit hybrid, spectral EMPIC and Yee EMPIC, with family-specific timestep advice; the 3D shock Crank–Nicolson solve reuses cached transverse FFT plans. [Shock CN](SHOCK_CN.md)
- **Deliver:** Qualify residual scaling, Jacobian-vector products, GMRES and budgets; optimize measured repeated FFT and Krylov work.
- **Close when:** Independently assembled equations and amplification; fresh final residuals; budget, domain and backtracking failures; no hidden explicit, smaller-step or direct fallback; matched-accuracy full-call cost.

<a id="p17"></a>
### P17 — Accept and extend coupled implicit hybrid

CAP-005 · depends on: [P16](#p16) · owners: `src/integrators/implicit_hybrid.jl`, `src/electrons/energy_equation.jl`, `src/io/implicit_hybrid_checkpoint.jl`

- **Now:** CIC, TSC or PCS at every orbit midpoint and endpoint. Joint isothermal and evolving-pressure solve with optional Ohmic induction, isotropic or field-aligned midpoint diffusion, optional harmonic limiting with constant or Spitzer transport, and power-of-two orbit-averaged ion subcycles (`subcycles=N`). Frozen-field Boris-chain preconditioning can run alone or with the Fourier field blocks. Evolving pressure accepts a constant or scheduled heating dose (+42), a spatial power profile (+42 more), and a finite shared energy budget (+84). Ideal CGL solves both pressure components with the orbits and field, checks trace energy and reconstructs the endpoint fields on restart (211). [Implicit hybrid](IMPLICIT_HYBRID.md)
- **Deliver:** Qualify the particle and Fourier preconditioner blocks and midpoint heat, then extend coupled physics and backend ownership.
- **Close when:** Independent nonlinear equations, residuals, positivity and zero-pressure limits; order, dispersion and tolerance sweeps; late rollback; fresh, stale and legacy continuation; time-to-error cost.

<a id="p18"></a>
### P18 — Accept and extend coupled implicit EM

CAP-005 · depends on: [P16](#p16), [P04](#p04) · owners: `src/integrators/implicit_em.jl`, `src/integrators/implicit_yee_em.jl`, `src/io/implicit_em_checkpoint.jl`

- **Now:** Implicit spectral EMPIC on odd grids accepts charge-only populations. [3D CPU pencils](DISTRIBUTED_IMPLICIT_EM.md) distribute the field solve and marker orbits, including common substeps with migration between solves. The [single-device spectral solver](CUDA_IMPLICIT_EM.md) couples periodic D1–3 particles and fields in Float32 and Float64, including [common substeps](CUDA_IMPLICIT_EM.md#common-particle-and-field-substeps) at fixed or prescribed intervals. A separate [CUDA D1 Yee solver](CUDA_IMPLICIT_YEE_EM.md) supports fixed and variable intervals with [multiple signed turns](CUDA_IMPLICIT_YEE_EM.md#multiple-periodic-turns) on periodic device arrays and [proper velocity](CUDA_IMPLICIT_YEE_EM.md#proper-velocity) under all three path policies. [Resident implicit PEC](CUDA_YEE_PEC_PARTICLES.md#implicit-midpoint) couples specular trajectories, current and Maxwell on one GPU in both kinematic regimes with fixed or [prescribed intervals](CUDA_YEE_PEC_PARTICLES.md#prescribed-intervals). Compatible periodic D1–3 Yee maps support signed windings, optional proper momentum, fixed charge backgrounds, cell-tiled periods, independent wide-cloud widths per axis, and optional right preconditioning by the prefix-conditioned vacuum Maxwell block. D1–3 accept unequal dyadic orbit counts in a common field solve, including relativistic kinematics and restart replay. A 1D PEC cavity supports event-free nonrelativistic or proper-momentum orbits, with all-node continuity, interior Gauss and induced plate charge. Lossless specular reflection folds both velocity and proper-momentum paths inside the nonlinear solve, with a contact budget, wall impulse and complete latest-interval replay (PEC 5–8). D1 nonuniform PEC uses actual nodal and dual measures throughout the coupled solve and accepts specular reflection and subcycles, with optional per-tile CPU trajectory reductions and a distinct replay family. [Implicit Yee](IMPLICIT_YEE_EM.md)
- **Deliver:** Accept the current source, current, field and work equations; extend spacing, boundaries, relativistic schedules and backends.
- **Close when:** Independent coupled solves; continuity, Gauss and work defects; multi-cell and seam controls; order separated from mesh and particle error; exact phase restart and late failure.

<a id="p19"></a>
### P19 — Accept coupled shear and toroidal annulus

CAP-006A · depends on: [P01](#p01) · owners: `src/models/sheared_periodic_hybrid_pic.jl`, `src/models/toroidal_annulus_hybrid_pic.jl`, `src/fields/toroidal_annulus_hybrid_operators.jl`

- **Now:** Coupled periodic shear and toroidal-annulus maps. [Sheared periodic](SHEARED_PERIODIC_HYBRID.md) · [Annulus](TOROIDAL_ANNULUS_HYBRID.md)
- **Deliver:** Qualify coordinates, metric, source work and all-stage ion and field evolution before broader geometry.
- **Close when:** Weighted adjoints, mapped uniform fields, manufactured geometry and coupled wave refinements; face flux, SAT and work; positivity, late rollback and full restart; physical boundary behavior measured beyond ledgers.

<a id="p20"></a>
### P20 — Implement full curvilinear/toroidal scope

CAP-006A · depends on: [P19](#p19), [P05](#p05) · owners: `src/meshes/toroidal_annulus_mesh.jl`, `src/coupling/toroidal_annulus_hybrid_coupling.jl`, `src/initial_conditions/toroidal_annulus_hybrid.jl`

- **Now:** [ToroidalGrid](TOROIDAL_GRID_HYBRID.md) now has a serial 3D cold ion and field solver with Float32 and Float64, edge potentials, axis regularity, a spatial work identity and restart. A paired PEC transfer improves the wall current with mixed changes to induction error. Elongated, displaced and triangular annular shells, full reciprocal metric and exact material wall contacts, specular, restitution and diffuse thermal walls, finite pressure SAT baths, tabulated and G-EQDSK magnetic seeds, a canonical-Maxwellian ion load (`load_toroidal_annulus_canonical!`) and Raycon heating. Solid toroidal electrostatic PIC supports rejection, stationary elastic reflection, passive normal and tangential restitution and diffuse thermal re-emission with exact carried axial angular momentum, per-facet impulse, heat and angular impulse. Grounded collectors preserve live marker provenance and replay thermal releases, terminal absorption and weak P1 charge balance for each step's surviving and removed markers. [Rotating thermal equilibria](TOROIDAL_SOLID_POISSON.md#rotating-thermal-equilibrium) use a damped multispecies Poisson–Boltzmann solve and 27-point velocity quadrature. [Imported solid meridians](TOROIDAL_SOLID_POISSON.md) accept conforming convex triangular disks with an explicit magnetic-axis vertex, including collinear wall subdivisions. `ToroidalSolidHall` advances axisymmetric electron MHD on both meshes with prescribed density, conducting traces, optional resistivity and latest-stage replay. Prescribed toroidal rotation and electron pressure have separate integrated field work on both mesh types (Hall 2). `ToroidalSolidHybridPIC` couples live ions through the relative current and ion-density-dependent Hall load with cold massless electrons (hybrid 1). [Annulus](TOROIDAL_ANNULUS_HYBRID.md)
- **Deliver:** Qualify the solid-axis P1 Poisson, conservative particle operators and grounded particle mover. Qualify thermal re-emission and solid-axis collection. Qualify imported convex meridians. Qualify fixed- and moving-ion Hall evolution, finite-temperature and flow equilibria, [resident CUDA solid electrostatics](CUDA_TOROIDAL_SOLID_ELECTROSTATIC.md) and [MPI sector ownership](DISTRIBUTED_TOROIDAL_SOLID_ELECTROSTATIC.md) with rejecting or stationary elastic walls. [Solid torus Poisson](TOROIDAL_SOLID_POISSON.md)
- **Close when:** Axis, orbit and metric refinement; force balance and symmetry-appropriate invariants; coupled evolution and full persistence; an independent geometry reference and matched-error resources.

<a id="p21"></a>
### P21 — Accept self-consistent full-f slab gyrokinetics

CAP-006B · depends on: [P01](#p01) · owners: `src/models/slab_gyrokinetic_pic.jl`, `src/io/slab_gyrokinetic_checkpoint.jl`

- **Now:** Full-f slab with ring-TSC, full-k polarization and modified adiabatic electrons. [Slab gyrokinetics](SLAB_GYROKINETIC.md)
- **Deliver:** Acceptance through nonuniform collective RK evolution.
- **Close when:** Independent mode, FLR and electron-field residuals; nonzero truncation order; separate time, mesh, marker, velocity and ring refinement; number, momentum and energy; late solve failure and restart.

<a id="p22"></a>
### P22 — Implement broader gyrokinetic physics and composition

CAP-006B · depends on: [P21](#p21), [P20](#p20), [P35](#p35) · owners: `src/models/gyrokinetics.jl`, `src/models/slab_gyrokinetic_pic.jl`, `src/models/slab_gyrokinetic_em.jl`, `src/io/slab_gyrokinetic_checkpoint.jl`, `src/particles/collisions.jl`

- **Now:** Kinetic electrons with finite vacuum permittivity, planar and full-vector guide fields, pitch diffusion, a reduced electromagnetic slab, pair collisions including mirror laws (`pair_collision_law=:mirror_thermal`), and Maxwellian FLR polarization in uniform electrostatic slabs. Adiabatic electrons admit signed gyrocentre populations with positive net charge. Unequal-ring parallel exchange is implemented within populations, across a selected pair, or across ordered disjoint population channels in the periodic reduced EM slab, with Ampère and reverse-bit admission, separate work receipts and endpoint replay. Collisionless kinetic electrostatics includes an x–z sheared guide with paired local polarization and finite-ring derivatives (26). Uniform kinetic electrostatics admits a full-f Maxwellian weight bath with exact number and signed transfer replay (27). The electromagnetic free-energy diagnostic adds cellwise Maxwellian-relative entropy to field energy, separating both zero-Larmor perpendicular collision halves from mover work (28). Finite-ring budgets reconcile parallel and magnetic work separately for fixed and coupled exchanges, with RK4 and pair replay (34). [Toroidal guiding centres](TOROIDAL_GUIDING_CENTRE.md) advance RK4 orbits in a prescribed circular equilibrium, enclose numerical mirror turns and record same-direction bounce periods (schema 1). [CUDA slab gyrokinetics](CUDA_SLAB_GYROKINETIC.md) supports exactly neutral kinetic populations and physical rings with full-k electrostatic polarization, RK4 and latest-step replay. [Adaptive slab gyrokinetics](ADAPTIVE_SLAB_GYROKINETIC.md) couples finite rings to periodic Q1 fields with signed transfer work and latest-remesh replay. The toroidal guide is prescribed. Runtime qualification remains open. [Slab gyrokinetics](SLAB_GYROKINETIC.md)
- **Deliver:** Geometry, mirror and bounce physics; an evolving-weight model; gyrokinetic collision Jacobian and invariants; kinetic-electron EM and free energy; valid source, backend and AMR compositions.
- **Close when:** Independent mirror and bounce cases and matched Cyclone-class benchmarks; FLR and free energy; full restart and transport uncertainty. Slab results do not accept absent geometry.

<a id="p23"></a>
### P23 — Accept adaptive ES and implement remaining boundaries

CAP-006C · depends on: [P01](#p01) · owners: `src/meshes/cartesian_amr_hierarchy.jl`, `src/fields/cartesian_composite_poisson.jl`, `src/models/adaptive_composite_electrostatic.jl`

- **Now:** Static and dynamic composite electrostatic PIC with periodic, conducting and Neumann axes, fixed and programmed electrode voltages, dielectric regions and profile changes across regrids; periodic boxes accept a prescribed uniform harmonic field. Patch ghosts map to exact overlaps of physical leaves and provide composite field averages. [Adaptive electrostatics](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md) · [Periodic adaptive ES](PERIODIC_ADAPTIVE_COMPOSITE_ELECTROSTATIC.md)
- **Deliver:** Qualify the serial hierarchy, ghosts, cloud, Q1, KDK, electrodes, sources and regrid history. Distributed halo exchange and adaptive EM/hybrid coupling are tracked in [P24](#p24).
- **Close when:** Independent constraints, quadrature, manufactured fields and gauge residuals; interface and self-force work; separate time and space refinement; repeated regrid continuation and late failure.

<a id="p24"></a>
### P24 — Implement adaptive hybrid/EM, subcycling and backends

CAP-006C · depends on: [P23](#p23), [P17](#p17), [P18](#p18), [P35](#p35) · owners: `src/meshes/adaptive_yee_topology.jl`, `src/fields/adaptive_yee_transfer.jl`, `src/fields/adaptive_yee_hodge.jl`, `src/models/adaptive_maxwell_sourced.jl`, `src/coupling/adaptive_yee_current.jl`, `src/fields/adaptive_yee_hybrid_step.jl`, `src/models/adaptive_yee_hybrid_pic.jl`, `src/io/adaptive_yee_hybrid_checkpoint.jl`, `src/models/adaptive_composite_electrostatic.jl`, `src/meshes/cartesian_composite_adaptation.jl`

- **Now:** Adaptive Yee with global substeps for sourced and coupled EMPIC, energy-selected regrids for sourced Maxwell, and a persistent Hall and ion model with an electron energy reservoir (Spitzer, tensor and field-aligned diffusion, external heating) whose diffusion can subcycle per leaf level (`electron_diffusion_substeps`). The Hall/ion model evolves γ=2 electron pressure with conservative tracer remesh, scheduled external heating, Ohmic heat and bounded nodal temperature conduction. Adaptive Maxwell has a symmetric dyadic time split with per-level magnetic Hodge forces, common finest-clock Faraday drifts and exact macro-step Gauss balances. An optional prescribed current adds charge continuity, separate signed work and latest-step replay. Multirate regrids preserve the cumulative clock and replay the latest transfer for vacuum (3) and prescribed charge (4). Sourced regrids also replay the last pre-transfer current and retain signed work. Shared-memory Maxwell owners partition Hodge assembly, charge, current and field updates. `repartition_maxwell!` changes the layout at synchronization and regrids transfer custom costs by leaf overlap (9–12). Adaptive EMPIC uses self-consistent finest-interval Whitney currents with the level-dependent field kicks and replays the complete latest macro for event-free (20) and specular or passive restitution paths (21) with signed wall work and impulse. Diffuse thermal and mixed walls (22) and prescribed sheath contacts (24) bind fine-step draw addresses. Synchronized EMPIC multirate regrids redeposit live markers and replay the latest transfer chain, the preceding physical macro and the latest active macro (25). Periodic Hall supports local dyadic ion intervals with `ion_substeps`, including finer-leaf retries and macro current and work checks. Pressure, Ohmic heating, external heat and diffusion can use the same macro interval (+128 to the closure schema). [Pending Maxwell subcycles](ADAPTIVE_MAXWELL_VACUUM.md#restart-between-finest-intervals) retain the exact stage fields, source phase, and dyadic cursor across restart (+16). [CUDA adaptive Maxwell](CUDA_ADAPTIVE_MAXWELL.md) uses resident per-level sparse kicks and a restricted electric solve, with host-assisted regrids at synchronized boundaries. Physical conductivity convergence and multirate interface transmission remain unqualified. [Multirate vacuum](ADAPTIVE_MAXWELL_VACUUM.md#level-dependent-time-stepping) [Sourced regridding](ADAPTIVE_MAXWELL_SOURCED.md) · [Adaptive EMPIC](ADAPTIVE_YEE_EMPIC.md) · [Persistent hybrid PIC](ADAPTIVE_YEE_HYBRID_PIC.md)
- **Deliver:** Compatible coarse-fine currents, reflux and work; local time interpolation and pending subcycles; partition, rebalancing and device hierarchy.
- **Close when:** Coarse-fine identities; uniform-fine reference and transmission; real subcycle and regrid histories; full restart; hardware and whole-step cost against an equal-error uniform fine mesh.

<a id="p25"></a>
### P25 — Complete pinned references and production wave matrix

CAP-007 · depends on: [P01](#p01) · owners: `validation/mode_history.jl`, `validation/27_nhds_dispersion_comparison/run.jl`, `validation/34_production_parallel_dispersion/run.jl`, `validation/35_production_oblique_hall/run.jl`

- **Now:** Complete. Cases 34 to 39 measure parallel, oblique, electrostatic and electromagnetic waves, and the [gates](../validation/README.md#gates-of-the-wave-cases) are recorded.
- **Deliver:** Pinned external references; kinetic, thermal, mass-ratio, ES and EM damping regimes with correct branch, normalization and uncertainty.
- **Close when:** Theory never supplies a fitted frequency or rate; frozen windows, cadence and seeds; alias diagnostics; independent references; refinement and held-out observables.

<a id="p26"></a>
### P26 — Complete nonlinear profiles and datasets

CAP-007 · depends on: [P25](#p25), [P32](#p32) · owners: `validation/28_hybridvpic_perp_shock/run.jl`, `validation/21_published_preisser2020_summary/run.jl`

- **Now:** Case 28 solves the same equations in this package and in Hybrid-VPIC and compares mean profiles in the frame of the front. [Published profiles](../validation/42_preisser2020_oblique_shock/README.md#results) and [mesh sensitivity](../validation/46_oblique_shock_mesh/README.md#results) still disagree in the oblique shock. [Case 28](../validation/28_hybridvpic_perp_shock/README.md)
- **Deliver:** Licensed, checksummed data and pinned code builds; full density, field, velocity and pressure comparisons in the shock frame.
- **Close when:** Matched equations, geometry, units and boundaries; hashes, alignment, uncertainty and convergence. Missing data stays open and is never replaced by fabricated traces.

<a id="p27"></a>
### P27 — Complete independent cross-family physics validation

CAP-007 · depends on: [P04](#p04), [P09](#p09), [P19](#p19), [P21](#p21), [P23](#p23), [P35](#p35) · owners: `validation/`, `src/verification/instability_sweep.jl`, `validation/32_magnetic_reconnection/run.jl`

- **Deliver:** Validate bounded EM, collisions, gyrokinetics, geometry, AMR and reconnection against independent models; make case labels match the actual resistivity, inertia and sources.
- **Close when:** Converged held-out observables and conservation, Ohm and flux budgets with uncertainty; parameter scans that distinguish models. A label or closing ledger does not establish a mechanism.

<a id="p28"></a>
### P28 — Establish comparative error-matched effectiveness

CAP-007 · depends on: [P25](#p25), [P26](#p26), [P27](#p27), [P02](#p02) · owners: `validation/error_matched_campaign.py`, `validation/34_production_parallel_dispersion/campaign_trial.jl`

- **Now:** A campaign scorer binds hashed problems, hardware, builds and references and scores raw observations against held-out values and fixed budgets. [Two cold-wave campaigns](../validation/ERROR_MATCHED_CAMPAIGN.md#serial-cold-waves) include eligible and rejected configurations, startup, evolution and peak memory for both serial solvers.
- **Deliver:** Frozen problems, versions, named hardware and budgets; fair serial, rank and device comparisons, including failed cases.
- **Close when:** Time-to-solution, setup and steady cost, memory, communication and scaling at matched error. Any superiority claim is limited to the measured regimes and machines.

<a id="p29"></a>
### P29 — Accept arbitrary-species schedules and IO

CAP-008 · depends on: [P01](#p01) · owners: `src/models/empic_collection.jl`, `src/models/full_pic.jl`, `src/io/empic_collection_checkpoint.jl`

- **Now:** Ordinary, dividing and persistent EMPIC collections. [Periodic electrostatics](ELECTROSTATIC_SPECIES_IMPLEMENTATION.md) also supports NGP, CIC, TSC and PCS in scalar, collection, collisional and ionizing models. [EMPIC species](EMPIC_SPECIES_IMPLEMENTATION.md)
- **Deliver:** Accept fixed, mobile and tracer rows, original q/m, all half and full phases, pending deadlines, and current, work and controller histories.
- **Close when:** Independent corrected currents and subinterval continuity; species permutations; variable macro calls; late whole-macro undo; stale, aliased and corrupt continuation.

<a id="p30"></a>
### P30 — Review/adopt coupled error controller; close remaining domains

CAP-008 · depends on: [P29](#p29) · owners: `src/models/empic_collection.jl`, `src/models/full_pic.jl`, `src/models/empic_coupled_error_control.jl`, `src/models/empic_ngp_persistent.jl`, `src/io/empic_collection_checkpoint.jl`, `src/io/empic_ngp_persistent_checkpoint.jl`

- **Now:** The projected Euler–Heun controller supports CIC, TSC and PCS with replay, restart and population-specific particle tolerances; `empic_error_effectivity` observes temporal true error and effectivity from detached runs for one interval or an entire call. [Five measured grids and shapes](EMPIC_COUPLED_ERROR_CONTROL.md#cost-of-coupled-steps) reproduced the earlier endpoints. A synchronous planar NGP model handles certified crossing groups. The dividing planner minimizes a supplied work model under field and population ceilings, including the carried half levels and projected clock. [Schedule planning](EMPIC_SPECIES_IMPLEMENTATION.md#choosing-a-dividing-schedule) · [Coupled error control](EMPIC_COUPLED_ERROR_CONTROL.md)
- **Deliver:** Qualify CIC, TSC and PCS full-time pairs, NGP jump rules and the multirate cost policy.
- **Close when:** Branch charges actually differ; independent force, current, Maxwell, clock and work; knot, seam and budget controls; fresh-process replay; order, effectivity and tolerance sweeps; complete-operation resources.

<a id="p31"></a>
### P31 — Implement schedule/source/boundary/backend intersections

CAP-008 · depends on: [P30](#p30), [P35](#p35), [P05](#p05), [P09](#p09), [P14](#p14) · owners: `src/models/empic_collection.jl`, `src/integrators/collisional_empic.jl`, `src/integrators/collisional_electrostatic.jl`

- **Now:** Periodic EMPIC applies Coulomb scattering under synchronous, dividing and persistent schedules and at the full-time controller boundary; the integer-endpoint policy admits fixed charge sources. Reduced radiation accepts variable macro intervals and stationary charge sources. [Implicit Yee](IMPLICIT_YEE_EM.md) supports nonrelativistic and proper-momentum D1–3 orbit subcycles with fixed charge backgrounds. [Native pencil EMPIC](DISTRIBUTED_EMPIC_IMPLEMENTATION.md) migrates rows on each fast interval and publishes one macro endpoint. Its [Coulomb wrapper](DISTRIBUTED_COLLISIONAL_EMPIC.md) binds the carried fast lag, exact represented macro tiling and signed kinetic ledger through restart. [CUDA](CUDA_YEE_ELECTROMAGNETIC.md#fixed-synchronized-subcycles) and [Metal](METAL_YEE_ELECTROMAGNETIC.md#fixed-synchronized-subcycles) Yee EM publish one macro endpoint after a fixed number of coupled fine steps with fine-stage work and continuity diagnostics. [Material Yee PIC](MATERIAL_YEE_PIC.md) advances scheduled walls with MPI particle ownership, replicated fields and the serial replay format. [Cell-local collisions](MATERIAL_YEE_PIC.md#endpoint-coulomb-scattering) act after each closing kick on serial or migrated live rows (schema 2). [Paired EMPIC](PAIRED_EMPIC.md) grows two populations at accepted macro endpoints with the previous fast-half phase. [Collisional EMPIC](COLLISIONAL_EMPIC.md) · [Radiation](RADIATING_EMPIC.md)
- **Deliver:** Each supported phase, current, source, impulse and work transaction across collisions, relativity, boundaries, nonmobile rows, partition and residency.
- **Close when:** Noncommuting coupled controls and order; continuity and work across events; no partial macro or RNG commit; full pending state and rank or device restart. Removing a guard never passes.

<a id="p32"></a>
### P32 — Qualify current full-Hall open shock family

CAP-009 · depends on: [P01](#p01) · owners: `src/models/open_hall_hybrid.jl`, `src/fields/mixed_shock_operators.jl`, `src/diagnostics/open_hall_energy.jl`

- **Now:** D2/3 mixed Hall coupling with SBP face operators, a projected Hall rate and live reservoir particles. The [planar ensemble](../validation/45_open_hall_shock_plane/README.md#results) passed all 69 checks. The [axial comparison](../validation/41_open_hall_shock/README.md#results) still exceeds three profile limits. [Open Hall](OPEN_HALL_HYBRID.md)
- **Deliver:** A physically qualified numerical-boundary regime for the mixed SBP/SAT particle-field-reservoir model.
- **Close when:** Transpose and face-work checks; manufactured induction and divergence; whistler and upstream controls; SAT and reflection sweeps; mesh, time, particle and birth refinement; full restart. Finite projection is not boundary stability.

<a id="p33"></a>
### P33 — Implement open pressure/transport/inertia and material models

CAP-009 · depends on: [P32](#p32), [P40](#p40), [P41](#p41) · owners: `src/models/open_hall_hybrid.jl`, `src/boundaries/open_hall_reservoir.jl`, `src/io/open_hall_checkpoint.jl`

- **Now:** Evolving scalar pressure with scalar, diagonal or capped Spitzer field-aligned conduction, a saturated heat limit, and fixed, relaxing, finite-capacity or prescribed face heat. A volumetric thermostat adds signed heat exchange. A positive donor map advances mixed warm/cold pressure. The serial singleton-transverse Hall model couples this update to the field controller and ion push with accepted-stage work and restart replay. Its optional scalar heat diffusion shares the nonnegative donor row and tracks oriented transfer across interior faces. Finite Robin baths use the same positive stages and record reciprocal heat without dividing by the plasma temperature. Serial and native MPI share absorbing, specular and fractional ion wall laws. Each fractional contact updates the represented weight and records the loss separately from the reflected impulse. Resolved transverse cold fronts now pair the face-flow pressure gradient and induction in SSPRK(4,3) with accepted-work replay. Insulated scalar diffusion uses the same joint positivity bound and stores both heat directions per face. The optional hot-donor cap uses each face area and the current stage temperature. A positive axial and diagonal stencil handles the stage-aligned Spitzer tensor when its mesh-scaled diagonal dominates. One optional saturation budget covers all outgoing axial and diagonal links per donor. Each resolved x face can connect to one finite Robin reservoir in those same stages. Replay checks both gross heat directions and the closing reservoir energy. [Axial current inertia](OPEN_HALL_HYBRID.md#axial-electron-current-inertia) solves the isothermal SBP interior with ideal electric traces, the magnetic penalty and zero Bx, and replays signed field and boundary work. Serial and native [thin ion sheaths](OPEN_HALL_HYBRID.md#prescribed-thin-ion-sheath) track turning, material arrival energy and signed work for complete and fractional exits. [Ohmic induction](OPEN_HALL_HYBRID.md#axial-ohmic-induction) removes interior Joule work into an isothermal reservoir, with a separate ion force and accepted-step replay. [Mixed resistive induction](OPEN_HALL_HYBRID.md#mixed-ohmic-induction) also supports oblique fields and polytropic pressure without current inertia. `donor_entropy=true` replays the accepted thermal stages and resolves warm production and the exact pole from heat entering a zero-temperature receiver. The scope excludes advective entropy and finite-step mixing. [Evolving pressure](OPEN_HALL_EVOLVING_PRESSURE.md)
- **Deliver:** Transversely varying cold fronts, tensor or saturated cold-safe heat transport, inertia, material and sheath laws, and complete external work.
- **Close when:** Independent thermal, charge, momentum and energy fluxes; inlet, outlet and newborn phase; positivity without clipping; reflection and profile refinement; full continuation and late failure.

<a id="p34"></a>
### P34 — Compose full-Hall shocks with distributed/device ownership

CAP-009 · depends on: [P33](#p33), [P10](#p10), [P14](#p14) · owners: `src/models/open_hall_hybrid.jl`, `src/boundaries/open_hall_reservoir.jl`, `ext/pencil_mixed_hall.jl`, `ext/pencil_hybrid.jl`

- **Now:** Native D2/3 pencils run projected Hall RK4 with isothermal or evolving pressure, live Boris ions, independent absorbing, specular, fractional or sheathed ion faces, metered births, finite Robin baths, a volumetric thermostat and a step-doubling field controller, with same- or changed-layout restart. [CUDA axial Open Hall](CUDA_AXIAL_OPEN_HALL.md) adds single-GPU isothermal induction with upwind magnetic SAT, reflecting CIC ions and latest-step field, orbit and work replay. Finite cold sources grow resident populations at the endpoint and replay births under exact per-face stock and batch limits (2). Either CUDA ion face can absorb. Stable compaction precedes injection, and restart replays the full latest opening population, exits and survivors (3/4). Schemas 5–8 add a constant signed guide field, a weak SBP Hall derivative and prescribed tangential Hall electric traces with separate work. [Distributed mixed Hall](DISTRIBUTED_MIXED_HALL_OPERATORS.md) · [Live ions](DISTRIBUTED_MIXED_HALL_PIC.md)
- **Deliver:** Reservoirs, growth, IDs, mixed operators and closures with real ownership and residency.
- **Close when:** Rank and device injection and migration; flux and profile equivalence; collective late failure; full restart and scaling at matched shock accuracy.

<a id="p35"></a>
### P35 — Accept existing composed sources, thermal and CGL

CAP-010/011 · depends on: [P01](#p01), [P02](#p02) · owners: `src/integrators/collisional_hybrid.jl`, `src/electrons/thermal_exchange.jl`, `src/io/collisional_checkpoint.jl`

- **Now:** Serial and pencil collisional wrappers, NGP/CIC/TSC/PCS thermal exchange and ideal CGL. [Collisional hybrid](COLLISIONAL_HYBRID.md) · [Collisional CGL](COLLISIONAL_CGL.md)
- **Deliver:** Accept each source and transport family at the integrated head, keeping existing checkpoint schemas and coefficient policies.
- **Close when:** Independent relaxation, rate and force; energy, momentum and entropy; sparse, cold and mixed-precision limits; exact zero-source reduction; late RNG undo and full continuation.

<a id="p36"></a>
### P36 — Implement reaction growth, namespaces and advanced source state

CAP-010 · depends on: [P35](#p35), [P29](#p29) · owners: `src/particles/collisions.jl`, `src/integrators/ionizing_electrostatic.jl`, `src/io/ionizing_electrostatic_checkpoint.jl`

- **Now:** Periodic electrostatic ionization with pair growth, tabulated cross sections, elastic baths, recombination, neutral products, finite-mass recoil and an evolving Maxwellian bath with optional constant or time-profiled feed and homogeneous residence exhaust. In D1–3, a prescribed cold inventory depletes by physical cell with signed target work and latest-batch replay. A common velocity can transport stock by exact periodic cell overlap before local supply, reaction and residence exhaust. The latest remap is replayed on restart. Independent finite Maxwellian cells sample post-drift targets and reject withdrawals that leave an unrealizable distribution. Optional periodic transport remaps moments by packet overlap and closes each destination as a Maxwellian before reaction. [Paired EMPIC](PAIRED_EMPIC.md) injects colocated pairs from a finite external supply with shared or separate monotone ID sequences, signed charge deposition and latest-batch replay. [Case 49](../validation/49_reaction_statistics/README.md) tests independent reaction statistics. [Ionizing electrostatics](IONIZING_ELECTROSTATIC.md)
- **Deliver:** Neutral reservoirs, newborn phase and current, growth and monotonic global and per-species IDs with full source clocks and RNG.
- **Close when:** Independent threshold, rate, recoil, charge and energy statistics; unique IDs after deletion, growth, migration and restart; exhaustion before partial commit.

<a id="p37"></a>
### P37 — Implement variable/higher-order source evolution

CAP-010 · depends on: [P35](#p35), [P36](#p36), [P17](#p17) · owners: `src/integrators/collisional_empic.jl`, `src/integrators/collisional_hybrid.jl`, `src/integrators/extrapolated_leapfrog.jl`, `src/io/collisional_empic_checkpoint.jl`, `src/io/collisional_checkpoint.jl`

- **Now:** Variable-interval Coulomb–Verlet–Coulomb stepping in serial and seeded native collisional ES, half collisions around the EMPIC field map with integer-endpoint or full-time control, [seeded native EMPIC](DISTRIBUTED_COLLISIONAL_EMPIC.md#two-sided-integer-time-collisions) with synchronized and carried receipts at both endpoints and optional charge-only rows with disabled incident channels, and staggered and two-sided synchronized Coulomb splits in the serial and [native MPI hybrid](DISTRIBUTED_COLLISIONAL_HYBRID.md#two-sided-synchronized-split). [Collisional ES](COLLISIONAL_ELECTROSTATIC.md) · [Collisional EMPIC](COLLISIONAL_EMPIC.md) · [Collisional hybrid](COLLISIONAL_HYBRID.md)
- **Deliver:** Stronger split and variable-step phases with accepted and rejected draws and full field, current and pressure refresh.
- **Close when:** Weak and statistical order from noncommuting source-field refinement; rejected-step retry; uninterrupted and restarted histories agree. A symmetric name is not an order proof.

<a id="p38"></a>
### P38 — Implement accounted RF/ray/radiation/external sources

CAP-010 · depends on: [P36](#p36), [P35](#p35) · owners: `src/fields/antenna.jl`, `src/raycon/`, `src/particles/radiation_reaction.jl`, `src/integrators/radiating_empic.jl`, `src/io/radiating_empic_checkpoint.jl`

- **Now:** Serial and pencil hybrid antennas with finite reciprocal energy reservoirs; reduced radiation drag in EMPIC with fixed charge-only rows under both carried and full-time policies, optional finite-capacity absorption with cooling and detached observers on completed states (schemas 7–12); Raycon annulus heating with scheduled power, optional finite launch energy and calibrated opening electron-profile feedback; calibrated direct ion heating with endpoint kicks and pending energy, including one shared launch for multiple ion receivers retraced from accepted ion and electron profiles; independent heater schedules in adaptive Yee. [Antenna](ANTENNA_HYBRID.md) · [Pencil antenna](DISTRIBUTED_HYBRID_ANTENNA.md) · [Radiation](RADIATING_EMPIC.md) · [Raycon heating](RAYCON_ANNULUS_HEATING.md)
- **Deliver:** Check the receiving reservoirs, source clocks, current, force and external work. Keep observers outside candidate evaluation and expose only completed transfers.
- **Close when:** Analytic power, impulse and charge transfer; zero-source reduction; combined energy and full source and RNG restart; rejected callbacks leave no partial external effect.

<a id="p39"></a>
### P39 — Implement complete rank/device sources and RNG growth

CAP-010/011 · depends on: [P03](#p03), [P10](#p10), [P14](#p14), [P36](#p36), [P37](#p37), [P38](#p38) · owners: `ext/pencil_collisional_pic.jl`, `ext/cuda_hybrid/`, `src/particles/collisions.jl`

- **Now:** Native pencil hybrid closures share the global-cell collision scheduler and checkpoint the completed source epoch; native collisional ES, EM and hybrid can select a keyed Philox stream whose counter primitive is available to device kernels. CUDA and Metal electrostatics use that primitive for resident velocity baths with signed transfers. Metal and CUDA independently key self, matched and occupancy-reused cross-species Coulomb scattering. [CUDA](CUDA_ELECTROSTATIC.md#finite-charge-neutral-pair-supply) and [Metal](METAL_ELECTROSTATIC.md#finite-charge-neutral-pair-supply) pair sources reserve IDs across two populations and grow the device arrays after each accepted batch. Both sort Philox optical depths on device and turn expired neutrals into co-located recoiling pairs. Metal also cancels identical path impulses and reports kinetic supply separately. [MPI/CUDA](CUDA_MPI_ELECTROSTATIC.md) distributes ordinals across generators and owners and checks the global ID inventory and latest births on restore. Its cold photoionization policy distributes optical lifetimes cyclically, checks the collective limit before transport and validates issued ordinals after repartition. [Hybrid collision phase](DISTRIBUTED_COLLISIONAL_HYBRID.md) · [Counter stream](DEVICE_COUNTER_STREAM.md)
- **Deliver:** Source schedules, reservoirs and reactions with device-local RNG, IDs and growth and collective publication.
- **Close when:** Real devices and ranks with growth, empty and imbalanced partitions, stream uniqueness and asynchronous failure; full-generation restart; transfer, memory and cost measured.

<a id="p40"></a>
### P40 — Implement limited/state-dependent/anisotropic heat conduction

CAP-011 · depends on: [P01](#p01), [P35](#p35) · owners: `src/electrons/closures.jl`, `src/electrons/energy_equation.jl`, `src/electrons/spectral_conduction.jl`, `src/electrons/joint_face_flux_conduction.jl`, `src/electrons/face_flux_limited_conduction.jl`

- **Now:** Flux-limited scalar and field-aligned spectral sources in explicit and implicit hybrid, [four periodic spectral laws on NVIDIA](CUDA_CARTESIAN_HYBRID.md#harmonic-heat-flux), face sources with hot-donor caps for mixed cold and warm cells in periodic hybrid and serial planar Open Hall, scalar and monotone field-aligned donor heat with optional caps on resolved Open Hall transverse grids, fixed anisotropic and stage-dependent field-aligned Fourier conduction with an optional certified cap on native hybrid pencils, and bounded Spitzer, tensor and field-aligned transport in adaptive Yee. [Spectral source](FLUX_LIMITED_ELECTRON_CONDUCTION.md) · [Face source](FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md)
- **Deliver:** Qualify saturation, Nyquist and classical channels, divergence-form mobility, the flux cap and entropy; extend to active cold fronts, boundaries and backends.
- **Close when:** Independent cap, source, work and entropy defects; constant, zero and classical limits; varying field and coefficients; positivity, late undo and full IO. Mixed-zero fronts need a positive conservative model, not clipping.

<a id="p41"></a>
### P41 — Implement full drag, electron inertia and evolving tensors

CAP-011 · depends on: [P35](#p35), [P40](#p40), [P17](#p17) · owners: `src/electrons/thermal_exchange.jl`, `src/electrons/ohms_law.jl`, `src/fields/field_state.jl`, `src/models/hybrid_pic.jl`, `src/models/yee_cold_electron_fluid.jl`, `src/electrons/quasineutral_inertia.jl`

- **Now:** [Cell-local ion drag](ELECTRON_ION_CELL_DRAG.md) with recoil and a prescribed ion share of drift heat, periodic gyrotropic pressure, a finite-mass Yee electron fluid (pressureless, barotropic or adiabatic, with tensor pressure, isotropization and capped heat); and a periodic quasineutral 1D CIC/TSC/PCS model with electron inertia and scalar or field-aligned electron-ion friction, with paired work and endpoint replay for the tensor. Quasineutral heat supports stage-aligned projection, bounded Spitzer scaling and harmonic hot-donor saturation with full latest-step replay. [Mobile-ion waves and tensor heat](YEE_COLD_ELECTRON_FLUID.md#mobile-ion-waves-and-tensor-heat) have independent discrete and continuum controls. [Spatial drag](ELECTRON_ION_CELL_DRAG.md) · [Gyrotropic pressure](EVOLVING_GYROTROPIC_ELECTRONS.md) · [Electron fluid](YEE_COLD_ELECTRON_FLUID.md) · [Quasineutral inertia](QUASINEUTRAL_INERTIAL_HYBRID.md)
- **Deliver:** Separate contracts for momentum drag, recoil, Joule and thermal sharing; full electron momentum and bulk energy; spatially evolving gyrotropic and tensor pressure.
- **Close when:** Drifting multi-ion equilibration with momentum, energy and entropy rates; tensor compression, isotropic and CGL limits; electron-scale dispersion and solver residuals; zero-mass and zero-source limits; full persistent state, with a work receipt per physical source.

<a id="p42"></a>
### P42 — Finish whole-code audit and measured optimization

CAP-GLOBAL · depends on: every package P01–P41 · owners: `src/`, `ext/`, `test/`, `docs/DEEP_DEBUG_TRACKER.md`

- **Deliver:** Audit every public lifecycle and consumer after the last implementation, repair confirmed defects, and profile full operations against fixed baselines.
- **Close when:** No unresolved confirmed defect in the declared audit scope; meaningful wrong-method challenges; complete compiler trees and numerical gates; fixed resource targets; all compatibility rows rechecked.

<a id="p43"></a>
### P43 — Close compatibility, documentation and accepted release

CAP-GLOBAL · depends on: [P42](#p42) · owners: `README.md`, `docs/OPENCODE_ACCEPTANCE_TRACKER.md`, `.github/workflows/HybridPlasmaPIC-CI.yml`

- **Deliver:** Close all 79 milestones and every required support-matrix row; update examples, guides, schemas and migrations; publish the accepted main revision and release metadata.
- **Close when:** Every applicable gate has exact-head evidence; no required row is open, unknown or blocked; no silent fallback; full required main CI passes; hardware, science and resource campaigns are separately complete; all docs match the final behavior.

## Scientific and performance completion

P25–P28 cover wave dispersion and damping, nonlinear shock, reconnection and instability profiles, published datasets and independent solver comparisons over the implemented domains. [Case 32](../validation/32_magnetic_reconnection/README.md) measures which term of Ohm's law reconnects the flux, with scans of resistivity, hyperresistivity, electron inertia, mesh and particles. A comparison of its evolution with an independent code is still missing.

Fair comparisons match equations, units, geometry, resolution or measured error, particle noise, tolerances, output and hardware. Record setup versus steady evolution, communication, IO, peak memory and uncertainty, and keep input decks, resolved dependencies, scripts, data provenance and raw results. Report supported regimes and measured tradeoffs only.

## Closure and release checklist

- All 79 milestones are crosswalked, implemented and accepted, and all 44 packages pass their applicable gates.
- The support matrix and the source, API and checkpoint compatibility review are complete after the last implementation.
- An independent whole-code audit of the final tree finds no unresolved confirmed defect; limitations and unexecuted hypotheses are stated.
- The final minimum and latest Julia matrix, required real hardware and physical and resource campaigns pass at the exact final source, with raw logs read.
- Docs, links and dependency compatibility are checked; the accepted revision is published to main, its remote head and CI are read back, and the tracker records the evidence. Landed source or queued CI never counts as completion.
