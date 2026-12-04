# OpenCode support and evidence matrix

Initial inventory 2026-11-09. See the [current audit tracker](DEEP_DEBUG_TRACKER.md#current-progress) for the December evidence. This matrix makes the required
model combinations explicit. It is a planning and evidence index, not a claim
that a row is accepted. Status vocabulary follows the handoff:

- **source** — canonical implementation exists and has had source review.
- **focused** — an existing focused harness exists; it may not have run on the
  current exact head.
- **exact-head** — minimum/latest Julia, focused/neighbors, Aqua, concrete JET,
  whole-tree JET, formatter and required workflows pass on the recorded SHA.
- **science** — independent oracle/refinement/failure/restart evidence passes.
- **resource** — predeclared cost/accuracy evidence passes.
- **hardware** — real ranks/devices/nodes pass; emulation or one-rank calls do
  not count.

`open` means at least one required gate is missing. A source row never closes
because a file exists or because an unrelated primitive test is green.

## Cross-cutting required variants

Every applicable family row must be exercised, where the model admits it, with:

| Dimension | Required variants | Owner packages |
|---|---|---|
| Species | one, many, empty, unequal charges/masses/weights, mobile/fixed/tracer, added/deleted/grown populations | P02, P29, P31, P35–P39 |
| Geometry | 1D/2D/3D; odd/even grids; periodic seam; thin/empty/unequal partitions; coarse/fine interface; axis; material wall | P05, P08–P11, P19–P24 |
| Shape/kinematics | NGP, CIC, TSC; nonrelativistic, relativistic and mixed species; original-factor round trips | P02, P12–P14, P35 |
| Closure | isothermal, adiabatic/polytropic, evolving scalar, transport (S1/S2/S3b), field-aligned and flux-limited conduction, ideal CGL, evolving tensor/inertia where promised | P17, P33, P35, P37, P40, P41 |
| Collisions/sources | ion–ion self/cross, electron–ion thermal exchange NGP/CIC/TSC, ionization/growth, antenna/Raycon/radiation, external reservoirs | P02–P03, P35–P39 |
| Boundaries | periodic, PEC/conducting, grounded/material, impact/absorbing, PML/conductive layer, open shock reservoirs | P04–P07, P20, P32–P34 |
| Calendar/controller | fixed step, subcycled, S1/S2/generic dividing, persistent arbitrary schedules, coupled CIC/TSC error control, pending events | P29–P31 |
| Backend | serial CPU, real pencil MPI, CUDA, Metal, multi-device; host-only extension load is not a device pass | P08–P15, P34, P39 |
| Precision | Float32, Float64, Float16/BigFloat only where the family documents them | P02, P35, P40 |
| Persistence | raw and archive, schema versions/migrations, fresh-process continuation, corruption/stale aliasing, full phase/RNG/mesh/source state | P05–P07, P09–P11, P13–P15, P29–P31, P35–P41 |
| Failure | invalid/nonfinite/range, aliases, budget exhaustion, late solve/IO failure, collective rejection, rollback before commit | all packages |

## Model-family rows

| ID | Family / canonical owner | Required geometry, shape, closure and species | Boundary / backend / persistence | Packages | Current evidence state |
|---|---|---|---|---|---|
| F01 | Periodic hybrid `HybridStepper` (`src/models/hybrid_pic.jl`, `src/integrators/`) | 1D3V/2D3V/3D3V; NGP/CIC/TSC; isothermal, adiabatic, evolving scalar, transport, constant and Spitzer flux-limited tensors, algebraic CGL and evolving gyrotropic pressure; Cartesian cold-front face conduction with independent or joint field-aligned saturation; arbitrary ion collections | periodic Fourier; serial CPU F32/F64; raw/archive checkpoints | P35, P40, P41 | Source and prior focused evidence. Exact-head, science and resource gates remain open. [Cold fronts](FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md) |
| F02 | Collisional hybrid `CollisionalHybridStepper` | scalar, evolving, transport and CGL electrons; ion–ion cell-local collisions; unequal species/weights; fixed or explicitly variable intervals | periodic serial; RNG/source ledger/whole-step rollback; collisional schemas 1–5 | P02, P35–P37 | source + focused; extreme-occupancy/resource/order open |
| F03 | Electron sources and finite-mass fluid | NGP/CIC/TSC thermal overlap, cell-local finite recoil and periodic 1D3V Maxwell with pressureless, barotropic, adiabatic or ten-moment electrons, optional scalar or tensor Fourier heat, constant or density-temperature rates for ten-moment isotropization or magnetic-axis relaxation, and optional kinetic ions | serial CPU, distinct thermal/drag/fluid restart, schema 5 for scalar heat and schemas 6–12 for tensor evolution, transport and local sources | P35, P41 | Spatial drag, finite-mass runtime and broader heat laws remain open. [Electron fluid](YEE_COLD_ELECTRON_FLUID.md) |
| F04 | Bounded longitudinal electrostatic `YeeLongitudinalPIC` | 1D3V grid, event-free triangular cloud, fixed/background plates | PEC/closed longitudinal; serial F32/F64; schema-2 force policy | P04–P05 | source; independent cavity/trajectory/work and event scope open |
| F05 | Bounded 1D3V EM `YeeElectromagneticPIC` | both transverse polarizations, synchronized Boris/Yee, transverse damping, optional passive terminal or grouped drift capture, independent stationary specular, passive restitution or diffuse thermal walls with bounded multiple contacts, and prescribed or scheduled thermal inflow from both faces | PEC fields with closed or open particles, serial F32/F64, layer schema 3, capture schemas 4–6, inflow schemas 7–9 and 14, and reflecting wall schemas 10–13 | P04–P07 | Source reviewed. Runtime, reflection spectra, moving walls and broader exits remain open. [Capture](YEE_TERMINAL_CAPTURE.md) |
| F06 | Reflecting longitudinal `YeeImpactLongitudinalPIC` | finite-cloud elastic and passive restitution, optional bounded cluster sequence | closed longitudinal CPU; schema 3 for repeated clusters | P04–P05 | repeated 1D contact source reviewed; runtime, D2/3 contact and broader material laws remain open |
| F07 | Absorbing longitudinal `YeeAbsorbingLongitudinalPIC` | finite cloud, one isolated passive particle capture at a plate | closed longitudinal CPU; death current, plate charge, capture state and restart | P05–P06 | broader material capture and coupling to open plasma and field layers remain open |
| F08 | PML / conductive layer (`yee_pml.jl`, `yee_conductive_layer.jl`) | vacuum conductivity/ADE PML and conductive face loss | face/edge/corner; layer memory/restart | P06 | vacuum overlap loss and normal-incidence control registered; graded transverse layer also composes with F05. CPML, wider reflection and coupled plasma exits remain open |
| F09 | Electrostatic PIC `ElectrostaticPIC` | 1D–3D periodic Fourier, CIC/NGP/TSC, signed/multiple species | serial CPU F32/F64; ES checkpoint | P02, P29 | source + focused; broad species/schedule intersections open |
| F10 | EMPIC collections `EMPIC`, `EMPIC1D` | charge-conserving summed currents; relativistic/fixed/mobile; specialized S1/S2 and generic D1–3; persistent schedules; generic dividing, persistent and smooth full-time schedules with local Coulomb collisions | serial CPU; field and separate collisional schemas 1–4 | P29–P31 | controller adopted and integer-endpoint collision source reviewed. The separate periodic planar NGP macro resolves jump events and exposes a full-macro continuity receipt. Its schema 4 samples the prior macro’s accepted interval for future nominal assignments. Direct collision and NGP macro science and broader composition remain open. [Collision source](COLLISIONAL_EMPIC.md) |
| F11 | Full-PIC `full_pic.jl` | full electromagnetic particle/field collection paths | serial CPU; checkpoint | P29–P31 | baseline Julia 1.12.7/1.13.4 and JET checks passed at `f3fba9a`; current changes under CI |
| F12 | Implicit hybrid `ImplicitHybridStepper` | periodic D1–3; isothermal and evolving pressure; CIC; arbitrary mobile species | serial F32/F64; schema 1/2 | P16–P17 | source + focused; true residual/phase/order/science/resource open |
| F13 | Implicit spectral EM `ImplicitEMPICStepper` | periodic D1–3; exact-neutral all-mobile CIC collections | serial F32/F64; schema restart | P16, P18 | source + focused; coupled equation/continuity/order/restart open |
| F14 | Implicit Yee EM `ImplicitYeeEMPICStepper` | compatible periodic D1–3 Yee, three velocity components, signed windings, optional proper momentum and bounded kinetic work | serial, 1D schemas 1–3 and tensor schemas 4/5 | P16, P18 | Source reviewed. Multidimensional physics and restart acceptance, wider spacings, boundaries and backends remain open. [Implicit Yee](IMPLICIT_YEE_EM.md). |
| F15 | Sheared periodic hybrid `ShearedPeriodicHybridPIC` | mapped logical positions/Cartesian velocities; odd grids; coupled RK4 ions/fields | fixed nonorthogonal map; serial; checkpoint | P19 | source + focused; weighted adjoint, physical boundary and resource open |
| F16 | Toroidal annulus `ToroidalAnnulusHybridPIC` | circular and vertically elongated geometry, full metric flux, Cartesian ions, adiabatic pressure, electrical and thermal field contacts, tabulated or G-EQDSK seeds, RF heating, Cartesian contacts and complementary material CIC for stationary specular, passive restitution or diffuse thermal walls. Independent laws and thermal rotation are available on either face. | Serial. Default schemas 1–4, material schemas 5–28. | P19–P20 | The coupled drift tracks separate wall heat, rounding and mechanical work. Hosted verification, solid axis, general meshes, equilibria and backends remain open. [Annular geometry](TOROIDAL_ANNULUS_HYBRID.md) |
| F17 | Slab gyrokinetic `SlabGyrokineticPIC` | Full-f ring-TSC electrostatic and reduced constant-guide EM, adiabatic or kinetic electrons, optional mirrors and pitch scattering. Staged electrostatic pairs allow unequal weights within and between populations in both guides. Explicit zero-Larmor EM supports weighted perpendicular pair exchange. Finite-Larmor EM supports parallel exchange between distinct equal-weight markers with identical exact adjoint rows. | Serial. EM schema 8, electrostatic pair schemas 9–14, zero-Larmor EM schemas 15–16 and fixed-ring EM schema 17. | P21–P22 | Baseline focused checks. Kinetic dispersion, mirror bounce, FLR and Alfvén refinement, hosted qualification of the staged collision modes and resources remain open. [Gyrokinetics](SLAB_GYROKINETIC.md). |
| F18 | Gyrokinetic utilities and geometry (`gyrokinetics.jl`) | guiding centres, drifts, gyroaverage | serial | P22 | Source. Toroidal geometry, general collisions and broader electromagnetic geometry remain open. |
| F19 | Static composite ES `StaticCompositeElectrostaticPIC` | 1D hierarchy, triangular cloud, physical walls/Neumann, signed ions | serial F32/F64; schema 1 | P23–P24 | source + focused; independent quadrature/self-force/convergence open |
| F20 | Dynamic composite ES `DynamicCompositeElectrostaticPIC` | completed-boundary 1D hierarchy, regrid/adapt, mesh energy | serial; full epoch/history restart | P23–P24 | source + focused; arbitrary topology/refinement/hybrid-EM open |
| F21 | Adaptive composite ES `AdaptiveCompositeElectrostaticPIC` | Cartesian AMR with periodic, conducting and Neumann axes, exact constant or corner-profiled Neumann displacement, multi-affine electrodes, fixed scalar and staged tensor dielectric regions, and constrained Q1 | Serial. Material schemas 5, 8 and 9, fixed displacement schemas 6–7, and boundary and material profile schemas 10–18, including the grounded corner fallback. Schema 19 saves the original ordinary regrid before profile transitions. | P23–P24 | Mixed boundary, tensor, and repeated or combined material, voltage and Neumann updates are source reviewed. Hosted interface, mixed replay and electrode checks, and subcycling remain open. [Fixed flux](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#prescribed-outward-displacement) |
| F22 | Hybrid/EM AMR | Adaptive 3D Maxwell with prescribed or coupled Whitney current, independent stationary PEC laws, profiled thermal openings, synchronized global substeps and material-aware regrids. Staged Hall and live-ion evolution uses prescribed or path-derived density, optional fixed resistivity and constant or pulsed external power, and passive per-leaf heat with uniform or regional diagonal diffusion, capped scalar Spitzer diffusion at the leaf or face temperature, and constant tensor diffusion on translated leaf overlaps. An optional flux limit applies to each exchange. | Host Float32/64. EMPIC envelope schema 13 replays material work. Inner schemas 14–17 replay scheduled openings and schema 18 binds the mixed wall laws. Hybrid schemas 1–36 cover the latest physical step or mesh sequence. Schemas 37 and 38 add ideal barotropic pressure with path density and separate signed pressure mesh work. | P05–P06, P24 | Source reviewed. Hosted verification, thermal pressure feedback, broader heat transport, interface physics, per-leaf stepping and backends remain open. [Adaptive EMPIC](ADAPTIVE_YEE_EMPIC.md) · [Sourced regridding](ADAPTIVE_MAXWELL_SOURCED.md#remesh-a-completed-state) · [Persistent hybrid PIC](ADAPTIVE_YEE_HYBRID_PIC.md) |
| F23 | Open Hall hybrid `OpenHallHybrid` | D2/3 serial CIC or staged TSC, isothermal or evolving scalar pressure, interior scalar, fixed-axis or capped field-aligned diffusion and independent Robin, constant or affine prescribed heat at each SBP face | Serial and native-pencil live-ion paths retain phase and heat receipts. MPI also advances projected Hall/SAT B and optional pressure at prescribed moments. | P32–P34 | Baseline focused checks. MPI qualification of coupled transport, thermal runtime, shock regime and device scope remain open. [Thermal boundaries](OPEN_HALL_THERMAL_BATH.md) · [Distributed field stage](DISTRIBUTED_MIXED_HALL_OPERATORS.md) |
| F24 | Shock/initial-condition families (`shock_cn.jl`, `PerpShock`, `LeroyBoundary`) | 1D/2D perpendicular/parallel shock drivers; CN and explicit paths | fixed/periodic boundaries; serial | P16, P25–P27 | source + validation histories; exact-head and independent datasets open |
| F25 | Hall-MHD/CAM-CL (`hall_mhd.jl`, `camcl.jl`) | periodic fluid hybrid, RK4/CAM-CL | serial; checkpoint | P16, P35 | source + focused; broader closure/source intersections open |
| F26 | Antenna/Raycon/radiation sources | Fixed or timed magnetic antenna with scalar transport and an optional reciprocal reservoir with constant power on serial CPU or native MPI pencils. Reduced relativistic drag at staggered kicks or both full-time CIC/TSC force stages. Raycon annular heating and prescribed adaptive leaf heating. | serial raw/archive with radiation schemas 1–6 and native periodic pencil antenna checkpoint/repartition | P38–P39 | Source reviewed. Runtime, broader radiation, other receivers and feedback remain open. [Antenna](ANTENNA_HYBRID.md) · [Native pencil antenna](DISTRIBUTED_HYBRID_ANTENNA.md) · [Radiation](RADIATING_EMPIC.md) · [Raycon heat](RAYCON_ANNULUS_HEATING.md). |
| F27 | Reaction/ionization/growth sources | cold ionization stocks and depleting streams, constant or tabulated areas, prescribed or recoiling elastic scattering, newborn back-priming, monotone IDs and staged ballistic transport of unequal-weight recombination products and optional homogeneous, cell-local or time-ordered ballistic reuse | Periodic serial PIC, source and RNG schemas 1–14 | P36–P39 | Runtime, coupled charged-path hazards, wider neutral physics, EM current and rank/device composition remain open. [Source](IONIZING_ELECTROSTATIC.md) |
| F28 | Distributed pencil ES/EM/hybrid/Maxwell | periodic D3 pencil, CIC or TSC in bare ES/EM/hybrid, optional bare EM relativity, and scalar, conducting, Ohmic or ideal gyrotropic electron closures where supported | real 2/4/8 ranks, shape- and partition-aware checkpoints including hybrid base schema 7 | P08–P11 | Baseline 2-rank controls passed. New modes need actual runtime and scaling evidence. [Pencil EMPIC](DISTRIBUTED_EMPIC_IMPLEMENTATION.md) · [Pencil hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md). |
| F29 | Distributed collisional ES/EM/hybrid | Migrated populations and canonical cell ownership, optional global-cell streams for ES/EM and seeded ideal isothermal CIC or TSC hybrid with carried Ohm refresh | Actual pencil, stock ES/EM RNG matching-layout restore and seeded matching- or changed-layout restore, including hybrid schema 10 | P03, P10, P11, P39 | Source reviewed. MPI runtime, statistics and device scope remain open. [Global stream](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md) · [Hybrid](DISTRIBUTED_COLLISIONAL_HYBRID.md) |
| F30 | Pencil checkpoint/repartition | changed layout for deterministic Maxwell, ES, charged EM and hybrid with either scalar closure | registered real 2/4/8-rank verification | P11 | integrated MPI acceptance, RNG redistribution, live rebalance and multi-node scaling remain open |
| F31 | CUDA primitives and resident solvers | D1 Float64 CIC or TSC isothermal hybrid and signed electrostatic PIC, plus periodic Yee EM with matched nodal charge and trajectory current | single NVIDIA GPU, resident fields and particles, raw/archive restart | P12–P15 | Source reviewed. Device, numerical and resource acceptance remain open. [Resident electrostatics](CUDA_ELECTROSTATIC.md) · [Resident Yee EM](CUDA_YEE_ELECTROMAGNETIC.md) |
| F32 | Metal primitives and resident solvers | D1/3V Float32 periodic signed CIC or TSC with device Gauss scan and matched current, charged nonrelativistic Yee EM with both transverse polarizations, field-only Yee vacuum, and power-of-two spectral isothermal hybrid with matched CIC or TSC | single Apple GPU, private storage, raw/archive schemas 1–2 for electrostatic and hybrid | P12–P15 | Prior primitives have Apple GPU evidence. Resident solver runtime and resources remain open. [Metal electrostatics](METAL_ELECTROSTATIC.md) · [Metal Yee EM](METAL_YEE_ELECTROMAGNETIC.md) · [Metal vacuum Maxwell](METAL_MAXWELL_VACUUM.md) |
| F33 | Multi-device electrostatic PIC | periodic D1/3V Float64, nodal CIC, slab-owned device fields and particles, synchronized Verlet and neighbor or direct rank migration | one physical NVIDIA GPU per rank, host-staged migrant records, typed overlap and particle repartition at restore | P13–P15, P39 | Source reviewed. Actual multi-device MPI, live repartition and scaling remain open. [MPI/CUDA electrostatics](CUDA_MPI_ELECTROSTATIC.md) |
| F34 | Validation references and paper benchmarks | pinned NHDS/Hybrid-VPIC, production dispersion, nonlinear shocks and reconnection, specular surface poles, stationary trapped equilibrium and frozen ion-acoustic response | named hardware and raw data | P25–P28 | Case 28 source writes two-code histories. Case 36 provides two oblique thermal EMPIC modes and paired refinements. The TPS generators are integrated. The new kinetic campaign, pinned shock run and paper archive regeneration remain open. [Hybrid-VPIC comparison](../validation/28_hybridvpic_perp_shock/README.md) · [Paper benchmarks](../benchmark/tps_papers/README.md) |
| F35 | Distributed mixed Hall PIC | D2/3 isothermal or evolving pressure, conduction and independent boundary heat, CIC or staged TSC Boris ions, x-face births and exits, transverse migration | CPU pencils, exact field and ion work, same- or changed-layout restart schemas 1–8 | P32–P34 | Runtime, devices and production resources remain open. [Live ions](DISTRIBUTED_MIXED_HALL_PIC.md) |
| F36 | Quasineutral inertial hybrid | periodic 1D3V CIC fixed population inventory, pressureless or adiabatic electrons, fully differentiated PIC response and exact original-row electric solve | serial CPU Float32/64, raw/archive schema 1 | P41 | Runtime, dispersion, massless convergence and broader geometries remain open. [Inertial hybrid](QUASINEUTRAL_INERTIAL_HYBRID.md) |

## Focused case index

Existing harnesses that must be read with each family row (full CI groups and
focused suites are registered in `test/runtests.jl` and
`.github/workflows/implementation-essentials.yml`):

| Families | Existing focused case owners |
|---|---|
| F01, F25 | `test_hybrid.jl`, `test_multispecies_hybrid.jl`, `test_evolving_pressure*.jl`, `test_transport*.jl`, `test_cgl*.jl`, `test_hall_mhd.jl`, `test_camcl.jl` |
| F02, F03 | `test_collisional_hybrid.jl`, `test_collisional_checkpoint.jl`, `test_collisional_physics.jl`, `test_collisional_wrappers.jl`, `test_collisional_cgl.jl`, `test_electron_ion_thermal_exchange.jl`, `test_electron_ion_overlap.jl` |
| F04–F08 | `test_yee_longitudinal_pic.jl`, `test_yee_electromagnetic_pic.jl`, `test_yee_impact_longitudinal_pic.jl`, `test_yee_absorbing_longitudinal_pic.jl`, `test_yee_pml.jl`, `test_bounded_maxwell.jl`, `test_sourced_yee*.jl`, `test_yee_particle_charge.jl` |
| F09–F11 | `test_espic.jl`, `test_electrostatic_species*.jl`, `test_empic*.jl`, `test_empic1d*.jl`, `test_empic_relativistic_species.jl`, `test_empic_persistent_schedule.jl`, `test_empic_coupled_error_control.jl` |
| F12–F14 | `test_implicit_hybrid*.jl`, `test_implicit_em.jl`, `test_implicit_yee_em.jl`, `test_implicit_yee_transverse.jl` |
| F15–F16 | `test_sheared_hybrid.jl`, `test_toroidal_annulus_hybrid.jl`, `test_fusion.jl` |
| F17–F18 | `test_slab_gyrokinetic.jl`, `test_slab_gyrokinetic_oracles.jl` (gyrokinetic utilities are also exercised by these) |
| F19–F21 | `test_static_composite_electrostatic.jl`, `test_dynamic_composite_electrostatic.jl`, `test_adaptive_composite_electrostatic.jl`, `test_periodic_adaptive_composite_electrostatic.jl` |
| F22 | `test_sourced_yee*.jl` and `test_yee_particle_charge.jl` cover neighboring field and coupling primitives. Direct adaptive electromagnetic and hybrid model cases remain open. |
| F23 | `test_open_hall_hybrid.jl` |
| F24 | `test_shock*.jl`, `test_shock_cn.jl` |
| F26 | `test_ray_tracing.jl`, `test_raycon.jl`, `test_forcing.jl`, `test_radiation_*.jl` |
| F27 | `test_particle_growth.jl`, `test_ionization_*.jl`, `test_inject.jl` |
| F28–F30 | `test_pencil_decomposition.jl`, `test_distributed_*.jl`, `test_mpi*.jl`, `test_*_mpi.jl`, `tools/ci_distributed_fft.jl` |
| F31–F33 | `test_cuda_hybrid_host.jl`, `test_cuda_hybrid_device.jl` (device workflow), `test_metal_*.jl`, `test_gathered_*_metal.jl`, `test_ngp_metal_boundaries.jl`, `test_native_device_factors.jl` |
| F34 | `validation/` campaigns; not a substitute for exact-head CI |

## Explicit non-claims

- The family rows above retain open acceptance gates. The milestone crosswalk
  records 23 legacy checks and M007 complete. [Milestone tracker](OPENCODE_ACCEPTANCE_TRACKER.md).
- Host-only CUDA extension load, `COMM_SELF`, a one-rank run, a serial replay or
  a CPU conversion does not satisfy any hardware row.
- The broad Cartesian product is not promised. A combination is required only
  when the family guide admits it; unsupported combinations must be rejected
  before state mutation and listed here as unsupported, not as validated.
- Missing promised physics is not an applicability exclusion.
- This matrix was built before P01 exact-head execution; P01 and later packages
  must replace `source`/`focused` entries with dated raw evidence, never with a
  file-presence statement.
