# Changelog

All notable changes to HybridPlasmaPIC.jl are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Changes since 0.1.0. The [package status](docs/OPENCODE_PACKAGE_STATUS.md)
records which capabilities have test and CI evidence, and the
[support matrix](docs/OPENCODE_SUPPORT_MATRIX.md) lists every model family.

### Added

- The [direct Boris hybrid split](docs/COLLISIONAL_HYBRID.md#direct-boris-half-kick)
  advances scattered ions from integer time to the midpoint without an
  initial Euler prime or a rotation across two intervals. The serial and
  distributed steppers retain the original split and bind each policy on restart.
- The [December review](docs/DECEMBER_26_AUDIT.md) records independent
  gyrokinetic waves, MPI beam statistics, changed-layout continuation and
  paired measurements of full steps and restarts.

- Coulomb collisions accept `angle_law = :exact_mean`. The mean deflection of a pair is then exact
  for a step of any length, and long steps need no switch to isotropic scattering. The default stays
  the law of Takizuka and Abe. The serial and distributed collisional models and
  `MaterialYeePIC` take the option too. Their checkpoints record the law, so files of earlier
  versions are refused. [Angle laws](docs/LOCAL_COULOMB.md#angle-laws)
- `AdaptiveYeePathIonDensity` can name the species of the ions and their charge numbers. Each one
  then has its own friction with the electrons of the resistive adaptive Yee hybrid.
  [Friction](docs/ADAPTIVE_YEE_HYBRID_PIC.md#friction-of-several-ion-species)
- `CoulombHybridModel` gives the resistivity `η₁ Z/T_e^{3/2}` of Coulomb collisions to each cell in
  `HybridStepper` and `CAMCLStepper`, and optionally a viscosity to the electrons.
  [Coulomb resistivity](docs/EVOLVING_ELECTRONS.md#coulomb-resistivity)
- `ElectronIonThermalExchange(coulomb_log = :resistivity)` exchanges heat between ions and electrons
  at the rate that belongs to the resistivity of the model.
- `PerpShock` takes the heat diffusivity of its electron energy equation as `κe`, and `LeroyBoundary`
  takes the downstream electron pressure as `pe_down`.
- Implicit Yee PEC cavities accept particle subcycles with rejecting or
  reflecting plates, on equal or unequal cells. Positions stay exact between legs and steps, and the
  contact limit covers all legs of an interval.

- Carry proper velocity through resident CUDA electrostatic PIC with
  signed charge assembly, relativistic work diagnostics and device replay.

- Project periodic CUDA Yee face currents for either Boris mover, retain
  the raw impulses, replay every corrected step and report signed work.

- Advance periodic CUDA Yee particles with relativistic Boris half kicks,
  subluminal velocity checks, signed kinetic work and endpoint replay.

- Add resident CUDA CAM-CL with midpoint ion current, variable intervals,
  persistent cyclic magnetic copies and replay of the latest magnetic step.

- Couple gyrotropic electron pressure to resident CUDA hybrid evolution.
  All three stress-divergence components enter Ohm’s law. New checkpoints
  retain the latest magnetic stages' inputs and both pressure invariants.

- Partition solid-torus electrostatic particles into MPI toroidal sectors.
  Preserve original slots and angular momentum during exchange, assemble
  the shared P1 field and write rank-portable serial checkpoints.

- Couple field-aligned electron conduction and live pressure to resident
  CUDA hybrid RK4 stages. Record signed adiabatic and conductive work and
  replay the thermal history from the saved midpoint moments.

- Evolve kinetic gyrocentre rings on a periodic adaptive Q1 hierarchy with
  density-based refinement, coarsening, transfer work and replay of the
  latest remesh and RK4 step.

- Construct rotating electrostatic equilibria on generated or imported solid
  tori. Damped Newton iterations use a matrix-free P1 Jacobian and measure
  the final residual against the actual multispecies particle load.

- Solve the longitudinal periodic midpoint Vlasov–Ampère equations on CUDA.
  The D1 solver pairs orbit-averaged TSC deposition with its face gather and
  replays the latest coupled interval on restart.

- Compose endpoint self and interspecies Coulomb collisions with serial and
  MPI material Yee PIC. Global cells retain their draw streams across
  migration, and diagnostics separate collision energy from wall work.

- Advance grounded solid-torus particles on CUDA with fixed element ownership
  rules, ordered charge assembly, a bounded P1 residual and cylindrical orbit
  replay on generated or imported convex meshes.

- Advance periodic kinetic slab gyrocentres on CUDA with physical ring TSC,
  neutral full-k polarization, synchronized field and energy diagnostics and
  latest RK4 step replay.

- Save and resume adaptive Maxwell splits between finest intervals, including
  a prescribed current, mesh history and CPU partition. Restore rebuilds the
  accepted prefix before exposing the pending fields.

- Use nonuniform Yee cell and dual metrics in the coupled implicit PEC
  solver, including cloud coupling, field work, Gauss constraints and restart.
  CPU orbit tiles use independent exact current reductions.

- Distribute material Yee particles across MPI slabs. Route endpoints before
  the final kick, share exact trajectory currents and wall transfers, and
  preserve the serial restart format across rank counts.

- Run dyadic adaptive Maxwell field steps on CUDA with resident sparse
  level operators, a checked electric solve, field work and host-assisted
  conservative regridding.

- Couple ion orbits on generated or imported solid toroidal meshes to
  cold-electron Hall induction. Track ion work, charge-rate residuals and
  toroidal flux through RK4 and restart.

- Evolve guide-field Hall dispersion on CUDA axial Open Hall grids with
  prescribed tangential electric traces, an SBP timestep bound and separate
  face, current and magnetic work diagnostics.

- Advance Cartesian D2/3 material Yee PIC with repeated and simultaneous
  contacts, mixed collection and thermal or sheath return, finite scheduled
  emitters and optional relativistic motion. Check wall-inclusive continuity
  at each fine step and replay the latest grouped call on restart.

- Ionize finite cold neutrals in resident Metal electrostatics using
  optical lifetimes, paired growth, recoil diagnostics and checkpoint replay.

- Couple resident CUDA D1/3V Yee particles to stationary conducting plates
  with specular contact, deterministic current accumulation, induced charge,
  wall impulse and replayable work diagnostics.

- Advance guiding centres in a prescribed circular tokamak field with
  canonical momentum, bracketed mirror turns, energy diagnostics and
  replay of the last RK4 step on restart.

- Drive solid-torus Hall induction with prescribed toroidal rotation and
  electron pressure. Reuse sparse edge loads and reconcile the signed work
  of each drive at every stage and in schema 2 replay.

- Compose independent absorbing and specular faces with finite ion inflow
  in CUDA axial Open Hall. Preserve survivor ordering and replay the latest
  exits, charge, momentum, energy and population changes in schemas 3/4.

- Advance axisymmetric Hall induction on generated and imported solid torus
  meshes with stationary ions. Use paired Faraday and Ampère operators,
  track Ohmic heat and solver work, and replay the latest RK4 interval.

- Fold implicit Yee midpoint trajectories at PEC contacts, including proper
  momentum. Couple each leg to the current and force solve, account for plate
  impulse, and replay reflected intervals under PEC schemas 5–8.

- Resolve rough and drifting material on adaptive Yee mixed PEC faces.
  Account for heat and mechanical work separately at repeated and simultaneous
  contacts. Synchronized and multirate layouts use schemas 27 and 28.

- Report accepted-stage entropy production for planar and multidimensional
  Open Hall donor heat. Resolve transfers to zero temperature as an exact
  singular limit and reconcile gross heat against the stored step.

- Inject finite monoenergetic ion cohorts on CUDA at either axial Hall
  boundary. Track source work and available stock, and replay the latest
  resident population growth in schema 2.

- Partition multirate Maxwell field and prescribed-current work across
  shared-memory owners. Allow synchronized rebalancing and transfer leaf
  costs on regrid. Schemas 9–12 restore the layout and replay the active step.

- Separate finite-ring parallel collision work from mover and field energy
  in the full-f gyrokinetic budget. Schema 34 replays the latest RK4 orbit
  and the fixed or coupled endpoint exchange.

- Solid-torus P1 Poisson and electrostatic PIC accept imported conforming
  convex meridians with a supplied axis vertex. The mesh keeps input indices,
  distinct collinear material facets and restart geometry.

- Compatible implicit Yee PIC supports a one-dimensional PEC cavity with
  straight event-free orbits, optional fixed background charge, induced
  plate charge and replay of the accepted nonlinear interval.

- Adaptive 3D Yee thermal sources can limit emitted markers independently
  by face or patch. Depleted sources stop drawing and grouped restart
  checks the resulting charge and remaining stock.

- CUDA and Metal periodic Yee EM accept synchronized particle and field
  subcycles. They publish once per macro interval and retain the latest
  fine impulses and field endpoints for work and Maxwell replay.

- Add resident CUDA axial Open Hall with upwind magnetic boundaries,
  SBP-volume moments and specular ion impacts. Restore checks folded
  deposition and replays the latest RK4 advance, Boris orbits and work.

- Serial axial Open Hall accepts Ohmic induction with optional current inertia.
  The stage solver holds ideal tangential face values, separates direct
  friction from the ion kick and reports heat exported to the isothermal bath.

- Slab gyrokinetics can track electromagnetic free energy against a
  Maxwellian in physical phase-space cells, separate both perpendicular
  collision half-steps from mover work and replay the budget on restart.

- MPI/CUDA slabs now distribute the cold photoionization reservoir by neutral
  ordinal, bound births collectively and check optical depths and issued IDs
  when restarting across different rank counts.

- CUDA electrostatic PIC can ionize a finite stationary neutral stock. The
  device orders optical lifetimes, creates charge-neutral pairs with recoil
  at accepted Verlet endpoints and checks the latest batch on restart.

- Add prescribed thin ion sheaths to serial and native Open Hall. Track
  threshold reflections and distinguish plasma loss from material arrival
  energy for both full and fractional absorption.

- Regrid multirate adaptive EMPIC at synchronized macro boundaries. Recompute
  the fine cadence and particle charge, preserve global wall draw addresses
  and replay the latest transfer chain with its mesh energy (schema 25).

- Allow diffuse reflection and grounded collection on separate solid torus
  facets within one trajectory. Replay the ordered thermal releases and
  terminal charge transfer in schema 7.

- Collect particles on grounded solid toroidal facets, retaining live marker
  provenance, P1 surface loads, kinetic and angular receipts and latest-step
  replay in schema 6.

- Add resident paired births to Metal electrostatic PIC with exact cancellation
  for identical paths, separate kinetic supply and device replay (21–22).

- Resolve prescribed sheath barriers independently on adaptive 3D Yee faces.
  Retain reflected normals through simultaneous thermal contacts and replay
  the charge-dependent heat and impulse split (schemas 23–24).

- Add axial isothermal current inertia to serial Open Hall. The SBP solve
  retains ideal tangential traces and records current energy and signed face
  work. Checkpoints replay the latest field step (schema offset 8192).

- Grow matched electrostatic pairs on MPI/CUDA slabs from a finite global
  reservoir. Route birth ordinals to owners and replay the latest batch across
  layout changes (schemas 13–16).

- Implement a prescribed thin sheath at either bounded nonrelativistic
  Yee plate. Resolve turning and escaping thermal flux by particle charge,
  preserve the remaining drift and report signed material and sheath work.
  Checkpoint schemas 33 and 34 bind the plate potentials and replay events.

- Add diffuse thermal re-emission to grounded solid toroidal PIC.
  A uniform or facet-specific temperature controls the inward flux and
  tangential draws. Schema 5 replays contacts, signed heat and axial torque.

- Couple multidimensional Open Hall donor pressure and induction to
  finite Robin reservoirs. Account for heat in both directions across each
  face, enforce joint stage loss bounds and replay accepted bath energies.

- Grow synchronized CUDA electrostatic populations from a finite neutral
  reservoir. Philox positions, consecutive global IDs, equal and opposite
  insertion charge, and exact supplied kinetic budgets follow accepted
  batches. Schemas 21 and 22 include the source phase and latest birth replay.

- Compose common native pencil EMPIC substeps with field-then-Coulomb
  or seeded two-sided collisions. Carry fast half-step velocities, replay
  macro source clocks and preserve signed work through repartition.

- Add a 16-case Yee vacuum packet campaign for conductive, ADE PML and
  complex-frequency-shifted layers. It separates measured return signals,
  PEC controls, corner interaction and late energy. No reflection limits
  have been qualified.

- Compare all case 39 production whistler fits against a pinned NHDS
  angular scan at each mass ratio. Archive the inputs, build receipt,
  raw complex poles and extrapolation differences. Execution is pending.

- Add harmonic field-aligned heat saturation on native periodic hybrid
  pencils. The RK stages check all six prepared flux channels together,
  remove the global heat mean and retain conductive entropy on restart.

- Add a Maxwellian weight bath for uniform kinetic electrostatic slabs.
  The source conserves the quantized number of each species, recomputes
  signed gyroaveraged charge and potential, and replays the latest particle
  and field transfers in schema 27.

- Bounded Yee electromagnetics can capture one relativistic marker at the
  endpoint or during drift, with or without transverse damping. Schemas
  29–32 replay the opening state, live path, plate transfer and layer work.

- Allow `ElectronIonCellDrag` to deliver a fraction of lost drift energy to
  the participating ion population. Warm populations expand about their
  new mean. Cold populations receive opposite streams along the relative
  drift. Schema 2 binds the split and diagnostics separate the two shares.

- Add Ohmic and hyperresistive terms to the resident CUDA spectral hybrid.
  Active models check the frozen magnetic RK4 interval and replay the
  current and electric field when loading schemas 7–10.

- Native pencil EMPIC accepts fixed-count common subcycles. Each interval
  advances particles, current, fields and ownership together. The macro
  endpoint retains the last fast current and phase across repartition.

- Solid toroidal facets accept independent poloidal and toroidal restitution.
  The mover updates angular momentum on each contact and records component
  heat and signed angular impulse. Schema 4 replays the last sequence.

- Extend periodic implicit hybrid coupling to TSC and PCS at every midpoint
  and endpoint, including orbit subcycles and evolving gyrotropic pressure.
  Shape-specific restart ranges leave existing CIC schemas unchanged.

- Add `PairedEMPICStepper` for finite uniform pair supply in periodic D1–3.
  The source uses common full-time birth velocities, signed nodal deposition,
  shared or per-species IDs and endpoint velocity priming. Checkpoints and
  archives replay the last batch against the closing fields.

- CUDA and Metal electrostatics can pair every marker on the larger side of a
  mixed cell. Each thread advances one smaller-side marker in encounter order.
  The optional `pairing=:reuse` policy scales rates by occupancy, actual reuse
  and marker weight. Restart records the policy and signed transfers.

- Collect a fraction of the reduced EMPIC drag loss in a finite passive
  receiver. Track stored heat, released heat, escaped energy and the
  impulse to its mount. Observers receive detached completed snapshots.

- Use the summed local ion trajectory current in adaptive Hall pressure,
  resistive and thermal updates. Preserve the last accepted paths and
  dyadic cadence through a pending regrid.

- Pair cubic nodal charge with quadratic face currents in resident CUDA and
  Metal periodic Yee EM. Schema 3 binds PCS. Both Metal magnetic half
  steps now supply the periodic node count required by the field kernel.

- Add a transversely sheared periodic guide to collisionless kinetic
  gyrokinetics. Use both field gradients in the ring force and pair
  the local polarization rows with their transpose. Schema 26 rechecks
  the deposited density and nodal field receipts.

- Split incident Open Hall marker weight between absorption and specular
  reflection on each contact. Serial and native MPI runs record the removed
  inventory, reflected impulse, weight rounding and depletions.

- Allow fixed charge rows in native collisional EMPIC with all incident
  Coulomb channels disabled. Preserve their species ordinals and bind
  mobility through both collision splits and repartition.

- Apply seeded Coulomb half steps at both integer-time boundaries of
  distributed EMPIC. Save the signed work and momentum in synchronized
  and carried velocities across restart and repartition.

- Plan dividing CPU EMPIC schedules under field and species interval
  ceilings. Report scheduled work and projected clock error, and reject
  a changed roster or carried time history before installing the plan.

- Use quadratic and cubic ion splines in the periodic inertial hybrid.
  Their edge flux differentiates the nodal deposit. The electric solve,
  drag recoil, energy balance and restart use the same shape.

- Solve evolving gyrotropic electron pressures jointly with the periodic
  implicit hybrid field and ion orbits. Schema 211 checks both pressures,
  endpoint fields and the trace-energy receipt on restart.

- Periodic electrostatics accepts `shape` for scalar and collection runs,
  including Coulomb and ionization compositions. Force gathering, charge
  deposition and newborn priming use the same stencil. CIC retains the
  original checkpoint layouts. Other shapes bind the stencil in schema 2.

- `AdaptiveYeeHybridPIC` supports local dyadic ion steps for ideal Hall
  evolution with path-derived density. The solver shortens steps on entry
  into finer cells and records the accepted paths and durations for replay.

- `neutral_cell_bath_transport=:ballistic_moments` streams neutral mass,
  momentum and lab energy through periodic cell overlaps before ionization.
  Diagnostics separate redistribution from local reaction withdrawals.

- The implicit Yee solver extends particle subcycling to two and three
  dimensions. Each orbit leg integrates the cloud on its actual path and
  checks its current against the endpoint charges at all affected nodes.

- Serial collisional and antenna hybrid steppers accept `PCS()`.
  Electron–ion heat exchange binds the cubic stencil and accumulates
  repeated periodic node contributions before the ordered thermal update.

- Serial `EMPIC` and `EMPIC1D` collections admit `PCS()` under synchronous,
  dividing, persistent and full-time schedules. The cubic controller domain
  records integer knot crossings and binds the shape during replay.

- The full-time EMPIC radiation controller accepts fixed charge populations
  with zero drag. Schedule validation enforces that constraint at binding
  and on subsequent checks.

- `IonizingElectrostaticPIC` accepts finite Maxwellian neutral baths per
  cell. Each sampled target debits mass, momentum and energy from its own
  cell. Checkpoints retain birth provenance and replay the latest draws.

- Multirate Maxwell regrids now transport prescribed nodal charge and keep
  the signed current work. Restart replays the last pre-transfer macro step
  and consecutive transfers at that boundary.

- `ImplicitYeeEMPICStepper` accepts unequal dyadic orbit counts per
  population in 1D, including proper-momentum motion. The coupled solve
  carries exact positions, accumulates work on each leg and replays the
  latest accepted orbit chain at restart.

- `PCS()` provides four-node cubic B-spline deposition and gather on
  periodic ES, EM and hybrid pencils and on serial and distributed mixed
  Hall grids. Shape-specific checkpoint identities preserve earlier layouts.

- Apply the same unequal-weight collision rule to Metal electrostatic
  self and cross scattering with a distinct Philox domain and replay of
  the stored Float32 updates.

- Transfer source-free multirate Maxwell fields between compatible
  adaptive hierarchies. Preserve the global clock across changes in fine
  cadence and replay the latest mesh transfer and active-mesh step.

- Add opt-in production case 39 for electromagnetic whistler damping
  at two ion masses with an independent kinetic response and held-out
  polarization checks. Write named fit rows in column order for both
  thermal wave campaigns.

- Support unequal positive marker weights for CUDA electrostatic
  Coulomb pairs, odd triplets and matched interspecies collisions. Draw
  the heavier marker's acceptance from the represented weight ratio.

- Apply grid-resolved prescribed electron heating in implicit hybrid
  solves. Limit delivery to a shared energy budget while retaining the
  spatial profile through partial depletion and restart.

- Apply diffuse thermal and mixed PEC contact laws on the adaptive
  EMPIC fine clock. Save per-face heat, mechanical work and impulse and
  regenerate each contact from the accepted draw address on restart.

- Add synchronized opening and closing Coulomb halves to the native
  pencil hybrid. Preserve signed synchronous and carried work and separate
  stream domains across variable steps, repartition and restart.

- Deposit reflected Whitney paths in multirate adaptive Yee EMPIC.
  Bind specular or passive restitution events and their per-face impulse
  and work to each fine interval in the latest macro step.

- Support passive normal restitution for repeated contacts on a grounded
  solid torus. Record impulse, ideal and represented heat by facet and
  replay the latest flight on restart.

- Add scheduled uniform electron heating to implicit hybrid pressure with
  a fixed dose in every trial and separate source work on restart.

- Couple adaptive EMPIC trajectories on each finest interval to dyadic
  Maxwell field updates, with signed current work, Gauss checks and full
  latest-step replay on a fixed mesh.

- Allow strict event-free relativistic Yee trajectories inside a transverse
  conductive layer. Schema 28 retains the undamped opening for step replay.

- Compose relativistic Yee specular, proper-normal restitution and thermal
  contacts with transverse damping. Replay both damping halves, trajectory
  current, wall transfer and source work on restore.

- Drive the resident Metal PEC conductive layer with transverse current
  impulses. Track signed source work independently of damping and replay
  the latest impulse and field state.

- Match unequal-mass ion or electron populations with a common positive
  marker weight for resident Metal electrostatic Coulomb scattering. Replay
  the self and cross-species transfers separately.

- Bound total outgoing tensor heat flux across axial and diagonal links
  with one free-streaming allowance for each hot donor.

- Conduct heat across cold Open Hall fronts using axial and diagonal links
  for mesh-scaled diagonally dominant field-aligned tensors.

- Share a single annular Raycon trace across multiple ion receivers. Retain
  each population's pending energy and replay each endpoint kick on restore.

- Project quasineutral heat onto the stage magnetic field, optionally scale
  conductivity with temperature and limit flux using the hot donor. Restore
  replays the latest RK4 step with its original particles and fields.

- Add resident Metal electrostatic self Coulomb scattering with cell-keyed
  pairs, odd triplets, signed transfer diagnostics and device replay.

- Apply the hot-donor free-streaming limit to each internal face in the
  multidimensional Open Hall pressure update.

- Retrace annular Raycon heating from multiple live ion populations. Account
  for absorption outside the selected receiver and replay the opening profiles.

- Exchange heat across multidimensional Open Hall donor faces with a joint
  positivity bound and replayable directional heat receipts.

- Couple multidimensional cold-front pressure to serial Open Hall induction
  with a shared face gradient, pressure-work accounting and accepted-stage replay.

#### Hybrid models

- Periodic implicit hybrid: Newton-base Hall advection, constant Ohmic
  induction with paired electron Joule heating, and `subcycles=N`
  (power-of-two Boris substeps with orbit-averaged moments, checkpoint
  schemas 10–18). Conducting electrons add isotropic midpoint heat diffusion
  (schemas 19–24). An optional frozen-field Boris-chain right preconditioner
  can run with the Fourier blocks (schemas 25/26). Field-aligned conduction
  uses the trial magnetic midpoint in the coupled pressure residual with
  dedicated checkpoint schemas 27–34. The flux-limited closures evaluate
  saturation and optional Spitzer conductivity at every trial midpoint
  (schemas 35–42). [Implicit hybrid](docs/IMPLICIT_HYBRID.md)
- Serial collisional hybrid: opt-in two-sided synchronized Coulomb split
  `split=:coulomb_field_coulomb` with exact work receipts (checkpoint
  schema 6). [Collisional hybrid](docs/COLLISIONAL_HYBRID.md)
- Quasineutral inertial hybrid: constant-rate electron-ion friction per ion
  population with CIC ion recoil and Joule heating of adiabatic electrons
  (schema 2), plus optional Fourier heat conduction (schemas 3/4). Parallel
  and perpendicular drag coefficients use the stage magnetic field and preserve
  a paired force, work and Joule heat budget with endpoint replay (schemas 5/6). [Quasineutral inertia](docs/QUASINEUTRAL_INERTIAL_HYBRID.md)
- Open Hall: evolving pressure, independently scheduled ion inflow, affine
  prescribed heat, relaxing Robin bath temperatures, and saturated
  field-aligned electron heat `alpha*pe*sqrt(Θ/electron_mass)` (schemas
  19/20), finite-capacity Robin baths (21/22), and a volumetric thermostat
  with signed work (schema offset +32). Native MPI also owns thermostat profiles and signed
  work (+512). Native Open Hall also supports independent absorbing or
  specular ion faces with signed wall impulse and changed-layout restart
  (+1024). Serial Open Hall shares that exact boundary path and records
  latest and cumulative ion wall receipts (+128). Warm/cold pressure transport couples to serial open Hall PIC
  in planar geometry with singleton transverse axes (CIC schema 66, TSC 73).
  The same pressure stages support insulated scalar heat diffusion through
  cold nodes with exact face receipts and latest-interval replay (67/74).
  Finite-capacity Robin baths exchange heat in the same positive pressure
  stages and replay both the plasma and reservoir phase (85/86). A hot-donor
  free-streaming cap limits internal scalar conduction through cold nodes
  with the same positive update and bath accounting (schema offset +256).
  The standalone pressure step also adds positive donor
  stages and exact enthalpy work. [Open Hall](docs/OPEN_HALL_HYBRID.md) · [Evolving pressure](docs/OPEN_HALL_EVOLVING_PRESSURE.md)
- Adaptive Yee hybrid: field-aligned thermal transport and per-leaf
  subcycled electron heat diffusion via `electron_diffusion_substeps`
  (schemas 45–47), and independently scheduled base-cell heaters
  (schemas 48–50). The γ=2 electron-pressure option adds exact pressure work,
  conservative tracer remesh, scheduled heating, Ohmic heat and nodal
  temperature conduction (schemas 51–58). [Adaptive hybrid](docs/ADAPTIVE_YEE_HYBRID_PIC.md)
- Toroidal annulus: vertical axis, radial or vertical shell displacements,
  and signed triangular shaping with exact wall contacts (schema offset
  +5376),
  mixed radial wall policies, imported equilibrium pressure, nodal pressure
  reservoirs, finite pressure baths, and a canonical-Maxwellian ion load
  in an imported flux field with optional rotation and electrostatic potential
  (`load_toroidal_annulus_canonical!`). Raycon
  heating accepts a piecewise-linear launch-power envelope
  (`power_envelope`), a finite `launch_energy`, and calibrated retracing from
  accepted opening electron profiles. A calibrated Raycon channel can deposit
  energy in a selected ion population at the endpoint, with unapplied heat
  retained for later steps and the latest kick replayed at restart. A live
  trace can sample accepted quasineutral density and separate ion and electron
  temperatures (offset +10752). Raycon checks the represented Float64 mass,
  profile exponent and rate inputs before tracing. [Toroidal annulus](docs/TOROIDAL_ANNULUS_HYBRID.md) · [Raycon heat](docs/RAYCON_ANNULUS_HEATING.md)
- Slab gyrokinetic mirror pairs: `pair_collision_law=:mirror_thermal`
  relaxes parallel and perpendicular energy with the `B*par` Jacobian
  (schema 19). Independent mirror harmonics and phases use schema 20.
  Uniform electrostatic slabs can use Maxwellian finite-Larmor-radius
  polarization (schema 21). Adiabatic electrons admit signed gyrocentre
  charges with a positive total (schema 22). Reduced EM parallel pair
  exchange supports unequal finite rings with reciprocal root admission and
  signed work replay (schema 31). A selected cross-population channel also
  admits unequal charges, masses and weights (32). Ordered disjoint cross
  channels add independent rates, per-channel work and the same shared
  Ampère replay (33). [Slab gyrokinetics](docs/SLAB_GYROKINETIC.md)

- Native pencil hybrid accepts fixed anisotropic conductivity tensors with
  full pure and odd mixed Fourier symbols (checkpoint offset +22), or
  field-aligned conductivity from each stage magnetic field (+33).
  [Pencil hybrid](docs/DISTRIBUTED_HYBRID_IMPLEMENTATION.md)
- Native pencil collisional hybrid accepts variable intervals. Seeded ES, EM
  and hybrid draw collisions from Philox4x32-10 or SHA-256 and bind the choice
  at restart. [Global streams](docs/DISTRIBUTED_COLLISION_GLOBAL_STREAM.md)

#### Electromagnetic PIC and fields

- Implicit spectral EMPIC admits stationary charge-only populations on
  odd grids. They contribute to Gauss's law and remain outside the
  nonlinear velocity solve (schema 2). [Implicit EMPIC](docs/IMPLICIT_EM.md)

- Adaptive sourced Maxwell can refine and coarsen by exact leaf energy
  density, using its material-aware field and charge transfer. [Adaptive Maxwell](docs/ADAPTIVE_MAXWELL_SOURCED.md#remesh-a-completed-state)
- Full-time CIC/TSC EMPIC can set position and velocity tolerances per
  population. The controller, effectivity diagnostic and restart share
  those scales (controller schemas 6/7). [Error control](docs/EMPIC_COUPLED_ERROR_CONTROL.md)

- Nonrelativistic bounded Yee thermal plates accept a prescribed mean
  tangential emission velocity. The wall receipt splits transfer into
  mechanical work and reservoir-frame heat (schemas 23/24). [Yee walls](docs/YEE_TERMINAL_CAPTURE.md#independent-plate-laws)

- Serial 1D ADE PML accepts prescribed transverse current at the Ampère
  stage with separate signed source work and latest-work restart validation
  (schemas 3 and 4). [Yee PML](docs/YEE_PML.md)

- Controlled full-time collisional EMPIC supports an opening and closing
  Coulomb half step with ordered checkpoint replay (schemas 9/10). [Collisional EMPIC](docs/COLLISIONAL_EMPIC.md)

- Periodic compatible implicit Yee supports vacuum Maxwell right preconditioning
  with prefix-conditioned staggered symbols (checkpoint offset +32). [Implicit Yee](docs/IMPLICIT_YEE_EM.md)

- Compatible implicit Yee PIC: fixed uniform and nodal charge backgrounds,
  and grids whose stored length is not an exact multiple of the spacing,
  with cloud half-widths up to one period (schemas 10–17). Tensor grids
  also accept independent widths for each axis. [Implicit Yee](docs/IMPLICIT_YEE_EM.md)
- Finite-mass Yee electrons: combined tensor relaxation, an optional tensor
  heat-flux cap, and saturated scalar heat `electron_heat_flux_limit`
  (schema 15). Adiabatic scalar conduction accepts field-aligned and
  temperature-dependent conductivity, with or without saturation (16/17). [Electron fluid](docs/YEE_COLD_ELECTRON_FLUID.md)
- Coulomb EMPIC accepts fixed charge sources in every carried-half or
  endpoint policy. Synchronous carried-half supports fixed fast substeps and
  records their represented clock (schema 8). [Coulomb EMPIC](docs/COLLISIONAL_EMPIC.md)
- Coupled CIC/TSC EMPIC: detached temporal true-error and effectivity
  observation (`empic_error_effectivity`). [Coupled error control](docs/EMPIC_COUPLED_ERROR_CONTROL.md)
- `YeePML` accepts complex-frequency-shifted `kappa_peak`/`alpha_peak`
  faces (schema 2; classical configurations keep schema 1). [Yee PML](docs/YEE_PML.md)
- Bounded 1D3V Yee mixed plates accept a passive tangential restitution law
  (schema 16). [Bounded Yee walls](docs/YEE_TERMINAL_CAPTURE.md)
- Stationary reflecting plates (specular, restitution, multi-contact, rough
  and diffuse thermal) compose with the transverse conductive layer
  (schema 17). [Bounded Yee walls](docs/YEE_TERMINAL_CAPTURE.md)
- Bounded Yee accepts independent timed deterministic inflow per population
  and plate, with drift capture and conductive-layer composition (schema 18). [Bounded Yee walls](docs/YEE_TERMINAL_CAPTURE.md)
- Bounded Yee supports relativistic event-free motion (schema 19), lossless
  specular walls with signed wall momentum (20), and passive restitution
  with wall heat and rounding work (21), plus flux-weighted Maxwell–Jüttner
  thermal plates (22). [Bounded Yee walls](docs/YEE_TERMINAL_CAPTURE.md)
- Adaptive composite electrostatics can change multi-affine electrode voltages
  at completed steps and account for conductor work (schema 22). [Adaptive ES](docs/ADAPTIVE_COMPOSITE_ELECTROSTATIC.md)
- Adaptive Yee EM adds selectable absorbing faces. [Adaptive Yee](docs/ADAPTIVE_YEE_EMPIC.md)

#### Electrostatic PIC and ionization

- Axisymmetric solid toroidal electrostatics uses a P1 meridian mesh with
  one magnetic-axis vertex, conservative particle charge and an equipotential
  wall with signed surface reaction. [Solid torus Poisson](docs/TOROIDAL_SOLID_POISSON.md)

- Metal electrostatics applies a seeded velocity bath on device and records
  signed energy and momentum changes (schemas 3/4). [Metal electrostatics](docs/METAL_ELECTROSTATIC.md)

- Adaptive vacuum Maxwell supports level-dependent magnetic Hodge kicks with
  a common fine-clock Faraday drift. The symmetric split accounts for physical
  energy changes and endpoint rounding separately, and restores with latest
  macro-step replay. An optional prescribed charge-conserving current adds a
  signed work receipt and schema 2 replay. [Adaptive Maxwell](docs/ADAPTIVE_MAXWELL_VACUUM.md#level-dependent-time-stepping)

- The solid-axis toroidal electrostatic PIC mover couples grounded P1 fields
  to synchronous particle motion with carried exact axial angular momentum.
  Outward flights can reject the step or reflect at the polygon facets.
  Specular reflections retain separate rounding and contact bounds with
  latest-step replay (schema 2). [Solid torus](docs/TOROIDAL_SOLID_POISSON.md)

- Relativistic spectral EMPIC radiation drag supports stationary charge-only
  species and a fixed uniform background in staggered and full-time stepping
  (checkpoint schemas 1–6). [Radiating EMPIC](docs/RADIATING_EMPIC.md)

- Synchronous Coulomb–Verlet–Coulomb electrostatic PIC can retain exact
  stage work and replay the clock and latest accepted step (schema 3).
  [Collisional electrostatics](docs/COLLISIONAL_ELECTROSTATIC.md)
- Cartesian adaptive electrostatics derives patch ghost ownership from exact
  overlaps of current physical leaves and exposes conservative electric-field
  means across coarse/fine and periodic boundaries. [Adaptive electrostatics](docs/ADAPTIVE_COMPOSITE_ELECTROSTATIC.md)
- Cartesian adaptive electrostatics adds material, electrode and boundary
  changes with regrid work; the periodic variant accepts a prescribed
  uniform `harmonic_field` with exact path work, including time-profiled
  fields (schemas 20/21). [Adaptive electrostatics](docs/ADAPTIVE_COMPOSITE_ELECTROSTATIC.md) · [Periodic adaptive](docs/PERIODIC_ADAPTIVE_COMPOSITE_ELECTROSTATIC.md)
- Impact ionization supports finite-mass recoil from independently
  depleting streams and an evolving Maxwellian neutral bath (schemas 19/20).
  Optional constant (21/22) or scheduled (23/24) replenishment injects
  neutral weight, momentum and lab energy. A homogeneous residence sink
  removes those quantities proportionally (schemas 35–40). In D1–3,
  `neutral_cells` gives each cell its own finite cold stock and donor drift,
  with per-cell depletion and latest stochastic batch replay (25–28). An
  optional per-cell residence sink uses an exact accepted schedule clock and
  separately reports removed mass, momentum and lab energy (41–44). A
  scheduled per-cell feed makes fresh stock available before ionization and
  records the added moments independently (45–48). For a common drift,
  `neutral_cell_transport=:ballistic_periodic` remaps the stock by exact
  periodic cell overlap before local sources (49–52).
  [Ionization](docs/IONIZING_ELECTROSTATIC.md)

#### Distributed and GPU solvers

- Resident CUDA D1 hybrid supports quadratic polytropic electrons with CIC
  or TSC and variable leapfrog intervals (schemas 5 and 6). Diagnostics
  report exact energy from the stored pressure. [CUDA hybrid](docs/CUDA_HYBRID.md)

- Seeded native-pencil electrostatics can split collisions around the
  distributed Verlet map, with integer-time velocities, disjoint opening
  and closing draws, and exact stage work (schemas 18/20/21/22). [Native ES](docs/DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md)

- `with_active_distributed_fourier_grid` runs on the largest fitting MPI
  process grid within an oversubscribed communicator. Inactive parent ranks
  own no cells, and the scope releases its communicators at exit. [Distributed Fourier](docs/DISTRIBUTED_FOURIER_OPERATORS.md)

- Resident Metal D1 hybrid supports quadratic polytropic electron pressure
  for CIC and TSC with resistive and hyper-resistive terms and fixed or
  variable intervals (schemas 7–10). [Metal hybrid](docs/METAL_HYBRID.md)

- Resident Metal D1 PEC Yee vacuum supports graded conductive layers. Exact
  device energy reductions separate loss in both damping halves from the Yee
  step defect, and schema 3 replays the latest interval. [Metal vacuum](docs/METAL_MAXWELL_VACUUM.md)

- Resident Metal D1 Yee vacuum supports stationary PEC. The electric nodes
  retain exact zero wall traces and diagnostics report zero outward flux
  (checkpoint schema 2). [Metal vacuum](docs/METAL_MAXWELL_VACUUM.md)

- MPI/CUDA electrostatics supports a resident neutral velocity bath. Philox
  draws use global particle IDs and preserve their address across live
  rebalance and changed-rank restart (schemas 9–12). [MPI/CUDA ES](docs/CUDA_MPI_ELECTROSTATIC.md)

- Resident CUDA D1 stationary-PEC Yee vacuum can apply graded conductive
  damping. Exact device energy receipts separate both damping halves from
  the vacuum defect, and schema 3 replays the latest step. Optional nodal
  current impulses have a signed work receipt and replay in schema 4.
  [CUDA Yee](docs/CUDA_YEE_ELECTROMAGNETIC.md)
- Resident CUDA D1 vacuum Yee supports stationary PEC with bounded node
  and cell staggering (schema 2). [CUDA Yee](docs/CUDA_YEE_ELECTROMAGNETIC.md)

- Resident CUDA electrostatics adds a matched cross-species Coulomb channel
  for unequal physical masses at a common positive marker weight. Each
  population has its own signed transfer and replay receipt (schemas 7/8).
  [CUDA electrostatics](docs/CUDA_ELECTROSTATIC.md)

- Resident CUDA electrostatics supports equal-weight same-species elastic
  Coulomb scattering with signed transfer and on-device checkpoint replay
  (schemas 5/6). [CUDA electrostatics](docs/CUDA_ELECTROSTATIC.md)

- Vacuum Maxwell, electrostatic PIC, EMPIC and bare hybrid can transfer
  live state between compatible pencil layouts on the same ranks. Seeded
  collisional wrappers transfer their source phase as well. Stock ES/EM RNGs
  transfer on identical ownership and can explicitly reseed on changed layouts. An occupancy
  planner selects the process grid that minimizes peak marker load. [Distributed Maxwell](docs/DISTRIBUTED_MAXWELL_IMPLEMENTATION.md) · [Distributed ES](docs/DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md) · [Distributed EMPIC](docs/DISTRIBUTED_EMPIC_IMPLEMENTATION.md) · [Distributed hybrid](docs/DISTRIBUTED_HYBRID_IMPLEMENTATION.md)
- Native pencil PIC: variable collision intervals in ES and EM, global-cell
  collision streams, and restart across layouts. Stock-RNG checkpoints
  restore on a changed layout with
  `rng_redistribution=:sha256_destination_rank_reseed_v1`. [Native ES collisions](docs/DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md) · [Native EM collisions](docs/DISTRIBUTED_COLLISIONAL_EMPIC.md) · [Rank streams](docs/DISTRIBUTED_COLLISION_GLOBAL_STREAM.md)
- Native pencil hybrid: diagonal conduction, and ion-ion Coulomb collisions
  composed with every closure, resistivity and antenna. [Pencil hybrid](docs/DISTRIBUTED_HYBRID_IMPLEMENTATION.md) · [Native collisional hybrid](docs/DISTRIBUTED_COLLISIONAL_HYBRID.md)
- Native pencil EMPIC: charge-only fixed populations through `mobile`
  (schema 4). [Native EMPIC](docs/DISTRIBUTED_EMPIC_IMPLEMENTATION.md)
- Native mixed Hall PIC: heat and source phase kept through repartition, and
  an optional `max_levels` step-doubling controller (schemas 49–96). Native
  field-aligned heat accepts the serial free-streaming cap. Finite-capacity
  Robin baths couple to global ideal face heat at each RK4 stage. [Native Open Hall](docs/DISTRIBUTED_MIXED_HALL_PIC.md)
- Distributed Fourier grids: `staggered_shift`/`staggered_deriv` half-cell
  operators without a global gather. [Distributed Fourier operators](docs/DISTRIBUTED_FOURIER_OPERATORS.md)
- MPI/CUDA electrostatics: TSC coupling and occupancy-balanced slab
  rebalancing via `cuda_mpi_electrostatic_rebalance!` (schemas 5–8). Ranks
  send device-computed occupancy to rank zero before staging a remap.
  [MPI/CUDA electrostatics](docs/CUDA_MPI_ELECTROSTATIC.md)
- Resident CUDA and Metal Yee EM add TSC coupling and field-only vacuum
  Maxwell solvers. CUDA hybrid accepts a different interval each step
  (schemas 3/4). Metal hybrid adds resistive and hyper-resistive Ohm terms
  (fixed schemas 3/4, variable schemas 5/6). [CUDA Yee](docs/CUDA_YEE_ELECTROMAGNETIC.md) · [Metal Yee](docs/METAL_YEE_ELECTROMAGNETIC.md) · [CUDA hybrid](docs/CUDA_HYBRID.md) · [Metal hybrid](docs/METAL_HYBRID.md)
- Resident CUDA electrostatic PIC can apply a seeded neutral velocity bath
  after the field step and records its signed energy and momentum (schemas 3/4).
  [CUDA electrostatics](docs/CUDA_ELECTROSTATIC.md)
- An internal keyed Philox4x32-10 counter stream for device-side draws.
  [Device counter stream](docs/DEVICE_COUNTER_STREAM.md)

#### Validation and benchmarks

- Validation case 37 measures Langmuir and ion-acoustic Landau damping from
  production electrostatic PIC. All 964 checks pass.
  [Case 37](validation/37_production_electrostatic_kinetic_damping/README.md)
- TPS benchmark sources and generation scripts. [Paper benchmarks](benchmark/tps_papers/README.md)

### Fixed

- Material Yee records retain exact terminal contacts and check cumulative
  collector charge against retired particles. Implicit solvers check workspace
  ownership, solver counts, pressure work and field scales on their relevant paths.
- Periodic sources reject overlapping trial storage, impossible prior birth
  counts and legacy newborn batches without matching surviving primaries.

- Hybrid models with an algebraic electron closure and `η` or `ηH` pushed the ions
  with the whole electric field. The resistive part is friction between electrons
  and ions, whose recoil cancels it in the ion force. `HybridStepper`, its
  replicated MPI form, `CAMCLStepper` and the CUDA and Metal hybrid steppers now
  push the ions with `E − ηJ + ηH∇²J`, as the transport closures already did. The
  total momentum is conserved and the energy falls by the resistive loss alone.
  Resistive runs change; ideal runs keep every bit. Checkpoints of these resistive
  models also store the current, and older ones are refused.
- `step_shock!`, `step_leroy_shock!`, `step_shock2d!` and `step_shock3d!` refuse a magnetic substep in
  which RK4 makes resistive diffusion or the heat diffusion `κe` unstable. Before, the shortest wave
  grew until the fields were no longer finite.
- The exchange of heat between electrons and ions acts on each ion by drag and diffusion. Before, it
  scaled all velocities, so the ions got the right temperature but kept the shape of their
  distribution, and He++ in a plasma of protons cooled too slowly. Runs with this exchange change, and
  their older checkpoints are refused.
- The exchange of heat between electrons and ions no longer refuses steps close to equilibrium, where
  the rounding of the stored numbers can lower the entropy of a pair. A decrease beyond the proven
  effect of rounding is still refused. The entropy bounds in the report can therefore be negative.
- Ion species with different charges or velocities now have their own friction with the electrons,
  `−κ q_s² n_s (u_s − u_e)`, in the hybrid steppers on CPUs, MPI ranks, CUDA and Metal, in the
  implicit hybrid and in the axial open Hall model. Before, resistivity pushed all of them with the
  same field, so species that drift against each other felt no friction. Runs with one species keep
  every bit. Checkpoints of resistive runs with several species store the new fields, and older ones
  are refused. [Friction with several ion species](docs/EVOLVING_ELECTRONS.md#friction-with-several-ion-species)
- The two-sided split `split = :coulomb_field_coulomb` of the serial and the distributed collisional
  hybrid was only of first order in the time step. The scattered velocities were mapped back to the
  half level with the electric field before the collisions, but the next kick used the field after
  them. Both now use the field of the scattered velocities. Runs with this split change, and their
  older checkpoints are refused. [Two-sided split](docs/COLLISIONAL_HYBRID.md#two-sided-synchronized-split)
- `CollisionalHybridStepper` with `split = :coulomb_field_coulomb` and resistive electrons kept the
  friction of the opening collisions when it refused a step, so a retry started from a wrong force
  on the ions. A refused step now restores the friction too.
- `PerpShock` with `closure = :energy` advects the electron pressure with a limited upwind flux.
  Central differences made it oscillate at the ramp, which distorted shocks with little heat
  diffusion and destroyed them at high Mach numbers.
- The stored current and wall balances of `MaterialYeePIC` no longer get longer with every particle.
  Grid crossings and contacts enter them with 128 bits, and older checkpoints of this model are
  refused. A step takes about half as long. [Material Yee PIC](docs/MATERIAL_YEE_PIC.md#measurements)
- The shock models no longer push ions with the resistive field. Friction with the electrons cancels
  that force, and all Ohmic heat goes to the electrons. Shocks with resistivity change their results.
- Ring collisions of the electromagnetic gyrokinetic slab exchange every pair they draw. Before,
  weights with many digits had nearly all pairs refused, because their momentum cannot be stored
  exactly. The receipt now holds its rounding. Checkpoints of these laws use schemas 30 to 34,
  and older ones are refused. [Slab gyrokinetics](docs/SLAB_GYROKINETIC.md)
- Particles that reach a plate within a step no longer amplify the transverse waves of the bounded Yee
  model. Each arrival divided the Maxwell step, and steps of changing length make leapfrog unstable:
  a long open plasma without absorbing layers was destroyed. The waves now take one step, whatever
  arrives. Checkpoints of the drift-capture and open policies from before are refused.
  [Drift capture](docs/YEE_TERMINAL_CAPTURE.md)
- An open bounded Yee plasma no longer stops when the field at a plate holds back a slow particle that
  still arrives. The reservoir behind the open face supplies the missing energy and records it.
  [Open faces](docs/YEE_TERMINAL_CAPTURE.md)
- The limited electron heat flux of the distributed hybrid stays below its cap at any conductivity.
  Rounding could lift it above the cap before, and the step then ended with an error.
- The strain work of evolving gyrotropic electrons no longer gets longer with every step, in
  memory and in checkpoints. Each cell enters it with about 100 bits.
  [Gyrotropic electrons](docs/EVOLVING_GYROTROPIC_ELECTRONS.md)

- An ion of the adaptive Yee hybrid that turns back at a jump of the electric field no longer
  stops the run with "did not converge within its iteration limit". Its orbit equation is solved
  by a quasi-Newton iteration. Checkpoints name this solver, and older files are refused.
  [Orbit equation](docs/ADAPTIVE_MAXWELL_SOURCED.md)

- `integrate_ray` and `integrate_ray_amplitude` no longer end a ray because one trial step
  leaves the plasma. They shorten the step and end the ray with `:left_domain` only at the
  edge. [Ray tracing](docs/RAY_TRACING.md)

- The velocity bath, collisions, pair supply and photoionization of the Metal electrostatic
  model compile on Apple GPUs. Their kernels contained an LLVM intrinsic that the Metal
  compiler refuses. [Metal electrostatics](docs/METAL_ELECTROSTATIC.md)

- `YeeImpactLongitudinalPIC` accepts steps in which the field returns a particle to the left wall it
  has just left. A rounding check refused every such step.
  [Impact longitudinal Yee](docs/YEE_IMPACT_LONGITUDINAL.md)
- `YeeImpactLongitudinalPIC` and `YeeAbsorbingLongitudinalPIC` no longer refuse a step because
  a particle reaches a wall early in it. The default `max_root_refinements` is now
  `2precision(T)`; to load a checkpoint written with the former default, pass `precision(T)`.
  A contact time is accepted only once its bracket is narrow, since a wide one made later
  contacts of the same step impossible to resolve.

- `load_archive!` restores every model that `archive_run` writes. It had no method for the
  Hall-MHD, CAM-CL, electrostatic, vacuum Maxwell, collisional electrostatic, longitudinal
  Yee and absorbing Yee models, nor for separate electrons and ions.

- `velocity_histogram` and `phase_space_histogram` accept a single large value, such as a
  beam at 3e7 in `Float32`, where adding 1 to the lower bound does not change it. They failed
  with an `InexactError`. `crossing_time` finds a crossing between numbers whose product
  underflows or whose difference overflows.

- An overflow of the adiabatic electron pressure rate in a Newton trial of the implicit hybrid
  model shortens this trial, as it did with conduction. It ended the step with an error.

- The exact energy of a finite electron heat bath beside a planar open Hall donor model no
  longer needs more digits after every step, which made long runs slower and slower. Each heat
  term is truncated to 128 bits before its update and receipts. Both donor models repeat the
  last step when they load a file, so they refuse files with heat from earlier versions.

- `write_field` accepts an array without dimensions whose element is not a `Float64`.

- `memory_bytes` counts the stored weight of each particle. `load_uniform!` keeps
  every position below the excluded upper bound of its box, and `flux_speed`
  returns a positive speed for every random number when there is no drift.

- Exact product sums split a product into its rounded value and remainder only below
  `floatmax`. Rounding toward zero or downward rounds an overflowing product to `floatmax`,
  whose remainder is inexact, so such sums could be wrong in those modes. The triple sum no
  longer reads the floating-point mode for every product.

- Exact largest-difference scans compare every pair when subnormals may be flushed, since
  flushing can make unequal subnormal operands compare equal, and order two-sum pairs in the
  default mode. The multidimensional open Hall donor truncates each interior and bath heat
  term to 128 bits before its update and receipts. Its conduction and entropy sums stay
  short, and a cell can give all of its energy to cold neighbors in one step.

- Hosted MPI jobs with more ranks than cores set MPICH's progress throttle, so waiting
  ranks yield their core. An 8-rank `Allreduce` on a 4-core runner took 7.6 ms and now
  takes 9 µs, and the 8-rank mixed Hall controller tests finish in 14 minutes instead of
  exceeding their limit.

- Cold cells of the multidimensional open Hall donor pressure whose exact result is zero
  no longer count their neighbours' pressures in the error bound. They settle without
  exact arithmetic again, which a cell-count assertion had caught.

- Validation case 36 starts its oblique kinetic wave without free light waves and passes
  all 592 checks with its original gates.

- Checkpoints of resident CUDA implicit electrostatics can be saved and restored. Their
  storage check raised a `MethodError`.

- Round exact sums `a + b/sqrt(c)` correctly when the two terms have opposite
  signs. Wrong values could reach ion velocities heated by electron–ion cell
  drag, annulus thermal wall and ion RF velocities, and the kinetic energy of
  relativistic Yee captures. Rerun results that used these sources.
- Converge the cold Yee electron density where the velocity changes sign.
  Each face uses one donor velocity and a smooth momentum exchange.
  Pressureless checkpoints move to schema 18 and older ones are rejected.
- Bound the exact neutral stock in ionizing electrostatics. Residence exhaust
  and periodic transport round each transfer to 128 bits and keep exact
  totals. Checkpoints saved with these options under `_v1` policies are
  rejected.
- Check for absent scalar inventory and missing cell histories directly
  in ionizing electrostatics. Separate the triangular and circular annulus
  normal polynomials so only the applicable one enters the contact closure.

- Admit particles on a reflecting PEC face in both phases of adaptive
  multirate EMPIC restart. Periodic coordinates still use the half-open box.

- Validate Open Hall tensor links separately from grid arrays. Accumulate
  scalar and tensor heat at the actual endpoints of each link, preserving
  diagonal and periodic directions in diagnostics.

- Require matching Open Hall heat and bath history types. Check the centered
  conductivity and planar pressure result before reading stage data.

- Normalize bounded positive BigInt whistler step counts before packet
  initialization so they use the same evolution kernel as machine integers.

- Accept named collisional electrostatic configurations during MPI agreement
  and preserve the fixed EMPIC endpoint error on attempted Coulomb updates.
  Tighten internal state types and guard optional checkpoint and stage data.

- Step preflight rejects positive intervals that round to an unchanged clock,
  including individual electromagnetic substeps.
- The periodic electrostatic field keeps the digits of a small density
  variation on a large uniform density or background.
- Periodic Poisson, Gauss and EMPIC current correction recover from
  range-sensitive transforms through scaled bands. Coupled controller schema 5
  opts into this range while schema 4 retains its work-replay policy. [EMPIC species](docs/EMPIC_SPECIES_IMPLEMENTATION.md)
- BigFloat radiation attenuation encloses the exponential with integer
  arithmetic, avoiding MPFR’s shared transcendental cache on this path. [Defect tracker](docs/DEEP_DEBUG_TRACKER.md)

### Changed

- [Annular wall flights](docs/TOROIDAL_ANNULUS_HYBRID.md#rotating-wall-cost-and-reproducibility)
  process independent marker ranges on shared-memory threads and combine
  contact histories in order. Exact sign and wall-work calculations now
  cancel common factors before reducing large rational values.

- Steps with heat exchange between electrons and ions are 13 to 22 times as fast, and steps with the
  two-sided collision split about 15 times.
- The distributed collisional models with a `collision_seed` draw their random numbers from the Philox
  generator. They hashed with SHA-256 before, which took 63% of the time of a two-sided electrostatic
  step in a profile. Seeded runs change. To continue a file saved with the old default, or to use more
  than `2^32-1` cells or steps, pass `collision_stream = :sha256_cell_channel_counter_v1`. Without a
  seed, `collision_stream` is now refused.
  [Choice of the generator](docs/DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#choice-of-the-generator)
- The open Hall models, serial and distributed, choose the magnetic penalty at an inflow
  themselves. `sat_speeds` was zero by default, and waves then grew at a face where plasma enters.
  The default is now the mean inward drift of the sources, and an inflow into a supplied field needs
  `targets`. An explicit `sat_speeds` works as before. The same holds with resistivity or electron
  inertia, where the serial model refused every penalty. To continue an older run with an inflow,
  set `sat_speeds = (0, 0)`.
- A step of the serial hybrid model with spectral heat conduction is 70 to 210 times faster. Its
  conduction now starts from temperature differences that are rounded once, so results differ in
  the last digits, and checkpoints with the earlier `conduction_preparation` are refused.
- Models that round each formula once are faster, because they use exact fractions only where a
  rounding is uncertain. A step of the implicit hybrid is 25 times faster. Its preconditioners
  `:hall` and `:hall_advection` now follow the fields of every cell, which saves a half to three
  quarters of the linear iterations. Checkpoints with the earlier preconditioners are refused. A
  step of the distributed hybrid is 4 to 50 times faster with evolving pressure, depending on the
  electrons.
  The hybrid model of the solid torus is about 100 times faster and its electrostatic model
  14 times. Slab gyrokinetics is 6 times faster because its gather no longer allocates memory for
  each marker. The quasineutral inertial hybrid is 6 times faster, the toroidal guiding centre
  9 times, the implicit Yee model 30 times, adaptive Yee particles 2.7 times and the static
  composite model 1.9 times. Heat conduction limited on faces is 6 times faster with one
  conductivity and 600 times with separate ones along and across the field, on 256 cells.
  Particles between Yee plates are 11 to 20 times faster, and 7 times in the longitudinal model.
  That model is another 3.5 times faster with plates that absorb or reflect, and twice as fast in
  steps with a contact. A step between conducting layers is 30 times faster. Its losses per face
  now split overlapping layers by rounded shares, and checkpoints with the earlier split are refused.
  With 4096 markers between open plates a step is another 3 times faster. A step with absorbing
  layers takes about a third of its earlier time and a quarter of its allocations.
  All of them except the solid torus gave the same bits before and after. Checkpoints of the
  solid-torus models from earlier versions are refused.
  [Defect tracker](docs/DEEP_DEBUG_TRACKER.md)

- The package solves linear systems with its own conjugate gradients and restarted GMRES and no
  longer depends on Krylov.jl. All models give the same bits as before, and a process that loads
  the package needs 28 MB less memory.

- A step of `AdaptiveYeeHybridPIC` is 9 times faster on 8 cells, 30 times faster with a refined
  corner and 18 times faster on 64 cells, and it allocates about a tenth of the memory. The exact
  sums and solutions use integers over one common denominator.

- A step of the toroidal annulus hybrid is 8 times faster with a circular section and 31 times
  faster with a shaped one in Float64, with the same results bit for bit. It makes the metric
  once per step and uses exact fractions only where a rounding is uncertain.

- The test suite is new. Its files follow the directories of `src`, compare with independent
  expected values and run on eight hosted jobs, which takes 7 to 11 minutes instead of 95.
  Tests on Metal and CUDA devices and seeded faults have workflows of their own.
  [Test guide](test/README.md), [hosted verification](docs/CI.md)

- The compression of an oblique or perpendicular shock is bisected down to neighboring numbers.

- The adaptive composite electrostatic model no longer reads files of format 10.
  [Adaptive composite electrostatics](docs/ADAPTIVE_COMPOSITE_ELECTROSTATIC.md)

- The distributed models share one implementation of each checkpoint check and one restore,
  which reads any saved layout. A model no longer checks its own private arrays before
  every step. Checkpoints of the distributed vacuum Maxwell model record the cells of
  every rank (schema 2), and schema 1 is no longer read.
  [Distributed Maxwell](docs/DISTRIBUTED_MAXWELL_IMPLEMENTATION.md)

- `mpi_compute_moments!`, `mpi_init!` and `mpi_step!` no longer accept `gpu_status`. They only
  work with host arrays and never used it, but they asked the MPI library for it in every call.

- The sheared periodic hybrid model no longer checks its own private arrays before every step
  and at every restart. `ShearedHybridFieldReport` lost the field `source_risk`, which was
  always false, so its checkpoints have schema 2, and schema 1 is no longer read.
  [Periodic shear](docs/SHEARED_PERIODIC_HYBRID.md)

- The slab gyrokinetic model has one type for all collision laws. Switching on a law no longer
  compiles the whole solver again.

- The first particle kick compiles about 7 seconds faster and the first relativistic one about 24
  seconds faster. One set of accuracy checks and the certificates for whole relativistic batches
  are gone, because the remaining checks admit the same kicks. A kick with a gathered field takes
  80 instead of 105 ns per particle. Kicks with numbers near the ends of the `Float32` or `Float64`
  range are always computed exactly, which can take three times as long as before.
  [CPU Boris accuracy](docs/BORIS_ACCURACY_IMPLEMENTATION.md)

- Radiation damping returns a zero velocity beyond an optical depth of 354, where the factor is
  below 2^-350.
  [Radiation force](docs/RADIATION_FORCE_SPAN_PLAN.md)

- Saving and restoring a model compiles less, because the checks of a record are compiled once
  and not again for the types of every record. In hosted runs, the restart tests of the
  electromagnetic gyrokinetic model fell from 28 to 14 seconds.

- `operators_match` is gone. It compared `SpectralOperators.deriv!` with itself, because this
  package only re-exports that function.

- `load_mpi_checkpoint!` of the replicated hybrid model reads only the current format with
  generation directories. The flat files of schema 1 are no longer read.

- Exact tie decisions and sums without rationals, with the same results: RK4 stages that
  round to a tie use an error-free expansion, exact product sums take normal products as
  two 32-bit digits, and the native rounding check reads the x86 control register once.

- Pencil models gather fields and deposit moments through one dense block per rank and
  send each remote node once.

- An open Hall step computes each isothermal logarithm bound once for its four energy
  intervals, and forms each state's energy terms once for both energies and their change.

- An open Hall step reuses the previous endpoint's isothermal energy terms and logarithm
  bounds when its opening densities are the same, and sums each density's terms as dyadic
  integers. It forms the energy change with in-place integer sums, and the ion advance
  returns one concrete type, so an interior flight's result is not boxed. A stored float
  becomes a rational without a greatest common divisor. On a 33×16 Float64 grid a step
  takes 0.34% of the exact baseline's time instead of 0.57%, and allocates 673 bytes per
  ion instead of 1628. The exact annulus step is 7.2 times faster than its baseline instead
  of 5.15, and the sheared step 31.7 times instead of 29. The mixed Hall projection, rate
  checks and open Hall field ledgers reuse workspace-owned exact product sums, and the
  particle-ID uniqueness check reuses a workspace set. On the same-job comparison at
  `c52eb616`, the 33×16 Float64 step allocates 569 bytes per ion instead of 676 at
  `71b68983`, and the other three grids and types allocate 533–589 bytes per ion instead of
  636–675; step times stay at 0.31–0.81% of their same-job exact baselines. Isothermal
  logarithm bounds call MPFR directly at explicit precision and rounding, without a scoped
  setting or closure.

- An annulus step whose interval and RF gain equal the previous step's takes its readiness
  evaluation as the first RK stage.

- The certified moment deposit keeps its weight product in one binding, so the closure that
  reads it no longer boxes it. On a 33×16 Float64 grid open Hall moments take 0.50 µs per
  ion instead of 1.33, against 1.12 for the exact baseline, and a whole step takes 3.0 µs
  per ion instead of 4.4. The sheared exact step is 29 times faster than its baseline and
  the annulus step 5.15 times.

- The toroidal annulus rounds its moments from certified double-double sums, builds its
  ring geometry and node frames once per field preparation, and sums particle power
  exactly per species.

- The extended mixed Hall pencil tests run as three groups: fields, controller and
  boundaries.

- The open Hall step-doubling controllers, serial and distributed, evaluate the first
  rate of a segment once and reuse the first half step of a rejected level. Accepted
  states and receipts are unchanged, and `rhs_evaluations` is smaller.

- Physical-pencil checkpoints write particles without copying them first, and each
  rank hashes its own file. Saved layouts and schemas are unchanged.

- Isothermal energy, polytropic power and electron-ion entropy bounds take each
  logarithm once from a correctly rounded value on a common denominator, in place of
  a rational series. The enclosures are narrower, so open Hall checkpoints with
  isothermal current inertia and electron-ion exchange receipts written before this
  change no longer match their replay.
- Periodic shear rates, slopes and divergence maxima, and the annular RK stages,
  use certified double-double arithmetic and typed loops with unchanged results.
- Multidimensional open Hall donor pressure advances each cell in double-double
  arithmetic with an error bound, and sums its work in fixed integer limbs. Results
  and ledgers are unchanged; rationals remain only where the bound cannot decide.
- The open Hall pressure flux and rate, serial and distributed, use certified
  double-double arithmetic, also at x faces without a bath and with a thermostat.
  Stored values are unchanged.
- Open Hall conduction, serial and distributed, stores each edge transfer as a pair of
  Float64 numbers and sums the pairs exactly. Robin heat terms round to 128 bits.
  Receipts no longer grow with the grid and the number of steps.
- Quasineutral, adaptive Yee and capped pencil conduction round each entropy term
  before the exact sum too. Restart replays the quasineutral receipt exactly, so
  conducting quasineutral checkpoints from earlier commits are rejected.
- The distributed mixed Hall controller tries a smaller step after a failed
  projection, nonpositive electron pressure or grid-range overflow, like the
  serial controller. It previously rejected the whole step.

- Sum exact kinetic energy, momentum and the implicit and sheared hybrid work
  reports in fixed storage instead of one rational per marker. Results are unchanged.

- Open Hall ion steps, serial and distributed, sum kick work and particle totals in
  fixed integer limbs, advance interior ions with one fused operation per coordinate
  and gather fields in double-double arithmetic. Exact rational arithmetic remains for
  wall contacts and for the rare sums whose rounding is uncertain. The gather is shared
  with the sheared and annulus hybrids. Results are unchanged bit for bit.

- Open Hall, periodic shear and physical-pencil deposits sum moments in double-double
  arithmetic and round each density once. A grid point uses integer sums if its rounding
  is uncertain, and a pencil deposit then repeats on every rank. RK combinations and the
  open Hall step controller also use rationals only where native bounds cannot decide.
  Mixed Hall work ledgers and projection checks sum in fixed integer limbs.
  Stored results keep their bits.
- CPU Boris kicks (with or without relativity), leapfrog priming and the hybrid
  endpoint predictor no longer send every particle to the slow checks when the
  whole-batch accuracy bound fails, as it does for most thermal populations. Each
  particle is first admitted from the first-order rounding error of its native
  result. Results are unchanged bit for bit.
  [CPU Boris accuracy](docs/BORIS_ACCURACY_IMPLEMENTATION.md)

- The serial and distributed mixed Hall projections solve each transverse Fourier mode
  directly instead of iterating. Their `maxiter` keyword and the solver fields of their
  reports are gone. [Mixed Hall operators](docs/MIXED_HALL_OPERATORS.md)
- The 3-D shock Crank–Nicolson solve caches its spectrum and transverse FFT
  plans in the workspace. [Shock CN](docs/SHOCK_CN.md)
- `SpectralOperators` resolves from the General registry (compat `0.1.10`).
- The minimum Julia version is now 1.13. CI runs on the latest stable Julia
  1.x release. [CI guide](docs/CI.md)
- The tests of the distributed models run on 4 MPI ranks. A single workflow
  starts any benchmark by its name.
- Documentation was consolidated: stale plans, run logs and the detailed
  pre-December 2026 changelog were removed; git history keeps them.
  [Documentation map](docs/DOCUMENTATION_MAP.md)
- Checkpoint readers preserve documented migrations for EMPIC collections,
  adaptive open Yee EMPIC, implicit Yee EMPIC, CUDA hybrid, MPI/CUDA
  electrostatics and Metal hybrid. The matching policies and accepted
  versions are recorded in the model guides. [Support matrix](docs/OPENCODE_SUPPORT_MATRIX.md)

## [0.1.0]

First tagged release: a dimension-parametric (1D3V/2D3V/3D3V) hybrid PIC
solver with kinetic ions, massless fluid electrons and spectral fields in
Ω_ci-normalized units, with no global mutable state.

- Spectral operators: `FourierGrid`, `deriv!`, `gradient!`, `divergence!`,
  `curl!`, `laplacian!`, `project_divfree!`; `SBP1D` for mixed FD-x/spectral-y.
- Particles: `ParticleSet`, loaders (`load_uniform!`, `load_maxwellian!`, …),
  Boris push, periodic/reflecting/absorbing boundaries, `NGP`/`CIC`/`TSC`
  deposition and moment kernels.
- Hybrid core: `IsothermalElectrons`, `PolytropicElectrons`, `HybridModel`,
  `HybridStepper` (`init!`/`step!`), generalized Ohm's law and energy
  diagnostics; whistler/Alfvén dispersion test.
- Shocks: `rankine_hugoniot`, `PerpShock`, face injection (`inject_face_1d!`).
- Companions: `Electrostatic1D`, `kdv_soliton`/`kdv_solve`, spectra and
  phase-space diagnostics, `SyntheticProbe`, particle sorting and smoothing.
- I/O: `save_checkpoint`/`load_checkpoint!`, `save_run`/`load_run`,
  `RunMetadata`, `PlasmaUnits` normalization.

[Unreleased]: https://github.com/jake-w-liu/HybridPlasmaPIC.jl/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/jake-w-liu/HybridPlasmaPIC.jl/releases/tag/v0.1.0
