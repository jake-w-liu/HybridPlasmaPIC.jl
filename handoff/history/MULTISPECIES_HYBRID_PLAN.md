# Multispecies hybrid evolution

Historical record for the revisions and runs identified below. See the
[package tracker](../../docs/OPENCODE_PACKAGE_STATUS.md) for current status.

Status: serial core evolution, collection restart and conservation diagnostics
verified on Julia 1.12.7 and 1.13.1. MPI collection evolution is pushed as
`ac88424`, and collective scalar restore preflight as `230fd58`. Distributed
collection restart and failure-preserving publication are now verified; see the
[checkpoint plan](MPI_CHECKPOINT_PLAN.md). An exactly conservative coupled
integrator remains open.

## Verified gap

`compute_moments_multi!` in `src/models/hybrid_pic.jl` already deposits charge
density and charge-weighted velocity from several ion populations. The public
`HybridStepper` and `CAMCLStepper` initialization and stepping methods accept
one `ParticleSet`. A capability check at `c76e39c` on Julia 1.13.1 confirmed that
the collection calls have no applicable method; log:
`/tmp/hybrid-multispecies-capability-baseline.log`.

## Contract and ownership

- Add collection overloads to `init!`, `step!`, `init_camcl!`, and `step_camcl!`
  for `AbstractVector{<:ParticleSet{D,T}}`. Each population retains its own
  charge, mass, weights, identity, and storage. All use the stepper's shared
  grid, shape, closure, electromagnetic fields, and timestep history.
- Use the existing quasineutral moment definition:
  `n_e = sum(q_s*n_s)` and `u_i = sum(q_s*n_s*u_s)/max(n_e,nfloor)`.
  Apply the density floor after summing populations. Push each population with
  its own `q_s/m_s`.
- The collection interface represents positive ions; validate positive finite
  charge and mass before mutation. CPU IEEE movers retain those original factors
  when the derived quotient overflows or underflows; actual moment, field and
  output limits remain separate checks. Full-model range and restart regressions
  for this admission update await GitHub CI. The collection restart essentials
  now explicitly accept saved finite factors whose quotient overflows or rounds
  to zero, and retain complete no-mutation checks for nonfinite factors. These
  restore controls preserve saved fields; they do not assert that an arbitrary
  extreme state can advance. Validate
  every population's array lengths, axes, finite phase space, nonnegative
  weights, and independent storage before advancing any population. Keep
  existing single-population behavior compatible.
- Retain the documented staggered velocity and integer position/field levels.
  Midpoint moments must include every population before magnetic advancement.
  The final velocity predictor must use the same carried fields for every
  population before their combined moments produce the next carried field.
- Empty populations and a typed empty collection deposit zero moments and
  retain the existing density-floor treatment. A zero timestep remains a
  no-op. Populations must share a time level; call initialization again when
  introducing newly loaded physical velocities into an existing run.
- Preserve CAM-CL's persistent magnetic copies and existing closure restriction.
  Do not label the existing predictor algorithm an exact implementation of
  every step of the Matthews paper.
- Preserve the existing explicit predictor/Boris integration contract. It does
  not solve the coupled midpoint current implicitly. Uniform multispecies
  momentum therefore has discretization error: require agreement with the
  discrete Lorentz force balance and second-order convergence to the conserved
  continuum momentum, rather than claiming exact discrete conservation.

## Implementation plan

1. Extract the shared raw charge-moment accumulation and normalization from
   `compute_moments_multi!`, keeping its current public scratch arguments.
   Reuse those operations in collection stepping.
2. Extract the existing particle gather/prime/kick/drift/midpoint operation so
   scalar and collection paths use the same kernel. Reuse the stepper's
   particle buffers at the total particle count; contiguous views select each
   population's workspace. Do not concatenate or copy population state.
3. Reuse existing grid buffers according to their lifetime: midpoint totals
   reside in `fn/fui`; per-population deposits use public moment arrays. After
   the magnetic subcycle, `fn/fui` are available as deposition scratch for
   integer and predictor moments. Keep final field integration canonical.
4. Extend checkpoint/archive capture, validation and restore to preserve the
   ordered collection, its per-population parameters and all persistent
   integrator state. Validate every destination before changing any one of
   them. Reuse single-population serialization helpers.
5. Add an executable two-ion example, public API documentation, independent
   physics tests, and a reproducible allocation/runtime benchmark. Update the
   main audit tracker and push each verified implementation slice to `main`.

The MPI collection interface is a separate follow-on: its deposition must
reduce the total charge moments across ranks before normalization, and migrate
each population without losing species identity. GPU and nonperiodic paths
remain separately tracked capabilities.

## Acceptance checks

- One proton population supplied as a collection agrees with the scalar path
  for both integrators, all shapes, Float32/64 and 1D–3D. Compare the old scalar
  implementation against the extracted kernel for fixed and changing steps.
- Uniform two-ion relaxation in a constant magnetic field has an independent
  analytic oracle. With `a_s=q_s*n_s/n_e`, the relative velocity obeys
  `d(v_1-v_2)/dt = (a_2*q_1/m_1+a_1*q_2/m_2)*(v_1-v_2) × B`;
  mass-weighted momentum is constant. Check the staggered velocity time,
  integrated positions, timestep refinement and unequal charge/mass/density.
  Separately compare each Boris step with an independently derived Cayley
  matrix and its discrete momentum balance. The initial exact-momentum test
  failed; `/tmp/hybrid-multispecies-momentum-probe2.log` verifies the observed
  second-step change against that matrix (21 assertions). Halving dt reduces
  its local momentum defect by approximately eight, as a second-order scheme
  requires. This evidence determines the conservation acceptance criterion;
  exact conservation would require a different coupled integrator.
- Build the linear transverse multispecies wave matrix directly from the
  Lorentz force, Ampere, Ohm and Faraday equations. Compare small-amplitude
  evolution and temporal convergence with its matrix exponential, including
  field subcycles and changing steps.
- Check stationary pressure-balanced/drifting cases and species-order
  equivalence within roundoff. Exercise empty populations, different counts,
  writable views and population-count changes.
- Reject malformed later populations, invalid charge/mass, aliasing and clock
  overflow before changing earlier populations, fields or clock. Check zero
  timestep and existing CAM-CL closure restrictions.
- Compare uninterrupted and restored multi-ion runs exactly, including changed
  timesteps/subcycles, externally changed magnetic fields, malformed archives,
  independent views and incompatible destinations.
- Run focused regression suites, JET/Aqua/format checks, and full package suites
  on Julia 1.12.7 and latest stable Julia. Measure warmed allocations and cost
  for realistic unequal population sizes; do not claim a speedup without data.

Wrong implementations these checks must reject include using number-weighted
velocity, flooring each population before summation, reusing the first species'
charge-to-mass ratio, advancing fields separately for each population, and
recomputing the predictor field partway through the population loop.

## Conservation diagnostics acceptance

The baseline runtime capability probe found that `kinetic_energy`, `energy_budget`
and `momentum_budget` did not accept collections, while `total_momentum` failed
on a typed empty vector (`/tmp/hybrid-multispecies-diagnostic-gap.log`).

Extend the existing budget methods to accept the same typed particle collection,
sum ion kinetic energy and momentum using each population's mass and weights,
and include each shared field/electron energy reservoir exactly once. Empty
collections with a known particle precision contribute a typed zero; preserve
the existing heterogeneous nonempty momentum reduction. Verify Float32/64,
1D–3D, unequal particle weights/masses, views, empty collections, all electron
closures and finite electron inertia against direct independent sums.

Implementation now passes 1,098 diagnostic/regression assertions on each Julia
version. The canonical budget methods share their scalar field/closure path;
only the particle reduction changes for collections. Warmed Float32/64 particle
energy and momentum reductions allocate zero bytes in 1D–3D.

## MPI collection implementation

Capability checks at `67f01b7` on Julia 1.13.1 found no applicable collection
methods for MPI moments, initialization, stepping or checkpoint save/load
(`/tmp/hybrid-multispecies-mpi-capability-baseline.log`). Evolution and distributed
collection restart now use the existing ordered records and canonical kernels.

The evolution slice extracts the raw integer, midpoint and predictor moment
stages from the canonical serial integrator. Serial callers normalize those
moments directly; MPI callers first sum them over ranks. This keeps one particle
push and one predictor algorithm. Collection MPI calls require the same ordered
charge/mass descriptors and timestep phase on every rank. Validate local input
errors collectively before mutation, retaining the originating rank's exception
and reporting failure on the other ranks. A narrow catch at this collective
boundary handles only expected argument/dimension validation errors; failures
remain failures and never return a success value.

Empty rank-local populations are valid, including a globally empty typed
collection. Migration invokes the existing species transport in order, retaining
particle IDs, tags and weights. Its mutable storage contract requires ordinary
Vector components; views remain usable with migration disabled. Grid, closure
and replicated field consistency retain the existing MPI caller contract.

Acceptance includes independent charge/velocity sums with the density floor
applied after all populations and ranks, scalar before/after state comparisons,
serial agreement for Float32/64 in 1D–3D with all shapes and electron closures,
changing timesteps and subcycles, rank-local empties, species-preserving migration,
and malformed inputs on only one rank. Real 2/4/8-rank tests must reject population
count, order, phase and timestep mismatches without hanging or mutating state.
Incorrect patches that normalize locally, use the first species' charge/mass,
or predict later species with an already updated electric field must fail.

An initial implementation review reproduced a work-buffer alias hazard: using
one population's weights as deposition scratch changed weights from 0.4 to 9.6
and returned bulk velocity (2, 6, 24) instead of (2, 3, 4)
(`/tmp/hybrid-mpi-collection-work-alias-probe.log`). The new public collection
moment boundary rejects output/scratch/particle overlap collectively before
mutation. The analogous existing scalar/multispecies serial scratch contract
has now failed the same independent reproduction in `momentum!`,
`compute_moments!` and `compute_moments_multi!`: weights become 9.6 and both
bulk-velocity APIs return (2, 6, 24). Evidence:
`/tmp/hybrid-serial-moment-alias-probe.log`. The shared serial/MPI moment repair now validates
buffers before density/output mutation, including callers that accept several
scratch arrays, and retains independent writable views and existing allocation
gates. Both Julia version gates pass; see
[MOMENT_STORAGE_PLAN.md](../../docs/MOMENT_STORAGE_PLAN.md).

The raw-moment extraction initially bypassed the MPI floor conversion guard.
With a Float32 grid, model floors `1e-100` and `1e100` previously rejected but
the candidate accepted them (the smaller floor produced nonfinite fields).
Evidence: `/tmp/hybrid-mpi-floor-review-0.log` and `-1.log`. Restore the guard
before initialization/step mutation, collectively for collections. Regression
tests cover both APIs, scalar populations, and a malformed floor on one rank.

## Distributed collection restart

Use the existing ordered checkpoint records and shared Hybrid restore path.
Separate restore preflight from mutation so MPI can validate every rank's
payload and destination before any rank resizes buffers or copies state. A
two-rank baseline reproduction on Julia 1.13.1 showed the scalar loader changing
rank 0 while rank 1 rejected a non-resizable view destination
(`/tmp/hybrid-mpi-restore-collective-probe.log`). Collective restore must instead
report the failure on both ranks and leave both destinations unchanged. That
preflight repair is pushed as `230fd58`, with both-version two-rank fault and
continuation tests. The ordered collection extension and generation-based save
protocol are now verified on both Julia versions; see
[MPI_CHECKPOINT_PLAN.md](MPI_CHECKPOINT_PLAN.md) for evidence and limitations.

Save must validate ordered populations and integrator phase on every rank
before writing. Publish the manifest only after all rank files succeed, and
retain the previous usable checkpoint if a rank fails while replacing it.
Expected filesystem/deserialization failures need a collective error boundary
that preserves the originating error. Acceptance includes scalar compatibility,
ordered collection continuation with changing dt/subcycles and migration,
empty local populations, writable views, one-rank malformed payloads or
destinations, and failed save/retry behavior on both supported Julia versions.
The final real two-rank tests exercise those cases on Julia 1.12.7 and 1.13.1,
including failed replacement, cleanup errors and schema 1 compatibility.
