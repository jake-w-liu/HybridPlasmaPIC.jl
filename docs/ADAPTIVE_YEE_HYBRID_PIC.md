# Persistent adaptive Yee hybrid PIC

`AdaptiveYeeHybridPIC(mesh, magnetic, ions, nq; dt, edge_atol, face_atol,
position_atol, velocity_atol, max_iterations, max_orbit_iterations)`
owns the completed state of the
[coupled adaptive Hall and ion step](ADAPTIVE_YEE_HYBRID_STEP.md).
The mesh is fully periodic and remains fixed. The closure uses normalized
unit magnetic permeability. Supply a strictly positive fixed ion charge
density as a scalar or a vector in canonical leaf order. To recompute
density during each coupled solve, pass
[`AdaptiveYeePathIonDensity(background)`](ADAPTIVE_YEE_PATH_ION_DENSITY.md).
That policy uses the accepted ion trajectories to accumulate exact
charge weighted by each leaf's fraction of the interval. It divides by the
leaf volume and adds the specified positive background.
Ion records, face fluxes and solve controls follow the coupled step's
admission rules. The constructor starts at time and step zero with a
stationary nodal deposit, zero applied electric field and an empty receipt.

`step!(model)` advances at the configured positive represented duration
`model.dt`. An explicit `step!(model, dt)` checks that a positive interval
represents the same duration. A zero interval, including signed zero,
preserves the previous accepted fields, clock, current and receipt. Successful
positive steps replace one complete phase after the original coupled checks,
including agreement of the new initial nodal charge with the previously
accepted charge. If the solve or clock cannot advance, the accepted state
remains available for inspection or retry.

`adaptive_yee_hybrid_state(model)` returns detached copies of the clock,
fixed duration, exact face fluxes, stored applied electric edge field and
ordered ion records. It also returns the latest lifted `paths`,
`current` with both nodal charge vectors and the integrated edge impulse,
and the signed work `receipt`. With path density, the snapshot includes
the exact `live_leaf_charge` and the `ion_charge_density` used by the
accepted Hall solve. The clock uses repeated additions in the
mesh precision. The model serializes operation ownership across stepping,
inspection and checkpoint IO. An overlapping operation raises an error.

## Checkpoint and continuation

`save_checkpoint(path, model)` uses the package's atomic raw checkpoint
writer. Schema 1 stores the fixed-profile configuration. Schema 2 binds
the path-density background and stores both accepted density vectors.
Construct a target with the same mesh precision, canonical hierarchy,
density configuration, represented fixed interval, and all six solve
controls. Then call `load_checkpoint!(target, path)`. The
target can start with zero magnetic flux and an empty ion vector. Its
accepted state is replaced only after validation of the incoming phase.

The checkpoint stores the latest accepted phase and the preceding magnetic
and ion input to that step. Before publishing a restore, the reader checks
the complete configuration and field types and reproduces the saved clock
from its represented duration and step count. For a positive completed
step, it reruns the original coupled solve from the preceding input.
The saved magnetic curl increment, applied electric field, stored ion
endpoints, exact lifted trajectories, deposited current and signed work
receipt must match that replay. Schema 2 also checks positivity, the
leaf charge-to-density conversion, and exact agreement of total
residence charge with the nodal deposit before solving the replay.
The original nodal continuity,
magnetic divergence and work gates run again during replay. An initial
checkpoint is verified through the canonical zero-step deposit. Save
performs the same validation before the file is published.

The format retains one transition of evidence. A continuation advances
from the restored accepted state without a startup kick or a field refresh.

Use `archive_run(path, model; rng_seed)` to add run provenance and the
schema-4 archive checksum to the same model payload. The archive
stores exact rationals in Julia's serialized state. `load_archive(path)`
verifies the archive and returns its provenance and saved payload.
`load_archive!(target, path)` verifies the checksum before decoding the
inner payload and applies the same matching configuration and latest-step
replay as the raw reader. An archive becomes visible only after its
complete file has been written. A failed restore preserves the target's
accepted phase.

Both restart routes require the fixed topology and matching density policy.
Additional electron closures and boundaries, and regridding remain open.

## Qualification

The phase lifecycle and restart routes have source review. Hosted
validation should exercise initialized and completed round trips in both
formats, uninterrupted versus restarted continuation, and a winding
orbit with nonzero signed work. Check both mesh precisions, a detached
accessor, zero-step and failed-step rollback, and rejection of overlapping
operations. Exercise archive checksum failure and rejection of changed
topology, density, controls, clock, paths, current, endpoints or work
even when the archive checksum is valid. For path density, include
an empty leaf, a signed path that violates positivity, and a changed
leaf-residence vector with the same total charge. Measure replay cost
separately from normal stepping.
