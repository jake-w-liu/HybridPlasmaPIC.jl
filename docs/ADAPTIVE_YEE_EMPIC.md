# Adaptive Yee electromagnetic particle in cell

`AdaptiveYeeEMPIC` couples CPU Float32 or Float64, 3D3V nonrelativistic
particles to electromagnetic fields on a fixed
[adaptive Yee topology](ADAPTIVE_YEE_TOPOLOGY.md). Long-lived state includes
positions, velocities, weights, species charge and mass, IDs and tags,
electric edge integrals, magnetic face fluxes, and extensive nodal charge.
The constructor copies the input particles. `adaptive_yee_particles(model)`
returns detached snapshots.

```julia
using HybridPlasmaPIC

mesh = CartesianAMRHierarchy((3, 3, 3), (1.0, 1.0, 1.0), ((0, (2, 2, 2)),);
                             periodic=(true, false, true))
coupling = AdaptiveYeeCoupling(mesh)
ions = ParticleSet{3,Float64}(1; q=1.0, m=4.0)
electrons = ParticleSet{3,Float64}(1; q=-1.0, m=1.0)
ions.x[1][1], ions.x[2][1], ions.x[3][1] = 0.4, 0.5, 0.5
electrons.x[1][1], electrons.x[2][1], electrons.x[3][1] = 0.6, 0.5, 0.5
model = AdaptiveYeeEMPIC(coupling, [ions, electrons])
step!(model, 0.2 * maxwell_cfl(model))
budget = adaptive_maxwell_diagnostics(model)
```

The default initial electric field comes from the original bulk Gauss
equation. An explicitly supplied `electric` must satisfy the same bulk
rows before it rounds. An optional `magnetic` supplies face fluxes and
must satisfy the PEC normal field constraint. Diagnostics show its actual
magnetic Gauss content. The optional uniform `background_density` integrates
against the exact nodal shape and participates in charge balance without a
current. Fully periodic topology requires exact total neutrality.

## Coupled step

Each step applies a Boris half-kick using the old fields. The resulting
half-step velocity supplies a straight drift. The model retains the
represented displacement and any periodic winding when it deposits the
Whitney current and both endpoint charges. That current drives the free-edge
Ampère update in the same synchronized Maxwell step. The final Boris
half-kick gathers the proposed represented endpoint fields. Particles,
fields, source charge and receipts publish together after every check.

The magnetic gather uses the Raviart–Thomas shape on the same conforming
face fans as the Whitney electric gather. The tetrahedron face fluxes
commute with the lifted electric curl, share their normal trace and
distribute the leaf divergence by volume. The construction also reproduces
constant magnetic fields. Particle tangential electric work pairs with
the same lifted current that enters Ampère's law.

Periodic axes permit winding. On each PEC axis both the ideal and
represented particle endpoints must remain strictly interior. A wall
encounter rejects the entire step. This model uses the constant-step
Maxwell field bound, and positive steps retain the first represented
duration. Choose the duration for the actual coupled motion and resolve
the particle and field scales separately.

Diagnostics distinguish signed current work, publication roundoff work
and the particles' actual kinetic change. Their combination reports the
modified total-energy defect for the accepted step. The initial diagnostic
has no accepted step size, so its reported field energy uses zero step-size
correction. The staged current satisfies exact all-node continuity and the
original bulk Gauss-change and field-work identities. Endpoint rounding
remains visible in the represented diagnoses.

## Restart and supported scope

Raw checkpoints and checksummed archives store the synchronized fields,
particles, clock, work receipts, and background density. Restore requires
matching original topology, boundary mask, speed, precision and background
density. It recomputes nodal charge from the incoming particles before
publication. The matching topology reconstructs the metric, interpolation
and scratch data. Same-version restart execution, scientific convergence,
and measured resource performance remain pending.

The model uses classical particle kinematics. It admits mobile species and
zero-weight tracers. Wall particle events, dynamic remeshing, subcycling,
relativistic pushing, and accelerator and distributed backends remain open.
