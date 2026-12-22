# CGL electrons with kinetic ion–ion collisions

`CollisionalHybridStepper` composes the algebraic `CGLElectrons` closure with
the weighted kinetic ion–ion Coulomb operator. Common wrapper behaviour (step
order, RNG, variable intervals, the two-sided split, restart) is described in
[Collisional hybrid runs](COLLISIONAL_HYBRID.md); this page covers what is
specific to CGL.

```julia
model = HybridModel(CGLElectrons(0.4, 0.6, 1.0, 1.0))  # p_perp0, p_par0, n0, B0
inner = HybridStepper(g, model, CIC(), sum(nparticles, ions))
inner.fields.B[3] .= 1          # seed B before init!
stepper = CollisionalHybridStepper(
    inner, ions;
    dt, rng, coulomb_log, epsilon0, weight_to_number,
)
init!(stepper, ions)
step!(stepper, ions, dt)
budget = energy_budget(ions, inner.fields.B, inner.fields.n, model.closure, g)
```

`g` is a periodic Fourier grid and `ions` an ordered vector of positive ion
populations. Collision coefficients follow the `coulomb_normalization`
conventions. `rng` must be a `Xoshiro` or `MersenneTwister`; the wrapper keeps
its own copy.

**Admitted scope:** Float32/Float64 grids, standard `Vector` particle storage,
1–3 spatial dimensions with three velocity components, NGP/CIC/TSC/PCS, fixed
counts/charges/masses, `η = ηH = de2 = 0`, and `electron_ion = nothing`. Scalar
electron–ion thermal exchange is rejected because CGL has no evolving scalar
pressure. Fixed steps are the default; `variable_intervals=true` and
`split=:coulomb_field_coulomb` are also accepted. A zero timestep is a no-op;
zero Coulomb logarithms reproduce the plain inner evolution and draw no random
numbers.

## The pressure model and its limits

The closure holds two global invariant coefficients:

```text
p_perp     = Cperp n |B|
p_parallel = Cpar n³ / |B|²
P_e        = p_perp I + (p_parallel − p_perp) b b
```

It does not store or advect independent pressure fields. Equal reference
pressures make only the reference state isotropic: for positive coefficients,
density and field, the law is isotropic only where `B³/n² = Cpar/Cperp`.

Coefficients must be finite and nonnegative. They keep their own precision
(Float16/32/64 or BigFloat) independent of the grid; density and |B| are
converted to the coefficient type before the pressure is formed. BigFloat runs
need the same MPFR precision and rounding settings to continue reproducibly; the
wrapper does not change them.

At every magnetic RK stage the full `div(P_e)` is recomputed from the trial B,
using direction `B / max(hypot(B), T(1e-12))`. No pressure limiter is added.

Anisotropy can drive firehose or mirror instabilities. CGL and kinetic mirror
thresholds differ, `p_parallel > p_perp` alone does not establish stability, and
the closure adds no FLR/Landau damping. See
[Snyder, Hammett & Dorland (1997)](https://w3.pppl.gov/~hammett/gyrofluid/papers/snyder_pop97.pdf)
and [Parker (1958)](https://journals.aps.org/pr/abstract/10.1103/PhysRev.109.1874).

## Phase, scattering and energy

Each default step is a first-order Lie composition:

1. Push ions and deposit midpoint charge moments.
2. Advance B, recomputing the CGL force from trial B at each RK stage.
3. Scatter the half-level ion velocities at the new integer positions.
4. Recompute integer-position moments, CGL Ohm's law and the carried E.

Scattering holds positions, weights and B fixed, so n and the electron tensor
do not change during it. Ion velocity anisotropy can relax; changed ion moments
still affect the carried E. There is no electron isotropization, heating or
ion–electron energy exchange.

The electron energy is `∫(p_perp + p_parallel/2) dV`, computed from raw B, so
the `p_parallel` singularity at zero field stays visible even though the force
uses a floor. Use the B-taking `energy_budget` shown above. `HybridFields.pe` is
CGL scratch, not a heat reservoir; passing it as `pe` to the CGL budget is
rejected. No exact full-step energy conservation or entropy theorem is claimed.

## Failure and complete restart

The wrapper owns full-size anisotropic `pforce` and `cgl_dp` buffers. A rejected
initialization, field stage, collision or carried-force calculation restores
every public field and cache, particle positions and velocities, the clock and
the advanced RNG state in place. Private scratch may change.

Fixed-interval CGL runs save collisional checkpoint **schema 4** with:

- `cgl_policy_version = 1`
- `cgl_force_floor = T(1e-12)` (grid type)
- `cgl_force_operator = :global_invariants_trial_B_tensor`

The payload holds the original closure type and coefficients, collision
settings and timestep, ordered particles with provenance, the clock and phase,
the advanced RNG, and the caches n, ui, B, E, J, pe, gradp, ninv, lapJ, pforce
and cgl_dp with the floor counter. Variable-interval runs save schema 5 and
two-sided runs schema 6, each wrapping this schema-4 payload (see
[Collisional hybrid runs](COLLISIONAL_HYBRID.md)).

`save_checkpoint`/`load_checkpoint!` and `archive_run`/`load_archive!` restore
values without re-running initialization, fields or collisions. Schema 4 does
not interchange with scalar schema 1 or thermal schemas 2–3; model, shape,
normalization, logarithms, populations and policy must match, and malformed
metadata is rejected before anything is written. A seed alone does not
reproduce an advanced stream.

Tests: `test/integrators/collisional_hybrid.jl`.

This page covers the serial wrapper; the MPI pencil composition is described in
[distributed collisional hybrid](DISTRIBUTED_COLLISIONAL_HYBRID.md). Not
supported here: spatially evolving pressures (`EvolvingCGLElectrons` is not
admitted by this wrapper), electron collisional relaxation, heat or drag, and
dissipative or inertial CGL energy accounting.
