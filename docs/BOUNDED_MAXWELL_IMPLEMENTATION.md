# Bounded Yee Maxwell fields

`MaxwellVacuum(g::YeeGrid; c=1)` evolves vacuum electric and magnetic fields on
a Cartesian Yee mesh in one to three dimensions, CPU Float32/Float64, with
periodic or perfectly conducting (PEC) axes (`YeeGrid(n, lengths;
boundaries=...)`, entries `:pec` or `:periodic`). Units are normalized with
ε₀=1 and μ₀=1/c². E and B are both stored at the integer time `model.time[]`.

```julia
g = YeeGrid((64,), (1.0,))
model = MaxwellVacuum(g; c = 1.0)
dt = 0.9 * maxwell_cfl(model)
step_maxwell!(model, dt)            # vacuum step, 1D–3D
step_maxwell!(model, dt, impulse)   # prescribed current, 1D only
```

Related models:

- [Field-only checkpoint/archive](MAXWELL_VACUUM_CHECKPOINT.md)
- [Graded scalar-conductivity layer](YEE_CONDUCTIVE_LAYER.md) and
  [directional ADE/CFS PML](YEE_PML.md)
- [Charge, current and particle models on the closed 1D grid](BOUNDED_PARTICLE_COUPLING_PLAN.md)
- [Higher-dimensional sourced fields on adaptive grids](ADAPTIVE_MAXWELL_SOURCED.md)

## Discrete contract and derivation

For component c, E is centered along axis c and nodal along the other axes; B
is nodal along axis c and centered along the others. Suppressed directions have
zero derivative, and all three vector components are kept. Periodic nodal axes
have n entries, PEC nodal axes n+1, and centered axes n.

The forward node-to-center difference is `(f[i+1]-f[i])/dx`; its negative
adjoint is the backward center-to-node difference. At a conductor, tangential E
and normal B are held at zero (including at intersections), and the even
extension of tangential B sets its normal derivative to zero. There is no
trapped normal magnetic flux.

Let C map E edges to curl-E faces, with Cᵀ mapping B faces to curl-B edges on
the constrained spaces. The discrete divergences annihilate C and Cᵀ. Magnetic
divergence is cell centered; electric bulk divergence uses interior PEC nodes
only (surface charge is excluded). The step is

```
B½   = Bⁿ − dt C Eⁿ / 2
Eⁿ⁺¹ = Eⁿ + dt c² Cᵀ B½
Bⁿ⁺¹ = B½ − dt C Eⁿ⁺¹ / 2
```

For a curl singular value κ, `sin(ω dt/2) = c dt κ/2`, and the largest κ is
bounded by `2 sqrt(sum(1/dx²))`. A step must satisfy the strict bound
`dt < 1/(c sqrt(sum(1/dx²)))`; equality is rejected because the endpoint has a
repeated eigenvalue with secular growth. The constructor computes this bound
exactly and rounds it down once; `maxwell_cfl(model)` returns it.

For constant dt the discrete invariant is
`(||E||² + c²||B||² − dt² c²||CE||²/4) prod(dx)/2`. Physical field energy
(`em_field_energy`) omits the last term and varies at second order in dt.
Variable dt keeps second-order centering but neither this invariant nor
stability: for the periodic 1D Nyquist mode with unit spacing and wave speed,
alternating dt=0.9 and 0.4 gives a two-step amplification matrix with
determinant 1 and trace −1454/625 < −2, so a sequence of individually sub-CFL
steps grows. No adaptive-step stability policy is supplied, and no Gauss
projection is applied: initial divergence residuals propagate unchanged.

This is the standard Yee scheme; see the
[numerical-dispersion study](https://arxiv.org/abs/1710.06829).

## Numerical contract (normwise)

The code follows the [normwise standard](DEEP_DEBUG_TRACKER.md#numerical-accuracy-standard).

- **Stages.** Each stage is the native stencil
  `new = old + (κ_j Δ_j − κ_k Δ_k)` with multipliers `κ_d = −dt/(2dx_d)`
  (magnetic half-kick) or `dt c²/dx_d` (electric stage), computed once per
  stage. Against the exact expression of that stage's actual inputs,
  `|new − exact| ≤ 8 eps(T) (|old| + Σ|κ_d Δ_d|) + nextfloat(0)`. Componentwise
  accuracy of a nearly cancelling entry is not certified, and this is not a
  trajectory bound over several stages.
- **Range.** If a multiplier or intermediate would leave the normal range,
  Float32 stages run the same kernel in Float64, and Float64 stages split
  `κ_d = m_d 2^s` and apply `2^s` as two exact power-of-two factors; otherwise
  the entry uses the exact expression. After each native pass a finiteness
  reduction detects overflow; nonfinite entries are recomputed exactly
  (`Rational{BigInt}`) from the same inputs and rounded once. A nonfinite exact
  result rejects the step.
- **Diagnostics.** Float32 energy, Poynting and face flux are evaluated in
  Float64 and rounded once. Float64 diagnostics use native pairwise summation
  and switch to the exact expression on overflow or loss of normal range. Cell
  Poynting entries meet
  `8 eps(T) c²(|E_j||B_k| + |E_k||B_j|) + nextfloat(0)/2`; face integrals add
  `N eps(T)` for N face cells. `yee_curl!` and `yee_divergence!` complete
  overflowing entries exactly.

## Implementation

| Source | Contents |
| --- | --- |
| `src/meshes/cartesian_mesh.jl` | `YeeGrid`, `yee_coordinates` |
| `src/meshes/local_finite_difference.jl` | shape checks, differences, row engine, `yee_curl!`, `yee_divergence!`, `yee_electric_charge!` |
| `src/fields/yee_fields.jl` | field storage |
| `src/boundaries/yee_conductor.jl` | PEC constraints |
| `src/models/maxwell_vacuum.jl` | `MaxwellVacuum`, `maxwell_cfl`, `step_maxwell!` |
| `src/diagnostics/yee_diagnostics.jl` | `em_field_energy`, `yee_poynting`, `yee_poynting_flux`, `yee_source_work`, `yee_modified_energy` |

The row engine runs unit-stride loops along axis 1 with fixed row offsets.
Periodic wraps and absent PEC differences are handled as scalar row-end
entries. Loops use `@simd ivdep` with no floating-point reduction, so results
are bitwise reproducible.

`step_maxwell!` validates step size, CFL, clock, shapes, aliasing and PEC data
before any staging write, then builds all three stages in candidate arrays.
If the final in-place half-kick fails natively, it is rebuilt from the unchanged
physical fields with exact completion. Homogeneous PEC entries stay exactly zero
by construction. On success the candidate is copied into the physical arrays
(which keep their identities) and the clock advances last; a rejected step
leaves physical fields, time and step count unchanged. Warmed steps allocate
zero bytes.

## Prescribed-current slice

`step_maxwell!(model::MaxwellVacuum{1}, dt, impulse)` advances a 1D field with
a caller-supplied current impulse `impulse = ∫J dt`. Calling it on a 2D or 3D
model throws `ArgumentError`.

**Input.** `impulse` is a tuple of three ordinary vectors with the shapes and
precision of `model.fields.E`. They must be finite, independent of one another
and of every physical and staging array, and zero at tangential PEC endpoints.
Invalid data is rejected before any staging write, never projected; inputs are
not modified. Sample sources at the electric points from `yee_coordinates` and
include the time integral yourself: the solver does not choose a quadrature.

**Stage.** The magnetic half-steps are the vacuum stages. The electric stage is
`(Eold + dt c² Cᵀ B½) − impulse`, evaluated in the stage arithmetic type and
rounded once; exact completion includes the impulse. Each stage meets the
normwise contract with `|impulse|` added to its scale. A zero impulse entry
(including `-0.0`) reproduces the vacuum value bitwise. dt must be strictly
below `maxwell_cfl(model)`.

**Diagnostics.**

| Operation | Meaning |
| --- | --- |
| `yee_electric_charge!(out, E, grid)` | Extensive charge on every 1D node (no division by dx). PEC entries are `[Ex[1], diff(Ex)..., -Ex[end]]`; periodic incidence wraps. Distinct from the interior-only `yee_divergence!`. |
| `yee_source_work(Eold, Enew, impulse, grid)` | `dx*sum(impulse*(Eold+Enew))/2`, positive when energy leaves the fields. |
| `yee_modified_energy(model, dt)` | `dx/2*(sum(E²) + c²*sum(B²) − dt²c²*sum(curl(E)²)/4)`. |

In exact arithmetic, `Qnew − Qold = −incidence(impulse)` and, at fixed dt,
`Hnew − Hold = −source_work`. The curl term is at most `(dt c/dx)²` times the
electric norm, so H is positive definite strictly inside the CFL limit. H is
not `em_field_energy`. Work and modified energy use pairwise summation (Float64
for Float32 data), agree with their exact values to a few `eps` per term times
the sum of absolute contributions, are completed exactly on overflow or
non-negligible underflow, and return signed infinity if the exact value is
unrepresentable. The field step does not project Gauss's law or model wall
charge.

Particle charge, longitudinal current impulse and path voltage for this grid
are in the [particle coupling guide](BOUNDED_PARTICLE_COUPLING_PLAN.md). For a
prescribed longitudinal particle current, put the output of
`yee_longitudinal_impulse!` in the first impulse component and zero vectors in
the other two.

Example: [`examples/sourced_maxwell_cavity.jl`](../examples/sourced_maxwell_cavity.jl)
drives a cavity and checks the work balance.

## Verification

- `test/test_bounded_maxwell.jl` with oracles in `test/bounded_maxwell/`:
  geometry and rejection, compatible curls/divergences and adjoints, periodic
  discrete dispersion, PEC/mixed cavity modes and corners, spatial and temporal
  second order, pulse transport and reflection phase, energy and Poynting
  diagnostics, variable-step centering, a periodic cross-check against spectral
  vacuum `EMPIC`, overflow completion, bitwise determinism, zero warmed
  allocations, and the CFL bound.
- `test/test_sourced_yee.jl`, `test/test_sourced_yee_additional.jl` and
  `test/test_sourced_yee_modes.jl` (oracle `test/sourced_yee_oracle.jl`):
  sourced stages, charge identity, work and modified-energy balance, vacuum
  equality for zero impulse, range witnesses, transactional final-stage failure,
  driven discrete modes and their time/space order, validation and rollback.
