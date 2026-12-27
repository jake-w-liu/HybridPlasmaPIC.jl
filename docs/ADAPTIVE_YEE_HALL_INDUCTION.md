# Adaptive Yee ideal Hall induction

A spatial Hall induction operator and a midpoint magnetic step on a fixed
adaptive Yee mesh (a balanced 3D `CartesianAMRHierarchy` with periodic axes
or homogeneous PEC walls). Magnetic values are face fluxes; electric and
current values are oriented edge integrals. Permeability is normalized to
one, so `J = curl(B)`. The coupled ion step and the persistent model in
[adaptive Yee hybrid PIC](ADAPTIVE_YEE_HYBRID_PIC.md) are built on this
operator.

Use the same [geometry convention](ADAPTIVE_YEE_TOPOLOGY.md#geometry-and-restart)
on the operator and the particle coupling. For a historical run, both
constructors accept `legacy_numbering=true`.

```julia
operator = AdaptiveYeeHallInduction(mesh; resistivity=nothing)
# or AdaptiveYeeHallInduction{T}(coupling; resistivity=nothing)

result = adaptive_yee_hall_induction(operator, magnetic, ion_charge_density;
                                     ion_velocity=nothing, weak_ion_current=nothing)

step = adaptive_yee_hall_midpoint(operator, magnetic, ion_charge_density, dt;
                                  atol, rtol, max_iterations,
                                  ion_velocity=nothing, weak_ion_current=nothing)
```

Inputs:

- `ion_charge_density` is `nq = Σ_s q_s n_s`, a finite, strictly positive
  scalar or one value per leaf in canonical order. It is constant on each
  leaf.
- `magnetic` must have zero normal flux on PEC faces.
- Give at most one ion source; passing both is an error, even if one is
  zero. Omitting both gives the Hall-only field.
  - `ion_velocity`: a Cartesian triple `(ux, uy, uz)` or one triple per
    leaf. It adds `−u_i × B` to the electric field.
  - `weak_ion_current`: a vector in canonical edge order with
    `w_i[k] = ∫ W_k · J_i dx` for the Whitney edge basis `W_k`. Entries on
    PEC edges must be zero. It adds `−(J_i × B)/nq`.

Inputs may be integers, rationals, Float32 or Float64; they are read as
exact values and never modified. Results are exact rationals.

`adaptive_yee_deposit_current` returns a current impulse, not a rate.
Divide by the path interval before passing it in:

```julia
deposited = adaptive_yee_deposit_current(coupling, ion_paths)
weak_rate = deposited.impulse ./ Rational{BigInt}(path_dt)
result = adaptive_yee_hall_induction(operator, b, nq; weak_ion_current=weak_rate)
```

## Compatible field equation

Let `C` be the edge-to-face curl, `D` the face-to-leaf divergence, and
`M1`, `M2` the exact Whitney and Raviart–Thomas mass matrices. All mass
solves are restricted to free (non-PEC) edges. The mass matrix on these
edges is positive definite, so a zero load gives a unique zero solution.
The first nonzero load triggers assembly and factorization of this matrix.

```text
M1 j   = (Cᵀ M2 b)_free             current from B
M1 j_i = w_i                        ion current from the weak rate
M1 e   = (L_H + L_U)_free           electric field
ḃ      = −C e                       magnetic tendency
```

with the edge loads

```text
L_H[k] = Σ_leaf ∫ W_k · (J × B)/nq
L_U[k] = Σ_leaf ∫ W_k · (−u_i × B)      (u_i = J_i/nq in weak-current mode)
```

so the pointwise electric field is `E = ((J − J_i) × B)/nq`. The integrals
use a degree-3 tetrahedral rule: the centroid with weight `−4/5` and the
four permutations of barycentric `(1/2, 1/6, 1/6, 1/6)` with weight `9/20`
each, times the tetrahedron volume. The rule is exact for the cubic Hall and
weak-current terms and the quadratic velocity term. The operator evaluates it
once per leaf, when it is built, and stores integers over one denominator.

`D ḃ = 0` holds on every leaf, including coarse/fine interfaces and
periodic seams, and `ḃ` is zero on PEC faces. A mesh with no free edges
returns zero current, field and tendency.

## Work and evaluation result

The operator checks these identities exactly before returning:

```text
jᵀ L_H = 0
jᵀ L_U = P_i = Σ_leaf ∫ u_i · (J × B)       ion mechanical power
(M2 b)ᵀ ḃ = −P_i
jᵀ L = j_iᵀ L = w_iᵀ e = P_i                weak-current mode, L = L_H + L_U
```

The result fields are `current`, `current_load`, `electric`, `hall_load`,
`motional_load`, `magnetic_rate`, `divergence_rate`, `hall_work`,
`magnetic_energy_rate`, `motional_magnetic_rate` (`= −P_i`) and
`ion_mechanical_power`. A weak-current call also returns `ion_current`
(the reconstructed edge cochain) and `weak_ion_current` (the input rate).

### Resistivity

`resistivity=η` takes a nonnegative scalar or one value per leaf. A zero
profile selects the ideal operator. The resistive field solves
`M1 e_η = M_η j`, where `M_η` is the leaf Whitney mass weighted by `η`; a
uniform `η` gives `e_η = η j`. Faraday uses the sum of ideal and resistive
fields. The result adds `ideal_electric`, `resistive_electric`,
`resistive_load` and `joule_power = jᵀ M_η j ≥ 0`, and the magnetic
energy rate becomes `−P_i − joule_power`.

## Bounded midpoint step

`adaptive_yee_hall_midpoint` returns `(magnetic, electric, receipt)`: the
new exact face fluxes, the stored IEEE edge field that produced them, and
a work receipt. Density and ion source stay fixed during the step.

Controls (all required):

- `atol`: finite, `≥ 0`, in face-flux units.
- `rtol`: finite, in `[0, 1)`. The residual limit is
  `atol + rtol*maximum(abs, b_old)` in the infinity norm. Both zero
  requires the exact midpoint equation.
- `max_iterations`: in `1:(typemax(Int)-1)`.
- `dt`: finite and nonnegative. A positive `dt` must stay positive after
  conversion to the mesh type; subnormals are accepted. A zero `dt` (either
  sign) returns a detached copy of the input flux and a zero edge field.

Picard iteration starts from a zero edge field `e_T` stored at mesh
precision. Each trial computes, with `h` the stored interval,

```text
b_new = b_old − h C e_T
b_mid = (b_old + b_new)/2
r     = b_new − b_old − h f(b_mid)
```

where `f` is the spatial tendency above. If `r` exceeds the limit, the
next `e_T` is the rounded electric field at `b_mid`. Overflow, an unchanged
iterate above tolerance, or an exhausted budget throws. Because every
update is a curl of one edge field, divergence and PEC constraints hold
exactly. The caller's arrays are unchanged on success and on failure.

On acceptance the step re-evaluates the field at the final midpoint and
checks

```text
energy_change = ½ b_newᵀ M2 b_new − ½ b_oldᵀ M2 b_old
residual_work = (M2 b_mid)ᵀ r
applied_magnetic_work = −h (Cᵀ M2 b_mid)_freeᵀ e_T
energy_change = midpoint_motional_magnetic_work + residual_work − joule_work
              = applied_magnetic_work
```

with zero midpoint Hall work and
`midpoint_motional_magnetic_work = −midpoint_ion_mechanical_work`. The
receipt holds `dt`, `iterations`, `spatial_evaluations`, `max_residual`,
`tolerance`, `magnetic_energy_before`, `magnetic_energy_after`,
`energy_change`, `applied_magnetic_work`, `residual_work`,
`midpoint_hall_work`, `midpoint_motional_magnetic_work` and
`midpoint_ion_mechanical_work`, plus `joule_work = h * joule_power` for a
resistive operator.

## Scope

Fixed topology, periodic or homogeneous PEC walls, `μ = 1`, prescribed
density and ion motion. `test/fields/adaptive_yee_hall_induction.jl` checks on a
refined mesh that ions which carry the whole current leave the electrons at
rest without a field, the motional field of a uniform flow, resistivity that
differs between leaves, and the balance of flux and energy in the midpoint
step.
