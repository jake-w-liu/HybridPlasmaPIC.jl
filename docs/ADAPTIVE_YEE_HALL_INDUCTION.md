# Adaptive Yee ideal Hall induction

`AdaptiveYeeHallInduction(mesh)` prepares a spatial Hall operator on the
fixed conforming fan of a balanced three-dimensional Cartesian hierarchy.
`adaptive_yee_hall_induction(operator, magnetic, ion_charge_density)` evaluates
it at a supplied magnetic state, including a caller's midpoint state. Magnetic
values are face fluxes and electric and current values are edge integrals.
The mesh uses periodic axes or homogeneous PEC walls.

Use the same reference normalization as `J = curl(B)) with magnetic
permeability equal to one. The prescribed ion charge density is
`nq = Σ_s q_s n_s` in these units. It is an intensive scalar or one coefficient
per canonical leaf. Every coefficient must be finite and strictly positive.
The operator uses the supplied values directly. It evaluates the Hall term
`E = (J × B)/nq`. Ion advection, electron pressure, resistivity and
displacement current are separate terms in a coupled model.

## Compatible field equation

Let `C` be oriented edge-to-face curl, `D` be the face-to-leaf divergence,
and `M1` and `M2` be the exact unit Whitney and Raviart–Thomas mass forms.
Use the same edge lifts and face-flux lifts as the adaptive Yee particle
reconstructions. For supplied `b`, the free-edge Ampère solve is
`M1 j = (Cᵀ M2 b)_free`. Here and below the mass solve restricts both
unknowns and test rows to the free electric edges. The Whitney field
reconstructed from `j` is the current used in the Hall product.

At each point, reconstruct the Whitney current and Raviart–Thomas magnetic
field, apply the cross product, and test it with the same lifted Whitney
basis used for the current. The resulting dual load is
`L_i = Σ_leaf ∫ W_i · (J × B)/nq`. Use the tetrahedron centroid with normalized
weight `−4/5` and the four permutations of barycentric coordinates
`(1/2, 1/6, 1/6, 1/6)` with weight `9/20` each. Multiplying by the exact
tetrahedron volume integrates the cubic product of three affine fields
exactly. The rule gives moments `V/20`, `V/60` and `V/120` for
`λ_i³`, `λ_i²λ_j` and `λ_iλ_jλ_k` with distinct indices. Lower-degree
products follow from `Σ λ_i = 1`. Density is constant on each leaf for this
evaluation.

The free-edge electric solve is `M1 e = L_free`. The operator checks both
mass solves against the original weak rows and returns the magnetic tendency
`ḃ = −C e`. Wall-normal magnetic input flux must be zero. Constrained
electric and current edges stay zero, and `ḃ` must be zero on the wall faces.
The original incidence gives `D ḃ = 0` on every leaf, including coarse/fine
interfaces and periodic seams. A mesh with no free electric edges returns
zero current, electric field and tendency for every admitted magnetic input.

## Work and evaluation result

Each cubature sample uses one Whitney current in both the cross product and
the contraction with the test field. Its work therefore vanishes as
`J · (J × B) = 0`. After assembly, the operator checks the exact relations

```text
jᵀ L = (Cᵀ M2 b)_freeᵀ e = 0
(M2 b)ᵀ ḃ = −(Cᵀ M2 b)_freeᵀ e = 0
```

The result contains the exact `current`, `current_load`, `electric`,
`hall_load`, `magnetic_rate`, `divergence_rate`, `hall_work` and
`magnetic_energy_rate`. The inputs stay untouched. Integer, rational and
finite IEEE Float32/64 inputs are read as exact stored values. The result
remains rational for the caller to use.

For an exactly solved midpoint relation `b_new − b_old = h ḃ(b_mid)` with
`b_mid = (b_new + b_old)/2`, this pairing gives preservation of
`bᵀ M2 b / 2`. That identity concerns the exact midpoint equation. A
future time integrator owns convergence, admissible trial states, publication
roundoff and accepted-state divergence and energy receipts. Coupled ion motion
requires its own deposition, force and work pairing.

## Qualification

Source review covers the exact mass and cubature derivation, free-edge and PEC
constraints, the curl-divergence identity and zero work. Executable qualification
remains pending. It should exercise an independent tetrahedral integral and
tiny dense mass solve, zero free-edge domains, current-free states, uniform
whistler response, nonuniform positive density, and refined periodic and PEC
interfaces against a uniform-fine reconstruction. Runtime and matched-accuracy
cost are needed before adding a coupled time advance.

The spatial operator is staged as a dedicated source file. Package inclusion
belongs after the adaptive Yee edge and magnetic coupling definitions.
