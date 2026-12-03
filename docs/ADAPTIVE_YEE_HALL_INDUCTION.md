# Adaptive Yee ideal Hall induction

`AdaptiveYeeHallInduction(mesh)` prepares a spatial Hall operator on the
fixed conforming fan of a balanced three-dimensional Cartesian hierarchy.
`adaptive_yee_hall_induction(operator, magnetic, ion_charge_density)` evaluates
it at a supplied magnetic state, including a caller's midpoint state. Magnetic
values are face fluxes and electric and current values are edge integrals.
The mesh uses periodic axes or homogeneous PEC walls. Treat the operator's
topology as read-only.

The operator uses `J = curl(B)` with normalized unit magnetic permeability.
The prescribed ion charge density is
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

## Bounded midpoint step

`adaptive_yee_hall_midpoint(operator, magnetic, ion_charge_density, dt;
atol, rtol, max_iterations)` returns a new exact face cochain, the applied
IEEE edge field and a receipt. The three keyword arguments are required.
`atol` is a finite nonnegative absolute tolerance in face-flux units, and
`rtol` is a finite dimensionless tolerance in `[0, 1)`. The limit
`atol + rtol*maximum(abs, b_old)` remains fixed throughout the solve.
It applies to the infinity norm of the original face-flux residual, including
at coarse/fine interfaces. Both tolerances may be zero to require the exact
midpoint equation.

`dt` must be finite and nonnegative before conversion to the mesh IEEE
type. A positive input must stay positive and finite after conversion.
Positive subnormal intervals that survive conversion are admitted because
the half interval in the midpoint algebra is exact. Both signs of zero
return a detached exact copy of the input flux and a zero applied edge
field. This zero step validates the coefficients and PEC data, reports the
original energy at both endpoints and performs zero spatial evaluations.
The receipt stores the converted interval, including the sign of zero.

Use a positive integer `max_iterations` smaller than `typemax(Int)`, leaving
room for one final evaluation. Picard iteration starts with zero applied
edge field. At each trial, the edge field `e_T` is stored at the mesh
precision. Form the exact candidate and midpoint from the original flux

```text
b_new = b_old - h*C*exact(e_T)
b_mid = (b_old + b_new)/2
r     = b_new - b_old - h*f(b_mid)
```

where `h` is the exact stored interval and `f` is the spatial Hall
tendency. If the face residual exceeds the limit, round the original Hall
electric field at that midpoint to form the next edge iterate. A rounded
overflow, unchanged edge iterate above tolerance or exhausted budget
rejects the call. Every candidate uses one curl from the original flux and
a shared edge field across incident faces. This preserves the exact
divergence and PEC constraints and bounds trial denominators by the original
flux and stored interval and edge values. A successful return carries the
exact rational face vector for subsequent updates. The caller's arrays
remain untouched on success and failure.

After a trial first meets the tolerance, reconstruct the accepted midpoint
from its two endpoints and evaluate the original Hall field again. Check
the original proposal curl, face residual, PEC and every leaf's original
divergence. The receipt records both endpoint energies, their signed change
and the paired residual work in the same normalized magnetic energy units

```text
energy_change = ½ b_newᵀ M2 b_new - ½ b_oldᵀ M2 b_old
residual_work = (M2 b_mid)ᵀ r
applied_magnetic_work = -h (Cᵀ M2 b_mid)_freeᵀ exact(e_T)
```

Acceptance requires equality of all three exact numbers. The independently
evaluated midpoint Hall work is zero. At nonzero tolerance the actual
accepted energy change can have either sign. The reported `residual_work`
accounts for that change, including the effect of the stored edge iterate.
The receipt also includes `iterations`, `spatial_evaluations`,
`max_residual` and the exact `tolerance`. Coupled ion motion requires
its own deposition, force and work pairing.

## Qualification

Source review covers the exact mass and cubature derivation, free-edge and PEC
constraints, curl-divergence and residual-work identities. Executable
qualification remains pending. Spatial checks should exercise an independent
tetrahedral integral and tiny dense mass solve, zero free-edge domains,
current-free states, uniform whistler response, nonuniform positive density,
and refined periodic and PEC interfaces against a uniform-fine reconstruction.
Midpoint checks should compare an independent small exact residual, verify
nonzero residual work at finite tolerance, and exercise signed zero,
subnormal intervals, overflow, stagnation and limit rejection in both
precisions. Temporal convergence, accepted-step resource costs and matched
accuracy against a uniform-fine reference remain open.
