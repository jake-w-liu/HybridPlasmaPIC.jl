# Adaptive Yee ideal Hall induction

`AdaptiveYeeHallInduction(mesh)` prepares a spatial Hall operator on the
fixed conforming fan of a balanced three-dimensional Cartesian hierarchy.
`adaptive_yee_hall_induction(operator, magnetic, ion_charge_density;
ion_velocity=nothing)` evaluates it at a supplied magnetic state, including
a caller's midpoint state. Magnetic values are face fluxes, and electric and
current values are edge integrals.
The mesh uses periodic axes or homogeneous PEC walls. Treat the operator's
topology as read-only.

The operator uses `J = curl(B)` with normalized unit magnetic permeability.
The prescribed ion charge density is
`nq = Σ_s q_s n_s` in these units. It is an intensive scalar or one coefficient
per canonical leaf. Every coefficient must be finite and strictly positive.
The optional `ion_velocity` takes one Cartesian triple `(ux, uy, uz)` or
a one-based vector of triples in canonical leaf order. Components must be
finite integers, rationals, Float32 or Float64 values. Each velocity is
constant on its leaf during an evaluation. The electric field includes
`(J × B)/nq` and the prescribed ion motion term `−u_i × B`. Omission
or exact-zero velocity gives the Hall-only result. Pressure, resistivity and
displacement current are separate terms. The prescribed velocity remains an
input to this operator.

## Compatible field equation

Let `C` be oriented edge-to-face curl, `D` be the face-to-leaf divergence,
and `M1` and `M2` be the exact unit Whitney and Raviart–Thomas mass forms.
Use the same edge lifts and face-flux lifts as the adaptive Yee particle
reconstructions. For supplied `b`, the free-edge Ampère solve is
`M1 j = (Cᵀ M2 b)_free`. Here and below the mass solve restricts both
unknowns and test rows to the free electric edges. The Whitney field
reconstructed from `j` is the current used in the Hall product.

At each point, reconstruct the Whitney current and Raviart–Thomas magnetic
field. Test both electric terms with the same lifted Whitney basis `W_i`
used for the current. The separate dual loads are
`L_H,i = Σ_leaf ∫ W_i · (J × B)/nq` and
`L_U,i = Σ_leaf ∫ W_i · (−u_i × B)`. Use the tetrahedron centroid with normalized
weight `−4/5` and the four permutations of barycentric coordinates
`(1/2, 1/6, 1/6, 1/6)` with weight `9/20` each. Multiplying by the exact
tetrahedron volume integrates the cubic Hall integrand and the quadratic
motional integrand exactly. The rule gives moments `V/20`, `V/60` and `V/120` for
`λ_i³`, `λ_i²λ_j` and `λ_iλ_jλ_k` with distinct indices. Lower-degree
products follow from `Σ λ_i = 1`. Density is constant on each leaf for this
evaluation.

The free-edge electric solve is `M1 e = (L_H + L_U)_free`. The operator
checks both mass solves against the original weak rows and returns the
magnetic tendency `ḃ = −C e`. Wall-normal magnetic input flux must be zero. Constrained
electric and current edges stay zero, and `ḃ` must be zero on the wall faces.
The original incidence gives `D ḃ = 0` on every leaf, including coarse/fine
interfaces and periodic seams. A mesh with no free electric edges returns
zero current, electric field and tendency for every admitted magnetic input.

## Work and evaluation result

Each cubature sample uses one Whitney current in both the cross product and
the contraction with the test field. Hall work vanishes as
`J · (J × B) = 0`. The motional contraction is
`J · (−u_i × B) = u_i · (J × B)`. The operator independently integrates
the right-hand side as prescribed ion mechanical power `P_i`. After assembly,
it checks the exact relations

```text
jᵀ L_H = 0
jᵀ L_U = P_i = Σ_leaf ∫ u_i · (J × B)
(Cᵀ M2 b)_freeᵀ e = jᵀ (L_H + L_U)
(M2 b)ᵀ ḃ = −P_i
```

These identities use the original free Ampère and electric rows and the
same cubature and Whitney scatter for both loads. A current-free state can
carry a nonzero motional load and tendency while `P_i = 0`.

The result contains the exact `current`, `current_load`, `electric`,
`hall_load`, `motional_load`, `magnetic_rate`, `divergence_rate`, `hall_work`,
`magnetic_energy_rate`, `motional_magnetic_rate` and
`ion_mechanical_power`. The motional magnetic rate is `−P_i`.
The inputs stay untouched. Integer, rational and finite IEEE Float32/64
inputs are read as exact stored values. The result remains rational for the
caller to use.

## Bounded midpoint step

`adaptive_yee_hall_midpoint(operator, magnetic, ion_charge_density, dt;
atol, rtol, max_iterations, ion_velocity=nothing)` returns a new exact face
cochain, the applied IEEE edge field and a receipt. The three controls
`atol`, `rtol` and `max_iterations` are required. The supplied density and
optional ion velocity are fixed during this evaluation.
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

where `h` is the exact stored interval and `f` is the spatial induction
tendency with the prescribed Hall and motional inputs. If the face residual
exceeds the limit, round the original combined electric field at that
midpoint to form the next edge iterate. A rounded
overflow, unchanged edge iterate above tolerance or exhausted budget
rejects the call. Every candidate uses one curl from the original flux and
a shared edge field across incident faces. This preserves the exact
divergence and PEC constraints and bounds trial denominators by the original
flux and stored interval and edge values. A successful return carries the
exact rational face vector for subsequent updates. The caller's arrays
remain untouched on success and failure.

After a trial first meets the tolerance, reconstruct the accepted midpoint
from its two endpoints and evaluate the original induction field again. Check
the original proposal curl, face residual, PEC and every leaf's original
divergence. The receipt records both endpoint energies, their signed change
and the paired residual work in the same normalized magnetic energy units

```text
energy_change = ½ b_newᵀ M2 b_new - ½ b_oldᵀ M2 b_old
residual_work = (M2 b_mid)ᵀ r
applied_magnetic_work = -h (Cᵀ M2 b_mid)_freeᵀ exact(e_T)
midpoint_motional_magnetic_work = h * motional_magnetic_rate(b_mid)
midpoint_ion_mechanical_work = h * ion_mechanical_power(b_mid)
energy_change = midpoint_motional_magnetic_work + residual_work = applied_magnetic_work
```

Acceptance also requires exact cancellation of the two prescribed motional
work receipts and zero independently evaluated midpoint Hall work. At
nonzero tolerance, `residual_work` accounts for the accepted energy change
beyond the prescribed motional work, including the stored edge iterate.
The receipt also includes `iterations`, `spatial_evaluations`,
`max_residual` and the exact `tolerance`. Coupled ion motion requires its
own deposition, force and work pairing.

## Live-ion coupling plan

The next spatial interface takes a path-deposited ion edge current
`j_i` and reconstructs `J_i` with the same lifted Whitney basis as
the total current. Use `E = ((J − J_i) × B)/nq` and require a positive
charge density on every active leaf. The paired quadrature must give
`∫J·E = ∫J_i·E`, since `(J − J_i)·E = 0` pointwise. This identity
is the acceptance control for equal and opposite magnetic and ion work.

The coupled step must use the accepted particle paths for both the
current and field gather. Check ion charge continuity at the two
endpoints and recompute the work and nonlinear residual from those same
paths before publication. A rejected solve must preserve the accepted
particles, fields and clock. Restart requires the accepted phase and
all closure and topology data. Validate the uniform reduction,
coarse/fine crossings, empty-leaf rejection and checkpoint continuation
before adding regridding or other boundary and electron closures.

## Qualification

Source review covers the exact mass and cubature derivation, free-edge and PEC
constraints, curl-divergence and residual-work identities. Executable
qualification remains pending. Spatial checks should exercise an independent
tetrahedral integral and tiny dense mass solve, zero free-edge domains,
current-free states, uniform whistler response, nonuniform positive density,
and refined periodic and PEC interfaces against a uniform-fine reconstruction.
Test omitted and exact-zero velocities against the Hall-only result. Check
the sign of the motional load on a current-free field with nonzero velocity,
and verify nonzero induction where the prescribed velocity varies across
leaves. Compare nonzero prescribed mechanical and magnetic power with an
independent cubature and exercise mixed zero and nonzero velocity leaves.
Midpoint checks should compare an independent small exact residual, verify
nonzero motional and residual work at finite tolerance, and exercise signed zero,
subnormal intervals, overflow, stagnation and limit rejection in both
precisions. Temporal convergence, accepted-step resource costs and matched
accuracy against a uniform-fine reference remain open.
