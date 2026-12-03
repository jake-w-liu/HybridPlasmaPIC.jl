# Adaptive Yee ideal Hall induction

`AdaptiveYeeHallInduction(mesh)` prepares a spatial Hall operator on the
fixed conforming fan of a balanced three-dimensional Cartesian hierarchy.
`adaptive_yee_hall_induction(operator, magnetic, ion_charge_density;
ion_velocity=nothing, weak_ion_current=nothing)` evaluates it at a supplied
magnetic state, including a caller's midpoint state. Magnetic values are
face fluxes. Electric and reconstructed current cochains are oriented edge
integrals. The mesh uses periodic axes or homogeneous PEC walls. Treat the
operator's topology as read-only.

The operator uses `J = curl(B)` with normalized unit magnetic permeability.
Prescribe `nq = Σ_s q_s n_s` as an intensive scalar or one coefficient per
canonical leaf. Every coefficient must be finite and strictly positive.
Use either of the two prescribed ion inputs. Supplying both is an error,
including when one input is exactly zero.

- `ion_velocity` takes a Cartesian triple `(ux, uy, uz)` or a one-based vector
  of triples in canonical leaf order. A velocity stays constant on its leaf
  during an evaluation and contributes `−u_i × B` to the electric field.
- `weak_ion_current` takes a one-based vector in the operator's canonical
  edge order. An entry of this dual cochain is the weak current per unit
  time `w_i[k] = ∫ W_k · J_i dx` for the oriented Whitney edge
  basis `W_k`. Constrained PEC edge entries must be exactly zero. The
  reconstructed ion current contributes `−(J_i × B)/nq`.

The velocity components and weak rates accept finite integers, rationals,
Float32 and Float64. Omission or an exact-zero input gives the Hall-only
field and work. The caller supplies the density and ion motion. These
equations advance only the magnetic field in the midpoint routine.

`adaptive_yee_deposit_current` returns a time-integrated dual current.
For trajectories spanning one positive interval `path_dt`, use the
represented path interval to divide the impulse exactly. Use a particle
coupling built on the same canonical topology and paths whose deposited
impulse vanishes on constrained PEC rows.

```julia
deposited = adaptive_yee_deposit_current(coupling, ion_paths)
weak_rate = deposited.impulse ./ Rational{BigInt}(path_dt)
result = adaptive_yee_hall_induction(operator, b, nq; weak_ion_current=weak_rate)
```

## Compatible field equation

Let `C` be oriented edge-to-face curl, `D` be the face-to-leaf divergence,
and `M1` and `M2` be the exact unit Whitney and Raviart–Thomas mass forms.
Use the same edge lifts and face-flux lifts as the adaptive Yee particle
reconstructions. For supplied `b`, the free-edge Ampère solve is
`M1 j = (Cᵀ M2 b)_free`. Here and below the mass solve restricts both
unknowns and test rows to the free electric edges. The Whitney field
reconstructed from `j` is the current used in the Hall product.
For a supplied rate `w_i`, the same Whitney mass solve `M1 j_i = w_i`
reconstructs the ion current `J_i`, with `j_i` zero on the constrained
edges. The total ideal electric field is then `((J − J_i) × B)/nq`.

At each point, reconstruct the Whitney currents and Raviart–Thomas magnetic
field. Test both electric terms with the lifted Whitney basis used for
the current. The separate dual loads on edge `k` are
`L_H[k] = Σ_leaf ∫ W_k · (J × B)/nq` and
`L_U[k] = Σ_leaf ∫ W_k · (−u_i × B)`. In the weak-current mode, substitute
`u_i = J_i/nq` at each sample. The tetrahedron centroid has normalized
weight `−4/5` and the four permutations of barycentric coordinates
`(1/2, 1/6, 1/6, 1/6)` have weight `9/20` each. Multiplying by the exact
tetrahedron volume integrates the cubic Hall term and either motional
term exactly. The prescribed-velocity term is quadratic and the
weak-current term is cubic. The rule gives moments `V/20`, `V/60` and `V/120` for
`λ_i³`, `λ_i²λ_j` and `λ_iλ_jλ_k` with distinct indices. Lower-degree
products follow from `Σ λ_i = 1`. Density is constant on each leaf for this
evaluation.

The free-edge electric solve is `M1 e = (L_H + L_U)_free`. The operator
checks each mass solve against its original weak rows and returns the
magnetic tendency `ḃ = −C e`. Wall-normal magnetic input flux must be zero.
Constrained electric and current edges stay zero, and `ḃ` must be zero on
the wall faces.
The original incidence gives `D ḃ = 0` on every leaf, including coarse/fine
interfaces and periodic seams. A mesh with no free electric edges returns
zero current, electric field and tendency for every admitted magnetic input.

## Work and evaluation result

At each cubature sample, the Hall work vanishes as `J · (J × B) = 0`.
The motional contraction is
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

With a prescribed dual ion rate, the operator also checks
`jᵀ L = j_iᵀ L = w_iᵀ e = P_i` for `L = L_H + L_U`. The first equality
uses the orthogonality of `J − J_i` to its cross product with `B`. The
second uses the symmetry of `M1` and the two free-edge equations for
`j_i` and `e`. The ion self-contraction `j_iᵀ L_U` must be zero. The
independent quadrature for `P_i` uses `(J_i/nq) · (J × B)`.

The result contains the exact `current`, `current_load`, `electric`,
`hall_load`, `motional_load`, `magnetic_rate`, `divergence_rate`, `hall_work`,
`magnetic_energy_rate`, `motional_magnetic_rate` and
`ion_mechanical_power`. The motional magnetic rate is `−P_i`.
Supplying a weak rate also returns `ion_current` for the reconstructed
primal cochain and `weak_ion_current` for the exact dual cochain.
The inputs stay untouched. Integer, rational and finite IEEE Float32/64
inputs are read as exact stored values. The result remains rational for the
caller to use.

### Resistivity

Construct the operator with `resistivity=η` to use a fixed nonnegative
scalar or one intensive value per canonical leaf. The resistive weak
load uses the same Whitney Gram block on each leaf, weighted by that
leaf's `η`. The free edge equation is `M1 e_η = M_η j`. A uniform
profile gives `e_η = η j`. An all-zero profile selects the ideal equations.
The result adds `ideal_electric`, `resistive_electric`, `resistive_load` and
`joule_power = jᵀ M_η j ≥ 0`. Faraday uses the sum of the ideal and
resistive fields. Magnetic energy changes at rate `−P_i − joule_power`.
This model records the energy transferred to the Joule reservoir.

## Bounded midpoint step

`adaptive_yee_hall_midpoint(operator, magnetic, ion_charge_density, dt;
atol, rtol, max_iterations, ion_velocity=nothing, weak_ion_current=nothing)`
returns a new exact face cochain, the applied IEEE edge field and a receipt.
For resistive induction the receipt additionally includes
`joule_work = dt * joule_power` at the accepted midpoint. The magnetic
energy change includes its negative along with motional and residual work.
The three controls `atol`, `rtol` and `max_iterations` are required. The
supplied density and ion source are fixed during this evaluation. For a
positive interval, the weak ion rate is reconstructed once and reused in
each spatial evaluation.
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
original energy at both endpoints and skips ion-current reconstruction
and spatial evaluations.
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
work receipts and zero independently evaluated midpoint Hall work.
`midpoint_ion_mechanical_work` uses the original midpoint electric field
before IEEE rounding. `applied_magnetic_work` uses the stored electric
field of the accepted curl increment. At nonzero residual, `residual_work`
accounts for their difference in the magnetic energy balance.
The receipt also includes `iterations`, `spatial_evaluations`,
`max_residual` and the exact `tolerance`.

## Live-ion coupling

The [fixed-topology coupled step](ADAPTIVE_YEE_HYBRID_STEP.md) uses the
accepted particle paths for both the current and field gather and
recomputes charge continuity, the nonlinear residuals and work before
returning. Both the coupled step and the
[persistent model](ADAPTIVE_YEE_HYBRID_PIC.md) admit density from
[live ion paths](ADAPTIVE_YEE_PATH_ION_DENSITY.md) on the fixed periodic mesh.
The persistent model supports checkpoint and archive restart. Additional
electron closures, boundary policies and regridding remain open.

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
For the weak current, compare the reconstructed current and separate loads
against direct dense Whitney and cubic work references. Exercise exact-zero
rate, equality of the reconstructed ion and total currents, and nonzero
ion current in a current-free state. Check the exact divided-impulse path
and reject invalid axes, sizes, nonfinite rates, nonzero PEC rows and
simultaneous prescribed velocity.
Midpoint checks should compare an independent small exact residual, verify
nonzero motional and residual work at finite tolerance, and exercise signed zero,
subnormal intervals, overflow, stagnation and limit rejection in both
precisions. Temporal convergence, accepted-step resource costs and matched
accuracy against a uniform-fine reference remain open.
