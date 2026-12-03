# Adaptive Yee coupled Hall and ion step

`adaptive_yee_hybrid_step(operator, coupling, magnetic, ions, nq, dt;
edge_atol, face_atol, position_atol, velocity_atol, max_iterations,
max_orbit_iterations, leaf_joule_work=false)` advances a supplied ion population and magnetic
flux together over one interval. It uses the fixed, fully periodic adaptive
Yee complex with normalized unit permeability and the ideal Hall electric
row. Supply an `AdaptiveYeeHallInduction` and an `AdaptiveYeeCoupling` built
on the same canonical mesh. The call checks the oriented edge and face
complexes before advancing. Rebuilt copies of the same mesh are admitted.

`ions` is a one-based vector of records in input order. Each record has
the form `(position=x, velocity=v, charge=q, mass=m)`. Both `x` and `v`
are Cartesian triples in the mesh precision. The starting position is in
the canonical periodic box. `q` and `m` are the represented macrocharge
and positive macromass in that same precision. If scaling a physical
particle by a macro weight, use that same weight for charge and mass.
Signed or zero charges are admitted. The Lorentz coefficient is the
exact ratio of the two stored values, and deposition uses the same stored
macrocharge.

Prescribe `nq` as a strictly positive finite scalar or one intensive value
per canonical leaf. That density is held fixed and is independent of the
extensive nodal charge the step deposits. The
[`AdaptiveYeePathIonDensity` policy](ADAPTIVE_YEE_PATH_ION_DENSITY.md) instead
derives leaf densities from the trajectories in each coupled trial.

## Coupled midpoint equations

Let `h` be the exact stored duration, `C` the oriented edge-to-face curl,
and `M₂` the compatible magnetic Hodge. Start the outer fixed-point
iteration from zero electric field. Each trial uses one common electric
edge vector `e` stored in mesh precision. The resulting magnetic fluxes
and midpoint are exact:

```text
b₁    = b₀ - h C e
b_mid = (b₀ + b₁)/2
```

Advance every ion with the
[prescribed orbit solve](ADAPTIVE_MAXWELL_SOURCED.md#prescribed-periodic-ion-orbit)
at the same `e` and `b_mid`. Each ion gathers both fields along its actual
straight trajectory between stored endpoints, including any periodic
winding. The step validates the shared field arrays once per coupled
evaluation and uses the same orbit solver as the single-ion entry point.
Deposit those trajectories with `adaptive_yee_deposit_current`
and divide the resulting weak edge impulse by `h` to obtain the weak ion
current rate `w_i`. Use that rate, `b_mid` and the trial density in the
[adaptive Hall row](ADAPTIVE_YEE_HALL_INDUCTION.md#compatible-field-equation)
to obtain the exact ideal edge field `e_ideal` and face tendency
`f_B = -C e_ideal`. The next trial stores `e_ideal` at mesh precision.

The trial residuals are

```text
r_E = e - e_ideal
r_B = b₁ - b₀ - h f_B
```

The infinity norms of `r_E` and `r_B` must each satisfy their respective
absolute tolerances, in electric line-integral and magnetic flux units.
The edge test also constrains curl-free electric errors that would affect
the ion force while leaving the magnetic update unchanged. The inner
orbit solve uses its separate absolute position and velocity limits, in
length and speed units. All four tolerances must be finite and
nonnegative. Each iteration budget is a positive integer below
`typemax(Int)`.

## Accepted state and work

With nonzero operator resistivity, Faraday uses the total electric
cochain and the ion orbit gathers its difference with the exact resistive
cochain. This applies the electron-ion friction force with opposite sign
using the same gather as the electric force. The result adds
`ohmic.electric` and nonnegative `ohmic.joule_work` from the accepted
midpoint. The change in magnetic plus ion kinetic energy, plus Joule
work, equals the signed face, edge, orbit and velocity-rounding residual
work. With `leaf_joule_work=true`, the result also carries a vector
of per-leaf work, in canonical leaf order. Entry `k` is the exact
quadratic form `h η[k] J[k]ᵀ M₁[k] J[k]` of the accepted current and
that leaf's Whitney Gram block. The entries are nonnegative, sum to
`ohmic.joule_work`, and are all zero at zero duration. This option
requires active resistivity.

After a first candidate meets the tolerances, recompute the orbit solves,
deposit, ideal Hall row and both residuals from the original state and the
stored candidate electric field. Match every final ion to its lifted
trajectory, and check the original nodal continuity and leaf magnetic
divergence. The two field residuals must satisfy `r_B = -h C r_E` exactly.

The sum of the ion electric work receipts must equal
`h w_iᵀ e` from the actual deposit. The magnetic and kinetic endpoint
energies satisfy the following exact signed identity:

```text
ΔW_B + Σ ΔK = (M₂ b_mid)ᵀ r_B + h w_iᵀ r_E
                + Σ (m v̄ · r_v + q E_avg · r_x)
```

Here `r_v` is the original ion velocity residual and
`r_x = h v̄ - Δx` uses the actual lifted displacement. The receipt
records separate face, edge, velocity and drift residual work terms,
each in the same energy units. It also holds the endpoint energies,
the applied magnetic and ion electric work, the ideal ion work, and the
maximum original field residuals. The accepted state contains the exact
`magnetic` face flux, the stored `electric` edge field used for the step,
detached `ions`, their `orbits` and the canonical deposited `current`.

The duration must be finite and nonnegative, and a positive duration
must remain finite and positive after conversion to the mesh precision.
Zero duration keeps the input flux and ion state, returns the stationary
nodal deposit with zero impulse, and records zero work. It skips the Hall
row and the orbit field evaluations. The returned applied electric field
is zero and the two field residual norms are `nothing`. Failed admission,
an unsuccessful inner orbit solve, nonfinite storage, stagnation above
tolerance or iteration exhaustion rejects the call. The caller's state
stays untouched.

For repeated evolution and checkpoint or archive restart, use the
[persistent adaptive Yee hybrid model](ADAPTIVE_YEE_HYBRID_PIC.md).

## Qualification

The equations, cochain ownership and work identities have source review.
Hosted qualification remains pending. Compare independent copies of a
canonical mesh and reject changed edge orientation, face incidence and
geometry. Recover ballistic motion and direct deposition at zero magnetic
field, then check nontrivial paired work with a refined, winding orbit
using an independent impulse contraction and original residuals. Exercise
a curl-free electric residual, nonzero work in both field residual rows,
both orbit residual work terms, Float32 and Float64, empty and neutral
populations, exact-zero steps and rejected solves. Temporal convergence,
uniform-fine comparisons and measured resource costs also remain open.
