# Face flux-limited conduction across cold fronts

`FaceFluxLimitedConductingElectrons` adds constant isotropic conductivity to
the explicit periodic CPU `HybridStepper` on Cartesian 1D, 2D and 3D grids. The scalar pressure state can
contain cold cells next to positive cells. The model uses the actual
deposited ion charge density at the frozen midpoint, which must be finite
and at least `nfloor`. Zero electron pressure stays part of the physical state.

Use this closure with a periodic `FourierGrid` and the normal stored-pressure
initialization.

```julia
closure = FaceFluxLimitedConductingElectrons(; kappa = 0.03, electron_mass = 1 / 1836)
model = HybridModel(closure; nfloor = 1e-6)
```

Construct a `HybridStepper`, set its stored electron pressure and magnetic
fields, and call `init!` with the ion population. Set some pressure cells to
zero to represent a cold front. Coefficients follow the normalized units of the
scalar transport closures. The closure supports `η` and `ηH` with `de2 = 0`.
With `kappa = 0` the ordinary scalar transport stages run without conductive
half maps. The existing spectral conduction closures retain their own pressure
domains and timestep rules.

## Face law

Let `Θ = pₑ/n`. Along each axis `d`, cell `i` shares a face with its forward
periodic neighbor `i+e_d`. At an unequal-temperature face, the hotter side,
indexed by `H`, supplies the saturation cap. Positive flux points in the
forward direction.

```text
q_class = κ (Θ[i] - Θ[i+e_d]) / dx[d]
q_sat   = α pₑ[H] sqrt(Θ[H] / mₑ)
q_d[i]  = q_class q_sat / (q_sat + abs(q_class))
dpₑ[i]/dt = (γ-1) sum_d (q_d[i-e_d] - q_d[i]) / dx[d]
```

Temperature equality, including an entirely cold face, sets flux to zero.
A hot donor next to a cold receiver has a positive cap and can conduct into
the receiver. The cap root is evaluated with downward rounding and a
rational scale. The harmonic flux therefore stays strictly below the
original hot-side cap at each active face. The cap applies to each oriented
face independently. Use the joint policy below for field-aligned transport
and a common cap across outgoing directions.

## Coupled step

Each actual magnetic subcycle of width `h = dt/NB` applies a conduction map of
width `h/2`, advances the existing coupled B/pressure RK4 system, and applies
another conduction map of width `h/2`. The interior RK4 stages see the pressure
produced by the first map. The next subcycle and final carried electric field
see the pressure produced by the second map. Both conductive maps use the
same deposited midpoint density. Their two forward-Euler rows evaluate the
temperature and hot donor anew. Local flux and pressure arithmetic within
each SSPRK2 map uses exact fractions; only its final pressure is rounded
to the grid precision.

The admissible subcycle satisfies

```text
h (γ-1) κ sum_d (1 / dx[d]²) / min(n) < 1 .
```

At each Euler row the exact face flux takes the form
`a_d[i]*(Θ[i]-Θ[i+e_d])/dx[d]`, with `0 ≤ a_d[i] ≤ κ`. A singleton axis
adds no transfer and is still included in the conservative timestep bound.
The bound makes
the temperature update a convex combination of neighbors and a strictly
positive weight of its own temperature. The shared faces make this
combination conservative under the density weights. The resulting
conductive SSPRK2 map conserves exact thermal energy, preserves
nonnegative pressure, and obeys the initial temperature range in exact
arithmetic. Final storage introduces a reported signed thermal-energy
defect. A previously positive cell stays positive after storage because
the SSPRK2 combination retains strictly more than half its original
pressure in that cell.

`recommended_dt(stepper; NB)` applies the same strict rule with `nfloor`
as the lower density bound. This rule applies to conduction in isolation.
The coupled Hall/RK4 transport stages still require finite nonnegative
pressure, and a failed Hall stage rejects the whole step with the original
fields, particles, clocks and thermal receipt. Symmetric composition alone
does not establish the temporal convergence order of the complete
particle–field algorithm.

## Entropy, diagnostics and restart

For positive pressure, the conductive entropy at fixed density is
`prod(dx)*sum(n log(Θ))/(γ-1)`. Each exact Euler row increases it by concavity
of the logarithm and conservation of the density-weighted temperature
combination; the RK2 convex combination has the same inequality.
The reported finite-entropy interval encloses the change between the
represented endpoints of each map using directed logarithm intervals.
A finite change with negative upper bound is a represented entropy
decrease. An interval crossing zero leaves its sign unresolved.
Both have separate map counts, and neither classification changes an
accepted trajectory.

When a map starts with a cold cell, the global entropy starts at negative
infinity. `cold_to_positive_maps` counts maps that end with every cell
positive. `remaining_cold_maps` counts maps that still contain a zero.
`warmed_cells` counts stored transitions of individual cells from zero
to positive, including maps that remain globally cold. Cold maps
contribute no finite term to the entropy interval.

`face_flux_conduction_diagnostics(stepper)` returns the signed storage-energy
defect, finite-entropy bounds, largest squared face cap fraction and map
counts for the last accepted step and cumulatively. The receipt covers both
actual conductive half maps for every subcycle and excludes pressure changes
from the interior Hall/transport stages.

The normal hybrid raw checkpoint and checksummed archive carry the closure
coefficients, full step phase and detached thermal receipts. The 1D path
retains policy 7. Policy 8 binds 2D/3D Cartesian face conduction to the
recorded grid dimensions and spacings.
Restoring rebuilds local face scratch. This closure supports standalone
serial `HybridStepper`, including its collection interface.

## Joint field-aligned face cap

Use `JointFaceFluxLimitedConductingElectrons` on the same periodic CPU
grids and through the same pre- and post-RK4 half maps.

```julia
closure = JointFaceFluxLimitedConductingElectrons(5/3;
    kappa_parallel = 0.03, kappa_perpendicular = 0.003,
    magnetic_scale = 0.1, electron_mass = 1/1836,
    reference_temperature = 1.0)
```

The conductivities obey `κ∥ ≥ κ⊥ ≥ 0`. The normalized field scale `B₀`
must be positive. Each warm directional sample uses the symmetric tensor

```text
K(B) = κ∥ I − (κ∥−κ⊥) (|B|² I−B Bᵀ) / (|B|²+B₀²).
```

The field includes all three magnetic components in any grid dimension.
The tensor is isotropic at a magnetic null and supports oblique heat
flow through its off-diagonal terms. Omit `reference_temperature` for
constant principal conductivities. Otherwise multiply by
`min((Θ/Θref)^(5/2), 1)`, with a downward-bounded square root. Each
conductive half map uses its actual magnetic field, and each Euler row
recomputes its temperature. Setting both conductivities to zero disables
these maps.

Each cell provides forward and backward directional samples. For a
warm edge with orientation `σ`, use the harmonic endpoint temperature
`m = 2 Θ_i Θ_j/(Θ_i+Θ_j)` and the weighted entropy gradient
`v_d = m σ (1/Θ_i−1/Θ_j)/dx[d]`. The tensor maps the vector of these
gradients to heat transfers. The matched adjoint adds opposite powers
to the two cells on each edge. Its warm contribution to the ideal
entropy rate is proportional to the positive quadratic `vᵀ K v`.
Edges with a cold endpoint use a separate diagonal heat flux based on
the temperature difference and the hot-side temperature coefficient.
They can warm a cold neighbor. A singleton axis contributes zero
transfer. A two-cell periodic axis retains both faces.
[Anisotropic diffusion and discrete entropy](https://arxiv.org/abs/0707.2616)

For each donor, sum outgoing magnitudes along each axis across all its
participating half-face samples. Use the Euclidean norm of this
nonnegative vector as the total outgoing demand. The same scale
applies to all components of a directional sample and is bounded by
the most restrictive of its donors. Each donor uses the harmonic
ratio `q_sat/(q_sat + demand)`, with a downward cap and upward
demand norm. A second bound limits the outgoing pressure in an Euler
row to half its starting pressure. The code checks the adopted
outgoing norm and pressure budget from the actual pair transfers.
Opposite faces never cancel in the saturation test.
[Saturated electron heat flux](https://www.pas.rochester.edu/~shuleli/docs/cowiemckee1977.pdf)

On an all-warm row, write `r_i = Δp_i/p_i` for the exact pressure
change after those limits. The matched operator gives
`A = Σ_i n_i r_i ≥ 0`. Since `r_i ≥ −1/2`,
`log(1+r_i) ≥ r_i−r_i²`. If needed, an additional common scale
`A / Σ_i n_i r_i²` makes this lower bound nonnegative. The pressure
transfer still telescopes and the donor cap can only decrease. At
fixed density, concavity of this entropy also covers the final SSPRK2
combination before rounding. A row with any cold cell starts at
negative-infinite entropy. The new policy guarantees nonnegative
pressure and global ideal entropy, while oblique flux can move heat
against the temperature difference on an individual warm face.

For the full subcycle the isolated conduction bound is
`8h(γ−1)κ∥(Σ_d 1/dx[d])²/min(n) < 1`. The same bound with
`nfloor` drives the timestep recommendation. The diagnostic reports
the largest squared fraction of the realized joint donor cap and
marks its `saturation_scope`. The existing represented entropy
interval and energy receipts retain their meaning. Checkpoint policy 9
binds the operator, limiter and constant or capped Spitzer choice.
The original face closure retains policies 7 and 8.

Runtime checks remain open for mixed cold fronts on anisotropic grids, axis
permutation, single- and two-cell periodic axes, late rejection and policy-8
continuation. Scientific refinement and complete-call allocation, memory
and elapsed-time measurements remain open.
