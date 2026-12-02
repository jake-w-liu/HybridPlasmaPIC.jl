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
face independently. Field-aligned transport and a joint vector cap across
the different face directions remain separate capabilities.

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

Runtime checks remain open for mixed cold fronts on anisotropic grids, axis
permutation, single- and two-cell periodic axes, late rejection and policy-8
continuation. Scientific refinement and complete-call allocation, memory
and elapsed-time measurements remain open.
