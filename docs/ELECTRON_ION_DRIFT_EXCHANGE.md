# Homogeneous electron–ion drift exchange

`electron_ion_drift_exchange!(electrons, species, h; relaxation_rates)` applies
an isolated drag and recoil source. `ElectronDriftReservoir(Me, ue, Ue)` stores
the total electron mass, three-component bulk velocity and total electron
thermal energy in a homogeneous interaction volume. Its mass stays fixed.
The source takes a CPU vector of ion populations with standard particle storage
at the same Float32 or Float64 precision. An ion marker of weight `w` represents
mass `m*w`; the supplied electron mass and thermal energy must use the same
normalization. All ion charges must be positive. The caller supplies one finite
nonnegative frequency `νs` per population in inverse time units. This frequency
is the decay rate of that pair's relative velocity for frozen masses.

For ion species `s`, let `Ms = sum(m*w)`, `us = sum(m*w*v)/Ms`, and
`μ = Me*Ms/(Me+Ms)`. Over its pair interval `τ`, solve the equal and opposite
drag law with constant coefficient `μ*νs`:

```text
relative velocity before: d = us - ue
remaining fraction: r = exp(-νs*τ)
impulse to electrons: I = μ*(1-r)*d
bulk velocities after: ue' = ue + I/Me, us' = us - I/Ms
electron heating: ΔUe = μ*(1-r^2)*|d|^2/2
```

The center-of-mass velocity stays fixed and `us' - ue' = r*d`. Every
positive-weight ion of the species receives the same shift `us' - us`, so the
unrounded shift preserves ion velocity deviations relative to the species mean.
The reduction in pair bulk kinetic energy goes entirely into `Ue`. This is the
chosen heating partition for this source. The operation leaves zero-weight
markers and nonvelocity particle data intact. Empty and zero-total-weight
populations contribute zero mass and are skipped, as are zero-rate channels.

The active populations run in the supplied order for half intervals, with a
full interval for the last active population and the same half intervals in
reverse order. With one active species this is one full pair solve. With several
active species it is a symmetric split of the constant-rate homogeneous model.
The coefficient uses integer fixed-point arithmetic with a 288-bit working
significand. At small depth, the alternating series retains the transferred
fraction. At larger depths, relative-scale squaring retains the surviving
fraction. Exact depth at least 4096 represents
complete relaxation. The omitted relative tail is below `2^-5900`, beneath
the endpoint scale even after weighting by admitted Float64 masses, velocities,
weights and marker counts. The arithmetic is independent of MPFR precision
and exponent limits. Targets and bulk work use exact rationals after
coefficient evaluation. Public velocities and thermal energy round once at the
end of the complete split.

The returned `before` and `after` budgets record ion kinetic and electron bulk
and thermal energies, ion and electron momentum, and their totals as exact
rationals of the actual stored values. `drift_heating` and `heating_by_species`
record the modeled heat before rounding. `thermal_rounding` is the difference
between the stored thermal gain and that heat, and `kinetic_rounding` is the
change in stored ion plus electron bulk kinetic energy plus that heat. Their
sum is `energy_defect`. `momentum_defect` is the signed difference of stored
total momenta. The defects retain representational error even when each stored
energy alone is too large for the native floating-point type.

The source prepares all endpoint values and the receipt before publishing them
into the existing velocity leaves and electron reservoir. Invalid parameters,
aliased particle storage, or a velocity or thermal result that rounds to a
nonfinite value abort the entire operation. Zero duration validates inputs and returns
unchanged budgets. Callers must own the state for the duration of the source.
The source has no private history or RNG. A future time integrator must own
phase, reservoir persistence and any staged rollback around other physics.

The supplied rate and electron heating partition are a homogeneous drift model.
Microscopic Coulomb frequencies, ion heat partition and temperature
equilibration, spatial electron momentum and inertia, field coupling,
localization, checkpoint integration, and MPI/device implementations are
outside the homogeneous source. [Spatial cell drag](ELECTRON_ION_CELL_DRAG.md)
uses the same pair law across a grid and saves the cell momenta and heat.
The massless hybrid closure continues to derive its
electron velocity from ion moments and current, while the reduced
[electron-ion thermal exchange](ELECTRON_ION_THERMAL_EXCHANGE.md) evolves
thermal moments.
