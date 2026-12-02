# Evolving gyrotropic electron pressure

Use `EvolvingCGLElectrons` with the serial periodic `HybridStepper` to
advance both principal electron pressures. The existing algebraic
`CGLElectrons` closure remains available.

```julia
physics = HybridModel(EvolvingCGLElectrons(1e-6))
st = HybridStepper(grid, physics, CIC(), sum(nparticles, ions))
st.fields.B[3] .= 1
pressure = gyrotropic_electron_pressures(st)
pressure.perpendicular .= 0.1
pressure.parallel .= 0.15
init!(st, ions)
step!(st, ions, dt; NB = 2)
report = gyrotropic_electron_diagnostics(st)
```

Use Float32 or Float64, one through three spatial dimensions and three
components of B and velocity. The ideal massless model requires
`η = ηH = de2 = 0`, inactive density floors, and positive pressure in
both arrays. The scalar particle interface requires unit charge. Use the
ordered species interface for other positive charges. Each admitted field
has `|B| >= minimum_B` at every grid point. The code checks the original
stored components' squared magnitude directly. A zero field lacks the
direction needed for the gyrotropic strain even if both pressures initially
agree.

## Field and pressure stages

At every RK4 abscissa the pressure tensor is formed from the actual magnetic
direction and the stored trial pressures.

```text
b = B / |B|
P = p_perp I + (p_parallel - p_perp) b b
u_e = u_i - J/n
A = Σ_i,j b_i b_j ∂_j u_e,i
E = -u_i × B + (J × B)/n - div(P)/n
```

The spatial derivative index runs over the physical grid directions. All
three velocity and force components participate. The stored tensor rows are
differentiated by the periodic Fourier divergence. The carried Ohm field,
the integer-position predictor and every trial Faraday field use that same
tensor-force calculation. The electron velocity uses the represented
reciprocal from that stage. Ion moments are held at the existing midpoint
during magnetic and pressure subcycling.

Project the pressure-moment equation onto the parallel and perpendicular
components under a gyrotropic, heat-flux-free ordering. In conservative
form the two equations are

```text
∂_t p_perp     = -div(u_e p_perp)     - p_perp (div(u_e) - A)
∂_t p_parallel = -div(u_e p_parallel) - 2 p_parallel A
```

Under isotropic compression `A = div(u_e)/3`, equal pressures obey the
same scalar `γ = 5/3` law. Anisotropic strain can drive them apart. The
algebraic double-adiabatic invariants additionally require ideal induction
in the material electron frame. The tensor pressure contribution in
Ohm's law can itself have curl, so the evolving model uses the projected
pressure moment directly.

Both pressures and B use the common magnetic subinterval and the same
RK4 affine coefficients. Nonfinite materialized fluxes, derivatives and
state rates reject. Every intermediate and final pressure must be strictly
positive and every magnetic state must satisfy the direction bound.
The enclosing hybrid transaction restores pressure, public fields,
particles and clocks after a rejected step. The controller does not clip
pressure or establish nonlinear stability.

## Work and restart

The exact represented electron internal-energy diagnostic integrates
`p_perp + p_parallel/2` over the stored grid. Its projected pressure
equation has strain power `-P:grad(u_e)` plus a conservative advective
flux. That flux has zero periodic integral in the continuum and the
diagnostic retains any represented spatial defect.

Each last-step and cumulative receipt records the actual energy change,
unrounded exact strain contraction, strain using the represented tensor,
work from the represented `u_e · div(P)`, the quadrature of the represented
pressure rate and its signed RK defect. The differences distinguish
tensor rounding, the discrete strain/divergence duality and represented
pressure-advection effects. They describe frozen-moment field stages. Ion
kinetic energy is carried at a different time level and the receipts do
not establish conservation of the full coupled step.

Raw and checksummed run archives retain both pressure arrays, the evolving
tensor policy and the completed pressure-work history together with the
usual hybrid B, carried E, particle records and clocks. Restore validates
the positive pressure pair, magnetic direction and exact stored
internal-energy ledger before publishing. The carried field follows the
ordinary hybrid restart phase. Existing scalar and algebraic CGL payload
meanings remain unchanged.

The implemented scope is ideal gyrotropic pressure on the serial periodic
explicit integrator. Full nongyrotropic tensors, electron inertia, heat
flux, collision/isotropization, unresolved weak-field closure and parallel
or device execution remain separate. Runtime, convergence, dispersion,
restart and performance acceptance remain pending.
