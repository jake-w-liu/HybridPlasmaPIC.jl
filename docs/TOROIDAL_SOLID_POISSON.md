# Solid-axis toroidal electrostatics

`ToroidalSolidGrid` fills an axisymmetric torus with a triangular meridian
mesh. The first vertex represents the entire magnetic axis. A fan of
triangles connects it to the first ring and the outer ring is one
equipotential wall. The represented meridian boundary is polygonal.

```julia
using HybridPlasmaPIC

mesh = ToroidalSolidGrid((4, 16); R0=3.0, a=1.0)
topology = toroidal_solid_topology(mesh)
ions = ParticleSet{3,Float64}(length(topology.triangles) + 1; q=1, m=1)
load_toroidal_solid_cold!(ions, mesh; number_density=1)
charge = toroidal_solid_charge(mesh, ions)
potential = zeros(Float64, length(charge))
receipt = toroidal_solid_poisson!(potential, mesh, charge)
axis_potential = toroidal_solid_gather(mesh, potential, (0.0, 0.0, 0.0))
```

Particles use the regular chart `(R−R0, Z−Z0, toroidal_turn)`. Their
velocities store Cartesian components. The first two chart coordinates are
zero on the magnetic axis for every toroidal turn. `to_cartesian` converts
this chart to a physical point. Chart points from the exact rational
topology can be passed directly to the scalar gather.

## Physical volume, loading and charge

For one triangle of meridian area `A`, the axisymmetric volume element is
`τ R dR dZ`, with `τ = T(2π)`. Its volume and nodal volume moments are

```text
V   = τ*A*(R₁+R₂+R₃)/3
Vᵢ  = τ*A*(R₁+R₂+R₃+Rᵢ)/12
```

These integrate the represented polygon exactly. Every vertex, including
the magnetic axis and the wall, has positive lumped physical volume.
`toroidal_solid_topology` returns detached chart coordinates, triangles,
free and wall indices, and node volumes.

At each toroidal sample, the quiet load places one marker at the axis and
one strictly inside each triangle. Each fan element contributes `V/4` to
the axis marker. The first-node lump of each fan exceeds `V/4` because
`R0>0`, so the remaining positive nodal moments define an interior point
and its number weight. With constant input number density this quadrature
matches the nodal number moments exactly before storing the marker
coordinates and weights. Particle count is `(number_of_triangles+1)*toroidal_samples`.

The deposit uses exact barycentric weights of the represented marker
positions and preserves the exact sum of their charge. A marker on an
element edge gives the same global weights from either incident triangle.
The scalar gather uses these weights, so pairing deposited charge with a
nodal potential equals pairing marker charge with gathered potential.

## Poisson solve and wall reaction

The field solve uses `−ε∇²ϕ = ρ` and an equipotential outer wall. With
`λᵢ` the triangle basis functions and `u = ϕ − wall_potential`, the local
stiffness is `Kᵢⱼ = V*∇λᵢ⋅∇λⱼ`. Wall vertices have fixed potential and
their physical charge contributes to the signed wall reaction. The axis
is an ordinary free vertex shared by all fan triangles.

The routine verifies the free residual of the stored potential against
`atol + rtol*maximum(abs, free_charge)`. For a wall vertex, the reaction
is `ε*(K*u)ᵢ − chargeᵢ`. Its sum plus total particle charge equals the
sum of free residuals. The energy is `ε*uᵀK*u/2` and the receipt keeps the
signed difference from `uᵀcharge/2`. An inadmissible field candidate leaves
the destination potential unchanged.

## Synchronous electrostatic PIC

```julia
simulation = ToroidalSolidElectrostaticPIC(mesh, [ions])
init!(simulation)
step!(simulation, 1e-4)
report = toroidal_solid_diagnostics(simulation)
save_checkpoint("solid-axis.bin", simulation)
load_checkpoint!(simulation, "solid-axis.bin")
archive_run("solid-axis-run.bin", simulation)
```

The model owns a common time level for particles and the grounded P1
potential. It binds the population order, counts, charge, mass, number
weights and owner storage. The retained velocity phase is radial and axial
velocity plus exact represented specific toroidal angular momentum
`ell = R*v_phi`. Cartesian owner velocities are materialized from this
phase with the current toroidal turn. Initialization projects the supplied
Cartesian velocities into the retained phase. Diagnostics expose the kinetic
energy difference of the Cartesian velocity views.

Each step uses an opening half kick, a free flight, a collective endpoint
Poisson solve and a closing half kick. The kicks use the physical meridian
gradient of the P1 potential, which is bounded within each element.
At the magnetic axis the gradient is the average of the fan gradients
weighted by their physical volumes. This recovers any common affine
gradient there. The grounded axisymmetric field exerts zero toroidal torque.

During free flight, the represented opening radius and the retained
velocities determine

```text
X(t) = R + t*v_R
Y(t) = t*ell/R
R(t) = sqrt(X(t)^2+Y(t)^2)
Z(t) = Z(0)+t*v_Z
```

The solver rounds the closing meridian offset from the algebraic radius,
projects the unchanged flight velocity into the closing radial direction and
wraps the new toroidal turn into `[0,1)`. It checks each wall half-space over
the whole flight using the sign of its affine bound and the relevant
quadratic extrema. The default `particle_boundary=:reject` policy rejects
the whole step after an outward crossing or an endpoint rounded outside the
polygon. Boundary tangencies whose flights stay inside are admissible.

### Stationary specular wall

Use `particle_boundary=:specular` to reflect particles at the same grounded
polygon. `max_wall_contacts` limits the number of reflections per marker in
one step and defaults to 4096.

For a facet `n_R*R + n_Z*Z <= B`, the orbit is intersected with the exact
affine bound `b(t) = B − n_Z*Z(t)`. The solver tests the quadratic
`b(t)^2 − n_R^2*R(t)^2` where `b(t)` has the sign of `n_R`. Horizontal
facets use the linear intersection. The earliest outward root is ordered
against every competing facet. The flight up to that contact is checked
against every half-space. Reflection applies the stationary specular law
`v' = v − 2*n*(n·v)/(n·n)` to the meridian velocity and preserves the exact
carried `ell`. The reflected store must point inward at that facet. Corners,
outward grazing without a strictly outward incident velocity, ambiguous
endpoint storage and exhausted contact budgets reject the whole step.

For an algebraic contact the continued flight starts from a rational point
strictly inside the selected facet. The diagnostics retain the largest
bracket width in time, the largest bound on meridian contact error, and the
largest displacement bound for the truncated part of an incoming flight across
all contacts in the step. The latter two bounds are at most
`a*2^-precision(T)` per contact. `max_endpoint_snap` records the largest
meridian displacement from materializing an endpoint that lands on the
wall in the particle chart.

The wall transfers zero ideal energy. The specular report records the
contact count and signed kinetic rounding from the reflected velocity and
restart point. Diagnostics also expose cumulative wall rounding and contact
count. The regular free-flight rounding term includes final chart storage.

Diagnostics distinguish ideal kick work, kick rounding, free-flight rounding
and field energy change. Their signed sum together with wall rounding equals
the exact change in stored canonical kinetic and electrostatic energy. Charge
summed over the full nodal support and carried axial angular momentum are
invariants of accepted source-free steps. The P1 force can jump across element
faces, so the work receipt remains part of the numerical result.

Raw checkpoints and archives bind the represented mesh, species and grounded
policy. They retain the canonical phase, exact carried angular momenta,
complete potential and charge, clock, work, and latest opening phase.
The restore path validates the stored Poisson rows, charge and wall reaction
and replays the latest kick, polygon flight and field solve before publishing.
Specular schema 2 binds the wall policy and contact budget and replays the
latest reflection count, signed rounding and materialization bounds. The
default rejection policy continues to use schema 1.

Independent qualification still needs mesh-refined axis and wall manufactured
solutions, mixed-sign charge and wall-reaction checks, ballistic and
electrostatic orbit references, and Float32/Float64 restart measurements.
Specular qualification also needs inner-wall grazing, competing contacts,
multiple reflections and endpoint snaps against independent orbit references.
Absorbing wall laws and the reciprocal Hall vector and pressure operators
remain open.
