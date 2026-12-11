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

This path covers axisymmetric geometry, loading, charge deposition and
electrostatics. An axis-inclusive particle mover, wall trajectories and
the reciprocal Hall vector and pressure operators remain open. Independent
qualification still needs mesh-refined axis and wall manufactured solutions,
mixed-sign charge and wall-reaction checks, and Float32/Float64 loading
measurements.
