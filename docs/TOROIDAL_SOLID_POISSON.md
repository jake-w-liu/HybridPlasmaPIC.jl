# Solid-axis toroidal electrostatics and Hall induction

`ToroidalSolidGrid` fills an axisymmetric torus with a triangular meridian
mesh. The first canonical vertex represents the entire magnetic axis.
A generated grid connects it to the first ring with a triangle fan.
A generated or imported meridian has a polygonal equipotential wall.
[Distributed CPU electrostatics](DISTRIBUTED_TOROIDAL_SOLID_ELECTROSTATIC.md)
uses MPI sectors and a shared field. [CUDA electrostatics](CUDA_TOROIDAL_SOLID_ELECTROSTATIC.md)
supports fixed meshes and strictly contained orbits.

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

## Rotating thermal equilibrium

The following initial condition solves for a grounded potential and
loads two kinetic populations on either mesh type.

```julia
laws = [(q=1, m=1, temperature=0.3, reference_density=1, angular_velocity=0.1),
        (q=-1, m=0.1, temperature=0.2, reference_density=1, angular_velocity=0)]
seed = toroidal_solid_rotating_equilibrium(mesh, laws; toroidal_samples=2)
model = ToroidalSolidElectrostaticPIC(mesh, seed.species; particle_boundary=:specular)
init!(model)
```

The target distribution depends on energy and axial angular momentum
through `exp(-(H-ΩLz)/T)`. Its mean velocity is ΩR in the toroidal direction.
Each population has its own charge, mass, temperature in energy units,
rotation and reference number density at R₀ and zero potential. The
density multiplier is `exp((mΩ²(R²-R₀²)/2-qφ)/T)`. The meridian rule uses
one physical volume centroid per triangle. Each toroidal sample at that
point carries 27 Cartesian markers from the three-node Gauss–Hermite
rule along each local cylindrical direction.

A damped Newton iteration solves for the free P1 potential. Its
matrix-free conjugate-gradient correction includes each population's
charge response. Every accepted correction reduces the squared norm
of the free residual with **rounded** marker weights. The final check
redeposits the returned particles. Inspect `seed.field.residual`,
`seed.field.tolerance`, `seed.iterations` and `seed.potential`.
Use `atol` to control near-neutral cancellation, and specify the same
permittivity and field tolerances on the PIC owner. Initialization there
solves again from the particles.

The initializer rejects unresolved thermal offsets, nonpositive stored
weights, exponents outside ±2048 and stalled or unconverged solves.
The equilibrium assumes stationary elastic walls. The quadrature, finite
mesh and time step introduce errors in a dynamic run. The
[CPU study](#independent-cpu-checks) checks the initial moments and weak
force balance. Long-time force balance still needs qualification.

## Import a meridian mesh

Pass physical `(R,Z)` vertex pairs and one-based triangle triples. The
mesh represents a convex polygonal disk at strictly positive major radius,
with `(R0,Z0)` as a supplied interior vertex.

```julia
vertices = [
    (2.0, -1.0), (4.0, -1.0), (4.0, 0.0), (4.0, 1.0),
    (2.0, 1.0), (3.0, 0.0), (2.6, 0.25),
]
triangles = [
    (6, 1, 2), (6, 2, 3), (6, 3, 4), (6, 4, 5),
    (6, 5, 7), (5, 1, 7), (1, 6, 7),
]
mesh = ToroidalSolidGrid(vertices, triangles; R0=3.0)
topology = toroidal_solid_topology(mesh)
input_density = ones(length(vertices))
charge = input_density[topology.input_vertex] .* topology.volume
potential = zeros(length(vertices))
toroidal_solid_poisson!(potential, mesh, charge)

ions = ParticleSet{3,Float64}(length(topology.triangles) + 1; q=1, m=1)
load_toroidal_solid_cold!(ions, mesh; number_density=1)
simulation = ToroidalSolidElectrostaticPIC(mesh, [ions]; particle_boundary=:specular)
init!(simulation)
```

Coordinates are stored at the requested `Float32` or `Float64` precision
before the exact geometry checks. Each clockwise triangle is reoriented.
An interior edge needs two opposing incidences and the exposed edges must
follow the entire counterclockwise convex hull. The constructor checks
the resulting disk and uses detached geometry. It rejects duplicate or
unused represented vertices, degenerate triangles and nonconforming
connectivity. The convex requirement matches the whole-flight intersection
of wall halfspaces used by the PIC mover.

The topology lists the axis first, then the remaining free vertices in
input order, then all boundary vertices counterclockwise starting at the
lexicographically smallest `(R,Z)`. `input_vertex` maps a canonical vertex
back to its input index. Supply nodal Poisson sources in canonical order.
Facet `k` joins wall vertex `k` to the next one cyclically. Use that facet
order for temperature data and collector masks. The order of the input
triangle list breaks exact element-edge ties in the particle gradient.
The scalar gather and charge scatter agree on either side of a common
edge.

Collinear wall vertices may subdivide a supporting line into distinct
material facets. The mover solves the supporting line once and selects
the exact finite segment containing the contact. A contact exactly at
a facet junction rejects the step. The field mesh retains each boundary
vertex for charge reaction and collector surface deposition.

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
weights and owner storage at initialization. The absorbing policy
compacts those same owner arrays as markers are collected. The retained
velocity phase is radial and axial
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
on the relative interior of the selected facet. The diagnostics retain the largest
bracket width in time, the largest bound on meridian contact error, and the
largest displacement bound for the truncated part of an incoming flight across
all contacts in the step. The latter two bounds are at most
`a*2^-precision(T)` per contact. `max_endpoint_snap` records the largest
meridian displacement from materializing an endpoint that lands on the
wall in the particle chart.

The lossless wall transfers zero ideal energy. The specular report records the
contact count and signed kinetic rounding from the reflected velocity and
restart point. Diagnostics also expose cumulative wall rounding and contact
count. The regular free-flight rounding term includes final chart storage.

Diagnostics distinguish ideal kick work, kick rounding, free-flight rounding
and field energy change. Their signed sum together with wall rounding equals
the exact change in stored canonical kinetic and electrostatic energy. The
energy and kick work of each particle usually enter as two Float64
numbers with a relative error near 2⁻¹⁰⁰. Near or beyond the exponent
limits, a short binary rational carries about 106 bits with an independent
exponent. For example, four unit masses with axial speed 2⁻⁵³⁷ contribute
2⁻¹⁰⁷³ in total even when each sector holds only one particle. The sums
are exact for these short terms. Previously a tiny term could round to
zero before summation. A saved energy or kick report affected by that
loss can fail the current replay and must be regenerated. Charge
summed over the full nodal support is invariant. Carried axial angular
momentum is invariant for the specular and normal-only responses. The P1
force can jump across element faces, so the work receipt remains part of the
numerical result. Subtracting the cumulative electric change from the
present field energy must recover a nonnegative part of the initial
total. The same bound applies to the initial kinetic share in the solid
hybrid after removing cumulative ion work and its kinetic time defect.
A transfer between two signed terms can preserve the total while
violating one of these bounds. Live diagnostics, steps and restore
check them separately.

### Passive normal restitution

Set `normal_restitution=e` with `particle_boundary=:specular` to contract
the normal velocity on every facet. The coefficient must stay in
`(0,1]` at grid precision. A nonunit input must remain distinct from
one after conversion. One uses the lossless specular path.

After certifying a unique impact, the mover materializes the incoming
meridional velocity `u=(v_R,v_Z)` at the contact. It applies the
stationary law `u' = u − (1+e)(n⋅u)n/|n|²` with the selected facet normal
`n`. The ideal tangential velocity and the carried `ell=R*vφ` are
unchanged by the response. The outgoing representation must point
strictly inward and satisfy both the incident meridional energy bound
and the full kinetic bound at the rational anchor. If nearest rounding
would exceed either bound, the components round toward zero. Failure
to store a passive inward release rejects the step. The same contact
budget, corner rejection, positive major radius and full-flight
admission apply through successive rebounds.

For weighted mass `M`, the ideal heat at a contact is
`M*(1−e²)*(n⋅u)²/(2|n|²)`. The represented heat is the exact decrease
of the carried kinetic energy between that leg and its outgoing anchor.
The signed wall rounding is ideal heat minus represented heat. The
impulse received by the wall is `M*(u−u')` using the represented
meridional velocities. Its components use the local radial and axial
basis. There is no azimuthal impulse. Any final position snap is still
accounted for in the ordinary drift rounding.

Diagnostics give the latest and cumulative contact counts, signed
meridional impulse, ideal heat and represented heat in polygon facet order.
The signed `wall_work` is minus the ideal heat. Together with wall
rounding and the ordinary kick, drift and field channels it closes the
exact stored energy change.

### Passive tangential restitution

With `particle_boundary=:specular`, `poloidal_restitution=e_p` and
`toroidal_restitution=e_φ` retain the stated fractions of the two tangent
components after a contact. Each is in `[0,1]` at grid precision. Zero
stops that tangent component at the anchor and one keeps it. Both can
combine with `normal_restitution=e_n`.

For represented incoming meridian velocity `u`, let
`u_n=(n⋅u)n/|n|²` and `u_p=u−u_n`. The meridian response is
`e_p*u_p−e_n*u_n`. At major radius `R_a` of the certified anchor, the
toroidal velocities are `ell_in/R_a` and `ell_out/R_a`, where the
exact carried value is updated by `ell_out=e_φ*ell_in`. Each later
contact traces from the preceding inward release and its updated
`ell`. Intersecting candidate time brackets are ordered by exact root
comparison. A genuinely simultaneous facet corner rejects the step.
The rounded release must remain inward and passive in both meridian
energy and the full carried kinetic energy. An endpoint stored on the
wall must also pass the full energy check at its stored radius.

Each facet receipt reports ideal heat by normal, poloidal and toroidal
component. Their respective per-unit-mass terms are
`(1−e_n²)|u_n|²/2`, `(1−e_p²)|u_p|²/2` and
`(ell_in²−ell_out²)/(2R_a²)`. The three signed impulse components
use the local radial, axial and toroidal basis. The wall also gains the
exact axial angular impulse `M*(ell_in−ell_out)`. The difference
between ideal and represented heat remains in wall rounding. The
diagnostics retain both the latest and cumulative facet receipts and
close stored axial angular momentum against cumulative wall torque.

### Diffuse thermal re-emission

Set `particle_boundary=:thermal`, a positive wall energy
`wall_temperature=k_B*T_wall` and an integer `wall_seed`. The
temperature can be uniform or a tuple or vector in canonical poloidal
facet order. Each contact re-emits the entire marker. Its charge,
weight, ID and tag follow that marker through the remainder of the step.

For physical species mass `m`, the inward speed `s` has density
`(m/θ)*s*exp(-m*s²/(2θ))` on `s>0`, where `θ=wall_temperature`.
The independent poloidal and toroidal tangents are centered normal
draws with variance `θ/m`. In the meridian the outgoing sample
combines the inward normal with the rotated tangent before rounding in
the radial and axial basis. The stored velocity must point strictly
inward. The model carries the exact `ell=R_anchor*vφ` from the sample
through each remaining flight.

The draws use a fixed seed and the accepted step number, population,
marker slot, facet, contact ordinal and component lane. Repeated
impacts use their own addresses. The order of the fixed marker slots
is part of the phase. A failed interval advances neither the clock nor
the next draw address. The contact receipt gives its sampled velocity
in the form `(inward_speed, poloidal_velocity, toroidal_velocity)`,
its elapsed lower bracket and time width. The existing unique-contact,
corner and inward-release rules apply at each impact.

`toroidal_solid_diagnostics(model).thermal_wall` gives latest and
cumulative receipts. The wall gains the signed local radial, axial and
toroidal impulse and the signed axial angular impulse
`M*(ell_in−ell_out)`. Heat is signed incoming minus outgoing energy.
Each facet reports separate ideal normal, poloidal and toroidal heat
and the represented full kinetic change at its release anchor.
The difference stays in wall rounding. The thermal bath can supply
energy to the plasma, and the exact stored energy and axial angular
momentum balances include that exchange.

### Grounded collecting facets

```julia
collectors = [isodd(i) for i in 1:mesh.poloidal_cells]
collector = ToroidalSolidElectrostaticPIC(
    mesh, [ions]; particle_boundary=:absorbing, absorbing_facets=collectors,
)
init!(collector)
step!(collector, 1e-4)
collection = toroidal_solid_diagnostics(collector).absorption
```

Omit `absorbing_facets` to collect on every facet. A Boolean mask follows
canonical poloidal facet order. Each `false` facet reflects specularly by
default or re-emits diffusely when `wall_temperature` and `wall_seed`
are supplied.
The mover orders the first outward contact against all competing facets
before choosing the response. A reflection traces the remaining time
with the same exact carried angular momentum. A collector terminates the
trajectory with no closing kick on that marker. An unresolved corner,
unrepresentable incidence or exhausted contact budget rejects the step
without publishing particle, field or wall changes.

The collector stores a contact's original population, slot, ID and tag,
facet, contact ordinal, elapsed time bracket, rational meridian anchor,
represented turn, local incident velocity and exact carried angular
momentum. Surviving markers retain their original order and provenance,
even across repeated losses. The latest contact ledger is ordered by
population and original slot. The time bracket describes the current
represented orbit, including any materialized preceding reflections.
The shared contact report gives the bounds on the time and position
materialization. A population may become empty and still has a logical
owner and an original slot inventory.

A marker of charge `Q` intercepted at fraction `s` along its facet
adds `Q*(1−s)` and `Q*s` to the two boundary vertices. The solver
cross-checks these values against full P1 scatter at the contact. The
reported `weak_charge_transport` satisfies the exact nodal balance

```text
closing_live_charge − opening_live_charge + collected_charge_increment
    = integrated_current_paired_with_grad_lambda
```

For a continuous P1 test function, the right-hand side equals the
weighted change of its endpoint values along each represented orbit.
This is the weak integrated current on the scalar charge basis. The
Poisson step receives live marker charge only. The grounded Dirichlet
reaction remains a field diagnostic. The accumulated surface load
records signed charge delivered to ground and does not impose a
floating surface potential or modify the Poisson boundary data.

For each absorbed marker with weight `w`, species mass `m`, local
incident velocity `v` and carried `ell`, the collecting facet gains
mass `w*m`, impulse `w*m*v`, axial angular impulse `w*m*ell` and
kinetic energy `w*m*|v|²/2`. The signed `wall_work` is minus the
collected kinetic energy. The difference between the represented contact
kinetic energy and the carried flight energy goes into wall rounding.
The exact live-plus-collected axial angular momentum is invariant.
Collecting-facet receipts exclude specular impulse. All contacts share
the contact budget and contribute to the wall rounding report.
Diagnostics give the cumulative facet and nodal loads and mean collected
charge per revolved facet area. The area equals `τ*(R_a+R_b)*|b−a|/2`
for the facet's meridian endpoints, with `τ=T(2π)`. The area and density
views are rounded at grid precision and the squared area is exact.
Diagnostics reject overflow or a nonzero area or density rounding to zero.

### Mixed collection and thermal re-emission

```julia
mixed = ToroidalSolidElectrostaticPIC(
    mesh, [ions]; particle_boundary=:absorbing, absorbing_facets=collectors,
    wall_temperature=0.01, wall_seed=2026,
)
init!(mixed)
step!(mixed, 1e-4)
wall = toroidal_solid_diagnostics(mixed)
```

The mask assigns collection to `true` facets and diffuse re-emission
to `false` facets. The temperature can be uniform or supplied in full
facet order. The sampler uses the temperature only on the re-emitting
facets. An all-collecting mask makes no thermal draws, and an
all-re-emitting mask keeps the full marker inventory. Both responses
share earliest-contact ordering and the per-marker budget. A thermal
release may be followed by another release or by collection in the same
step. If collected, the marker transfers the angular momentum carried
after all of its previous releases.

The committed step number and original population and slot address
each thermal draw along with facet, contact ordinal and component
lane. Removing another marker leaves these addresses intact.
`wall.thermal_wall.contacts` includes the sampled address, stable
ID and tag, meridian anchor and exact incoming and outgoing `ell`.
`wall.last_report.absorbed` records the terminal collector contacts.
The accepted update checks per-marker angular continuity through the
ordered thermal events into the surviving phase or final capture, and
checks the summed thermal torque by facet. Failed steps retain the
previous draw addresses.

The check for weak integrated current uses the net live and collected
endpoint charges. At a thermal contact the whole marker continues from
the contact anchor with its original charge, so the two incident basis
contributions cancel there. The mixed wall's signed work is minus the
sum of collected kinetic energy and ideal thermal heat. Thermal heat
can have either sign. Thermal representational rounding and
`last_report.collection_rounding` give the total wall rounding.
The thermal and collection receipts retain separate impulse and energy
channels. The top-level `wall.axial_angular_impulse` sums the two
channels and closes the carried live axial momentum.

### Restart

Raw checkpoints and archives bind the represented mesh, species and grounded
policy. They retain the canonical phase, exact carried angular momenta,
complete potential and charge, clock, work, and latest opening phase.
The restore path validates the stored Poisson rows, charge and wall reaction
and replays the latest kick, polygon flight and field solve before publishing.
Elastic specular schema 2 binds the wall policy and contact budget and
replays the latest reflection count, signed rounding and materialization
bounds. Passive restitution uses schema 3 and binds its represented
coefficient. Restore replays the latest endpoints and facet receipts.
Earlier exchanges are checked against the cumulative contact and heat
balances and the sign of the outward normal impulse on each facet.
Tangential restitution uses schema 4. It stores the opening and closing
carried angular momenta separately and binds all three coefficients.
Replay checks both the endpoint angular momenta and the ordered contact
receipts before accepting the restored step.
Thermal re-emission uses schema 5. It binds the represented temperatures,
seed and sampler runtime. Restore replays the accepted step from the
opening field, particles and carried angular momenta, including all draw
addresses, sampled velocities and facet work.
Collection uses schema 6. It binds the facet mask, immutable seed weights,
original ID and tag inventory, compact opening and closing slot maps,
exact angular phase, latest contacts and cumulative facet and nodal
deposits. Restore independently rebuilds both live P1 deposits and replays
the opening-to-closing transition, including the lost slots and weak
charge balance. Supply a destination constructed with the original fixed
population counts, weights and storage types. Restore may resize its
live arrays to the saved count.
Mixed thermal collection uses schema 7. It additionally binds the
prescribed temperatures, seed and sampler runtime, the latest diffuse
contact witnesses and the cumulative thermal facet receipts. Restore
replays both responses in order from the opening phase using the
saved accepted step number. For imported meshes the corresponding
schemas are 8–14. The checkpoint binds the exact represented vertices,
canonical numbering, triangle order and facet partition. Construct the
destination with matching imported geometry, populations and wall
configuration before restore. The latest-step replay uses the same
element ownership and material-facet selection.

The tests cover each part in Float64, and the mesh, the cold load and the
Poisson convergence also in Float32.

- [`test/meshes/toroidal_solid_mesh.jl`](../test/meshes/toroidal_solid_mesh.jl):
  volumes, renumbered imports, point location, deposit, gather and the cold load.
- [`test/fields/toroidal_solid_poisson.jl`](../test/fields/toroidal_solid_poisson.jl):
  Gauss' law at every vertex and second-order convergence.
- [`test/initial_conditions/toroidal_solid_rotating.jl`](../test/initial_conditions/toroidal_solid_rotating.jl):
  the Maxwell–Boltzmann law of each rotating population.
- [`test/models/toroidal_solid_electrostatic.jl`](../test/models/toroidal_solid_electrostatic.jl):
  elastic and passive contacts against high-precision Cartesian flights,
  inner-wall grazing and an excursion between admissible endpoints,
  contacts at the end of a step, rejected corners, opposite charges and
  zero-weight capture, thermal emission at two incident angles, capture
  after re-emission, the electric force and the energy order.
- [`test/models/toroidal_solid_electrostatic_restart.jl`](../test/models/toroidal_solid_electrostatic_restart.jl):
  raw and archive restarts and damaged files for every law of the wall,
  plus a Float32 mixed-wall restart after one marker is collected.

The incident-angle check compares identical draw addresses at one facet.
Statistical tests across angles, Float32 restarts for the other wall laws
and refinement on unstructured imported meshes remain due. Secondary
emission and evolving surface temperature remain open.

## Axisymmetric Hall induction

`ToroidalSolidHall` evolves a magnetic field on the same generated or
imported triangular meridian. The model prescribes a positive electron
number density, neglects electron inertia and uses coherent units.
The default electron MHD model has stationary ions and no pressure force. Supply the permeability, positive elementary charge, and optional
constant nonnegative Ohmic resistivity in those units. Density can be
uniform or given per canonical triangle.

```julia
mesh = ToroidalSolidGrid((4, 16); R0=3.0, a=1.0)
topology = toroidal_solid_topology(mesh)
psi = zeros(length(topology.meridian))
psi[1] = 0.01
hall = ToroidalSolidHall(mesh; poloidal_flux=psi, electron_density=1.0,
    elementary_charge=1.0, permeability=1.0, resistivity=0.002)
step!(hall, 1e-4)
report = toroidal_solid_diagnostics(hall)
fields = toroidal_solid_hall_fields(hall)
save_checkpoint("solid-hall.bin", hall)
```

The canonical nodal quantity `psi=R*Aphi` determines the poloidal field
`(B_R,B_Z)=(-∂Z psi,∂R psi)/R`. Piecewise-linear `psi` yields matching
normal flux at each shared edge and zero divergence in every element.
Its wall values are zero, giving zero normal magnetic field on the wall.
A second degree of freedom is the signed toroidal magnetic flux in each
triangle. It scales that triangle's `1/R` toroidal basis. The normalization
uses the same three positive meridian quadrature points as the field
pairings. A spatially constant `R*Bphi` is a discrete curl-free mode.
Both cochains default to zero and remain rational through all time stages.
Each geometric factor is rounded once to a binary number of 128 bits. The
discrete identities below hold for these stored factors, because every
operator uses the same ones.

The electric field uses oriented meridian Whitney edge voltages and nodal
values of `R*Ephi`. The wall has zero tangential electric trace in both
directions. The toroidal flux rate is the oriented meridian voltage around
the triangle, positive for a counterclockwise traversal in `(R,Z)`.
Internal voltages cancel in the sum, preserving net toroidal flux exactly.
The poloidal flux rate is `-R*Ephi`.

Ampère's volume current is projected into the same constrained electric
space using the negative adjoint of this Faraday rate and the magnetic
energy metric. Testing the curl-adjoint load against discrete gradients
gives zero. The diagnostic reports the weak divergence of the materialized
current after its mass solve. The volume projection omits a separate wall
surface current. The electron drift gives

```text
E = (J × B)/(e n_e) + η J − u_i × B − ∇p_e/(e n_e).
```

The optional `angular_velocity` and nonnegative `electron_pressure`
are time-independent scalars or P1 values in canonical vertex order.
The toroidal ion velocity is `u_i = R Ω e_phi`. The motional term
reduces to `−Ω ∇psi`, so its meridian edge loads are linear in the
current stage's poloidal flux. The solver assembles this sparse map
and the fixed pressure load once. A constant pressure gives zero load.
Varying density by triangle allows a pressure-driven curl. The electric
field still has zero tangential trace at the wall.

The model prescribes these profiles externally. Ion momentum and
electron pressure are not evolved, and arbitrary profiles need not be
force-balanced equilibria. The diagnostics give instantaneous
`rotation_power` and `pressure_power`. Each is the negative pairing
of its electric load with the projected current. Positive work supplies
magnetic energy.

The same volume quadrature and basis pair this row with the current,
so the ideal Hall term does zero discrete work. Ampère and Ohm mass solves
check their original rows independently. Set `rtol` for the relative
component of both tests and `ampere_atol` or `ohm_atol` for an absolute
tolerance in the corresponding generalized source units.

The explicit RK4 step evaluates the coupled field at every stage and
checks the closing state before publishing. There is no automatic
stiffness controller. Choose the timestep to resolve the Hall and
Ohmic dynamics and check time and mesh refinement. The work diagnostic
reports nonnegative Ohmic heat and two signed defects. One comes from the
projected mass solves. The other is the difference between magnetic
energy change and the RK4 integral of magnetic power. Their identity is

```text
magnetic_energy_change + ohmic_heat = rotation_work + pressure_work
                                    + solve_defect + time_defect.
```

The two drive terms are absent and zero in the undriven model.
Ohmic heat leaves the field model for a prescribed thermal sink.
Magnetic, electric and current samples are in `(R, toroidal, Z)` order.
The electric and current vectors contain the free vertex values
(`R*Ephi` and `R*Jphi`) followed by the integrals on the listed oriented
interior edges. Cochains and samples returned by the accessor are detached.
Multiplying the reported `toroidal_flux_weights` by a constant seeds the
discrete curl-free toroidal field on the same mesh.

Raw checkpoints and archives use `:toroidal_solid_hall` schema 1 when
both drive profiles vanish. Schema 2 binds the two nonzero or mixed
profiles and their signed work. Restore matches the mesh, closure,
tolerances and boundary policy. It reconstructs
the latest opening fields, replays all RK4 stages, and checks closing
cochains, the clock, conserved flux and signed work before publication.
Restore requires compatible represented mass solves. The
[induction tests](../test/models/toroidal_solid_hall.jl) use an imported mesh.
They check the weak laws of Ampère and Ohm for every test function, with
rotation and pressure, and Faraday's law and the work in a very short step.
They also check the vacuum harmonic, the decay of two resistive modes on two
meshes, the energy order, rejected steps and the restart.

Local toroidal flux converges slowly under Hall drift. For
`R*Bphi = 1 + (1-r^2)^3/2` an independent Float64 port gave these errors
against the exact characteristic solution.

| Mesh | Rate of the Z moment | Local field at t = 1/8, relative to the bump |
|---|---:|---:|
| (2, 8) | 24.1% | 6.2% |
| (3, 12) | 9.5% | 5.9% |
| (4, 16) | 4.9% | 5.7% |
| (6, 24) | 1.9% | 4.8% |
| (8, 32) | not measured | 4.1% |

The largest oscillation rate of the linearized toroidal field grew from 13 to
293 over these meshes, close to the inverse square of the spacing. RK4 needs
`dt` times this rate below 2.8. Use integrated quantities for convergence, or
enough resistivity to damp the shortest scales.

## Live-ion Hall hybrid PIC

`ToroidalSolidHybridPIC` couples ideal Hall induction to moving kinetic
ions on the same generated or imported solid meridian. It uses cold,
massless electrons and quasineutrality. The model owns a copy of the
initial ion populations. Give positive charge and mass, nonnegative
number weights, chart positions `(R-R0,Z-Z0,toroidal_turn)`, and
Cartesian seed velocities.

```julia
mesh = ToroidalSolidGrid((4, 16); R0=3.0, a=1.0)
topology = toroidal_solid_topology(mesh)
ions = ParticleSet{3,Float64}(length(topology.triangles) + 1; q=1, m=1)
load_toroidal_solid_cold!(ions, mesh; number_density=1)
psi = zeros(length(topology.meridian))
psi[1] = 0.01
model = ToroidalSolidHybridPIC(mesh, ions; poloidal_flux=psi, permeability=1)
step!(model, 1e-4)
fields_and_ions = toroidal_solid_hybrid_snapshot(model)
work = toroidal_solid_diagnostics(model)
save_checkpoint("solid-hybrid.bin", model)
```

The magnetic state is the poloidal vertex flux and toroidal triangle
flux described above. The same stationary PEC electric trace gives zero
normal poloidal magnetic flux at the wall and preserves net toroidal
magnetic flux. The live-ion model keeps one fixed geometry and admits
only trajectories contained in its convex meridian. Its RK stages and
the convex hull of its reconstructed meridian flight are checked before
publication. It does not include wall reflection or capture,
finite electron pressure, or resistive momentum exchange.

Charge scatter uses the P1 barycentric weights. The ion current feeds
the dual of the same Whitney and toroidal electric basis that the mover
gathers. It is paired with the actual represented stage velocities.
The current projection therefore checks the exact instantaneous free
vertex charge-rate identity. Electron charge density magnitude is
`e*n_e = Σ_i λ_i Q_i/V_i + background_charge_density`, with the
vertex-lumped volumes `V_i`. An optional uniform immobile background
contributes charge and no current. All Hall quadrature densities must
be positive at every stage. The explicit macro-step continuity defect
compares the actual endpoint nodal charge change with the RK4 integral
of the instantaneous particle charge rate.

The first mass solve projects the curl-adjoint Ampère load minus the
ion-current load, so the represented relative current is `J-J_i`.
The Ohm solve projects `(J-J_i) × B/(e*n_e)` with the same electric
mass. This ideal Hall term has zero discrete work against `J-J_i`.
The finite mass solves keep a signed residual-work receipt.

The ion mover advances radial and axial Lorentz acceleration, including
the radial cylindrical metric term, and advances the toroidal turn
using the toroidal velocity. Faraday and the matched flux gather give

```text
Pφ = m R vφ + q ψ
vφ = (Pφ − q ψ)/(m R).
```

The model rounds `Pφ` once at initialization and then keeps it
unchanged. It reconstructs `vφ` at each stage. Both operations target
128 significant binary digits. The rounding rule uses the numerator
and denominator bit lengths separately and can retain one extra bit.
The model measures kinetic energy in the cylindrical phase after
initial Cartesian projection. The snapshot gives detached Cartesian
velocity views and the carried canonical momenta. These velocity views
are rounded at materialization.

Magnetic power plus ion electric work equals the mass-solve residual
work at each stage. The diagnostic reports the signed ion work, mass
solve work and separate magnetic and kinetic time-integration defects.
The two time defects and the mass-solve work close the total represented
energy change. Use orbit, mesh and timestep refinement to assess
accuracy, especially across element edges where P1 magnetic gradients
can jump.

Raw checkpoints and checksummed archives use
`:toroidal_solid_hybrid_pic` schema 1. Restore binds the geometry,
boundary, mass-solve policy and particle inventory. It rejects carried
momenta outside the binary precision bound, even when the extra digits
would disappear from the reconstructed velocity. Every operation checks
the owned masses, charges, weights, IDs and tags against the fixed
inventory. Restore replays the latest coupled RK4 advance from the
saved opening cochains and
canonical particle phase, then checks closing particles, charge,
fields and signed work before publishing. The
[hybrid tests](../test/models/toroidal_solid_hybrid_pic.jl) check the weak laws of
Ampère and Ohm with two ion species, and the acceleration of an ion of each
species in every triangle. They also check the energy order, the charge, flux
and canonical momentum of ions that cross triangles, rejected steps and the
restart. A cold compressional wave with Hall drift is compared with a
continuous linear solution on two meshes.

## Independent CPU checks

Run [the solid torus study](../benchmark/solid_torus_science.jl) with
`julia --threads=1 --project=. benchmark/solid_torus_science.jl`. In the
Benchmarks workflow set `scripts` to `["solid_torus_science.jl"]`. Inspect
the script step and its results artifact. A failed job can leave the
overall workflow green.

The following tests target P20, M037 and support row F37. The comparison
starts from revision `a518a88ca823`. These are predeclared checks for
serial Float64 runs. They have no sampling uncertainty.

* On an imported rectangular fan, the grounded potential has one free
  value. An independent scalar root solve checks a charged rotating
  equilibrium to relative error below `1e-9`. A separate single-marker
  experiment reduces the self-consistent vertical force to a harmonic
  oscillator. Check the field and the orbit with 4, 8 and 16 steps.
  The largest error must stay below `dt²/16` and the two successive
  orders must lie between 1.9 and 2.1.
* Two counter-rotating species have equal exponential densities and
  cancel pointwise. On imported squares with 2, 4 and 8 cells per side,
  compare number and angular momentum with continuous integrals. Test radial
  force balance in weak form. Centroid quadrature integrates constants
  and linear functions exactly. Require order above 1.5 on each doubling
  and final relative moment errors below 2%. Normalize the force residual
  by the integrated pressure and require less than 4%.
* For the smooth toroidal Hall perturbation above, measure vertical
  transport on meshes `(2,8)`, `(4,16)` and `(6,24)`.
  The initial slope of the vertical moment of toroidal flux
  is negative. Require decreasing error, order above one over the full
  range and final relative error below 10%. This screen uses the
  integrated rates in the table above. It does not test local convergence.
* On the imported fan, compare the evolving fluxes and the live ion
  orbit with a dense Cartesian reference using the same spatial weak
  equations. The initial Cartesian acceleration extrapolated from two
  short flights must agree to absolute error below `5e-8`. Require
  nonzero field and particle changes, errors below
  `5e-6` at 16 steps and orders between 3.25 and 4.75 on both doublings
  from 4 steps. Compare the reference at 256 and 512 steps. Their
  disagreement must stay below 1% of the smallest measured error.

The script reports elapsed time, allocation and process peak memory
for these small cases. It targets one hosted CPU job within the
workflow's 14 GiB and 180 minute limits. These measurements include
compilation where applicable. Paired production resource measurements,
long-time force balance, distributed and device execution remain separate.

The [CPU study at `060adedc`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51893718067/job/160440903721)
passed. The independent root was 0.285915394364859 and the relative
potential error was 6.66 × 10⁻¹⁴. The oscillator orders were 2.002 and
2.000. On the finest rotating mesh, the relative errors were 0.167% for
number, 0.380% for angular momentum and 1.329% for force balance.

The integrated Hall rate converged with order 2.30 and a final error
of 1.92%. The moving-ion run agreed with the initial Cartesian
acceleration to 5.33 × 10⁻¹¹. At 16 steps, the largest field and orbit
errors were 4.62 × 10⁻¹¹ and 1.20 × 10⁻⁹ or less. The orbit orders
were 4.074 and 4.040. Canonical momentum and the eight-step restart
check passed.
