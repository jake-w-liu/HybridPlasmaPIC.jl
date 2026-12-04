# Coupled toroidal annulus hybrid

`ToroidalAnnulusHybridPIC` evolves full-f kinetic ions, primary magnetic flux
and scalar electron pressure on a bounded circular or vertically elongated
toroidal annulus.
Every classical RK4 stage deposits all populations and recalculates their common
fields. The radial boundary represents stationary equipotential electrical
contacts with prescribed incoming electron-pressure reservoirs.

The implemented geometry has a hollow inner boundary, stationary electrical
contacts, stationary elastic or normal restitution ion walls, and diffuse
thermal ion walls with optional azimuthal rotation. The inner and outer
faces can use independent ion wall laws and diffuse-wall rotation speeds.
Solid-axis topology, closed electron thermal
walls, boundary-qualified equilibria, general shaped or imported
geometries, and distributed/device execution remain open. Compiler,
formatting, runtime, numerical, boundary-stability, convergence and resource
acceptance are **unverified** until the frozen implementation passes its
independent remote gates. Source implementation and exact work accounting alone
do not establish scientific acceptance.

## Setup and synchronous phase

```julia
using HybridPlasmaPIC

T = Float64
n = (5, 5, 5)
M = (2, 1, 1)
mesh = ToroidalAnnulusGrid(n; R0=3, r_inner=0.5, r_outer=1, T=T)
N = (n[1] - 1) * n[2] * n[3] * prod(M)
ions = ParticleSet{3,T}(N; q=1, m=1)
load_toroidal_annulus_cold!(ions, mesh;
    number_density=1, velocity=(0,0,0), particles_per_cell=M)
species = [ions]
beta0 = toroidal_annulus_vacuum_flux(mesh; strength=1)
simulation = ToroidalAnnulusHybridPIC(mesh, species;
    closure=EvolvingElectrons{T}(T(5)/T(3)), beta0=beta0, pe0=T(0.1),
    pressure_reservoir=(T(0.1), T(0.1)))
init!(simulation, species)
step!(simulation, species, T(1e-4))
report = toroidal_annulus_diagnostics(simulation, species)
save_checkpoint("annulus.bin", simulation, species)
load_checkpoint!(simulation, species, "annulus.bin")
archive_run("annulus-run.bin", simulation, species; rng_seed=0)
load_archive!(simulation, species, "annulus-run.bin")
```

This is an unexecuted API illustration. Its parameters and timestep are not a
validated equilibrium or timestep recommendation. Measure source, force,
boundary and refinement errors for the physical problem being studied.

The admitted storage is ordinary CPU Float32/Float64 arrays, with nearest
rounding and gradual underflow. At least three radial nodes and odd periodic
sizes of at least three are required. The logical radial interval is closed;
the two angular coordinates use normalized turns in `[0,1)`.

Bound `ParticleSet.x` holds logical `(xi,u,v)` positions. Its three velocity
components are physical Cartesian components. Positions, velocities, primary
`beta` and electron pressure share the same integer global time. There is no
half-step priming or field subcycling. By default four coupled RK4 stages evolve
all these primaries. A fifth endpoint refresh synchronizes derived fields and admission
receipts without entering the four-stage work quadrature. Positive macro
durations may vary. Zero duration validates the phase and is a no-op; negative,
nonfinite, disappearing nonzero or clock-nonadvancing durations reject.

Call either particle loader before binding a simulation. Ordered species owners,
component identities, counts, positive q/m and nonnegative physical number
weights are fixed after binding. Empty individual populations and zero-weight
tracers are allowed, but the complete collection must deposit positive actual
density at every node. No density floor or vacuum fill is supplied. Explicit
`init!` admits changed evolving primary data and resets the clock and work ledger
within the same fixed configuration. Changing geometry, source inventory,
closure, boundary data or tolerances requires a matching new model.

## Coordinates, metric and cold loading

The physical map uses `r = r_inner + xi` and vertical elongation
`kappa = mesh.elongation`. Unit elongation gives the circular annulus.

```text
theta = 2*pi*u; phi = 2*pi*v
x = ((R0+r*cos(theta))*cos(phi),
     (R0+r*cos(theta))*sin(phi), kappa*r*sin(theta))
```

The geometry requires `0 < r_inner < r_outer < R0`, positive distinct
represented radial nodes, finite admitted transforms, and `kappa > 0`.
A shaped mesh also requires distinct representable vertical radii
`kappa*r`. The hollow inner boundary excludes the poloidal coordinate
singularity, and the bound on `r_outer` keeps cylindrical radius positive.
`to_cartesian(mesh, logical_tuple)` and `to_logical(mesh, Cartesian_tuple)`
use this annular coordinate contract. On a shaped mesh the inverse classifies
the stored Cartesian point against both radii before rounding. The returned
radius uses the original nested-root comparisons with the mesh precision's
round-to-nearest rule.
There is no exact floating-point map/inverse identity or tolerance that moves an
out-of-domain particle into the radial interval.

The canonical `MixedShockOperators` owns SBP-(2,1) radial nodes and derivatives,
with periodic transverse derivatives and logical lengths `(ell,1,1)`, where
`ell=r_outer-r_inner`. Bounded-turn trigonometry and the represented angular
factor `tau=T(2*pi)` define the actual metric. With
`R=R0+r*cos(theta)`, the circular map uses
`h=(1,tau*r,tau*R)`, `J=prod(h)` and `Gii=hi^2`.
Products and divisions retain the represented factors through exact rational
completion before final materialization.

For coordinate order `(r,theta,phi)`, the basis is left-handed, so the curl
orientation is `sigma=-1`. Positive physical volume is separate from this
orientation. The primary magnetic field is `beta^i=J*B^i`.
Its covector is `B_cov=G*beta/J`, with the full metric on shaped meshes.
The public B/current/electric/velocity fields are Cartesian. `simulation.fields.Eohm` retains the raw Ohm result;
`simulation.fields.E` is the controlled Cartesian field called Eused below, and
`simulation.fields.Ecov` is its separately retained covector called eused below.
Faraday consumes that covector.

Nodal logical quadrature is `Hradial[i]*du*dv`; physical volume is that measure
times the same actual J. On either geometry the positive-radial area vector
per logical face quadrature point is `J*grad(xi)*du*dv`. The inner outward
normal reverses that sign. Diagnostics observe the difference between
metric primary magnetic energy and rounded Cartesian snapshot energy. Collocated flux arrays
have no independent staggered face degrees of freedom or asserted exact local
finite-volume Gauss law.

### Vertically elongated cross section

Set `elongation=1.6` on `ToroidalAnnulusGrid` to stretch Z while leaving
the horizontal radii fixed. The nonunit branch forms exact rational unit
directions from each represented sine/cosine pair before using it in the map
and metric. Write `a_i` for the Cartesian coordinate tangents and `a^i`
for their reciprocal frame, and use `s=sin(theta)`, `c=cos(theta)` and
`h_u=tau*r`. The represented metric and Jacobian satisfy

```text
G_rr = c² + kappa²*s²
G_ru = h_u*(kappa²-1)*s*c
G_uu = h_u²*(s² + kappa²*c²)
G_vv = (tau*R)²
J    = kappa*tau²*r*R
```

The toroidal direction is orthogonal to both poloidal directions.
The solver uses the complete Gram matrix for magnetic covectors and energy,
the reciprocal frame for pressure gradients and logical ion drift, and
`J*a^i·u_e` for electron volume flux. Curl and divergence still act on
the logical covectors and primary fluxes. The metric and both frames use
the same represented major radius. Cartesian Lorentz acceleration and
particle work use physical velocities and fields. The radial contact
projects the Ohm field onto the physical normal and uses the same oriented
area vector to measure outward current, Poynting and enthalpy work.

Cold, rotating and canonical loads use the shaped volume. The equilibrium importer
samples the physical `Z=kappa*r*sin(theta)`; the poloidal flux still comes
from the discrete curl of `A_v`. The shaped inverse evaluates admissibility
using the original Cartesian sample in the elliptical meridian. Rounded
Cartesian surface coordinates can fall outside the exact admitted interval.

For `particles_per_cell=M`, the cold loader requires
`(Nr-1)*Nu*Nv*prod(M)` existing particles. It uses adjacent actual logical node
coordinates, with the last angular cell ending at one turn. Markers occupy a
quiet lattice of strict subcell interiors; a coordinate that rounds onto a
subcell edge rejects. At each actual prepared marker it assigns physical number
weight `number_density*J(marker)*logical_cell_volume/prod(M)` and the supplied
constant Cartesian drift. Each complete weight is materialized once. All input,
storage, alias, position and weight checks precede public stores. IDs and tags
are preserved, and retained charge and mass must be finite positive values.
Old positions, velocities and weights may be stale because the complete load
replaces them. The loader neither assigns nor promises uniform deposited density.

`toroidal_annulus_vacuum_flux` returns independent primary arrays for the analytic
profile `B=(strength/R)*e_phi`. Only component three is seeded, from the same
nodal factors as `beta3=J*strength/(h3*R)`. The phi-independent analytic profile
provides a baseline seed; its actual differentiated current, force and discrete
equilibrium residual must be measured. Cold stationary ions and constant
pressure do not constitute a solved toroidal equilibrium.

### Imported axisymmetric magnetic seed

Pass an axisymmetric equilibrium table to the solver constructor to seed both
poloidal and toroidal magnetic fields on the existing annulus. `R_data` and
`Z_data` contain the cylindrical axes. `psi_RZ[i,j]` is the poloidal flux per
radian at `(R_data[i], Z_data[j])`. `F` is the signed toroidal profile
`R*B_phi` in the same normalization as the model.

```julia
magnetic_seed = (
    R = R_data,
    Z = Z_data,
    psi = psi_RZ,
    F = (psi = psi_profile, values = F_profile),
)
simulation = ToroidalAnnulusHybridPIC(mesh, species;
    axisymmetric_equilibrium = magnetic_seed,
    pe0 = electron_pressure,
    pressure_reservoir = (p_inner, p_outer))
init!(simulation, species)
```

For an EFIT or other standard ASCII G-EQDSK file, construct the same seed
with `read_toroidal_geqdsk("gfile"; z_origin=:magnetic_axis)`. The reader uses
the dimensions, rectangular flux grid and ordered axis-to-boundary `F`
profile from the magnetic records. It reads the required magnetic prefix in
fixed-width or whitespace-separated form, including Fortran D exponents.
The table is in metres, Wb/rad and T·m. Set `flux_units=:total` when the file
uses total poloidal flux. Set `poloidal_sign` or `toroidal_sign` to `-1`
when the source convention requires that orientation change. Use
`z_origin` to place the annulus at an explicit cylindrical height, or
choose a zero-centred table with `:magnetic_axis`.
[Original G-EQDSK format](https://w3.pppl.gov/ntcc/TORAY/G_EQDSK.pdf)

The default retains the original flux interval of the F profile. For
annular nodes beyond the plasma-boundary end, `f_exterior=:edge_constant`
extends the terminal F value to the rectangular data's extremum on that
side. The magnetic-axis end retains the original bound. The input must
cover the chosen physical annulus.

Set `electron_pressure_scale` to import the tabulated plasma pressure as an
initial electron pressure. Set it to the desired electron fraction divided
by the pressure unit of the simulation in Pascals when that model uses a
constant electron fraction. For a pre-normalized custom table, provide
`pressure=(psi=labels, values=electron_pressure)` alongside `R`, `Z`, `psi`
and `F`. Pressure interpolates linearly at the same exact sampled flux labels
used for the magnetic seed and is rounded once to the pressure field's
precision. Supply either the pressure profile or `pe0`.

The optional `pressure_exterior=:edge_constant` extends the pressure
profile on the plasma-boundary side independently of `f_exterior`. The
default requires every chosen annular label to lie within the pressure table.
Use explicit `pressure_reservoir` values to set the thermal boundary
conditions. Particle weights, the annulus mesh and its boundaries still
come from the simulation inputs. [G-EQDSK pressure definition](https://w3.pppl.gov/ntcc/TORAY/G_EQDSK.pdf)

Choose either `axisymmetric_equilibrium` or `beta0` for the magnetic seed.
`F` can also be a constant. Each tabulated axis must be strictly monotone.
The constructor accepts either direction and uses bilinear interpolation at the
represented annular `(R,Z)` nodes. It linearly interpolates `F` at the original
sampled flux label. The tables must cover the annular nodes and any flux labels
used there. An uncovered node or flux label rejects the constructor.

The convention is `B = grad(psi) × grad(phi) + (F(psi)/R)*e_phi`, with `phi`
the toroidal angle in radians. In normalized turn coordinates the vector
potential has `A_v=tau*psi`. The left-handed logical orientation gives

```text
beta^xi = -D_u A_v
beta^u  =  D_xi A_v
beta^v  =  J F(psi)/(h_v R)
```

The poloidal derivatives use the same represented radial SBP and poloidal
Fourier operators as the solver. A constant gauge is removed before rounding
the derivative input. The two tensor-product derivatives commute in discrete
algebra, and the toroidal flux is independent of the toroidal turn. Floating
field storage and FFTs can produce a residual, which `init!` measures against
the same physical-divergence gate as every other seed. Initialization also
refreshes the current, Ohm field, and pressure boundary from the actual
particle and field data.

The imported normal traces on both radial faces become the frozen contact flux.
A constant sampled flux label on a radial face gives exactly zero normal flux.
A varying imported trace describes field crossing that
fixed electrical contact. The supplied ion distribution, initial pressure,
and pressure reservoirs define the other coupled primaries. Establishing
a compatible coupled equilibrium requires those data and measured force
and boundary residuals. Checkpoints store the resulting physical pressure
field and require no access to the original import table.

Checkpoints retain the evolving primary flux and both frozen normal traces.
Use matching imported data or `beta0` with the same two traces when constructing
a destination. The source interpolation table is only needed at construction.

### Finite-temperature rotating load

`load_toroidal_annulus_rotating!` prepares one classical ion population and
returns an independent electron-pressure array for `pe0`. The physical ion
number density at the mesh's major reference radius `R0` is `number_density`.
The sample weights include the annular Jacobian. Each of the quiet spatial
subcell points carries 27 velocity markers. Per Cartesian component the
standard-normal quadrature uses weights `(1,4,1)/6` and thermal velocities
`(-1,0,1)*sqrt(3*Ti/m)` around the local Cartesian drift. Before storage this
product quadrature integrates each component's Gaussian moments through
degree five. Resolving velocity tails or evolving the seed to establish
kinetic equilibrium needs a separate higher-resolution study.

For the analytic vacuum field `B=strength*e_phi/R`, choose ion drift
`u=Omega*R*e_phi` and constant ion and electron temperatures `Ti` and `Te`.
In the interior `J=0`, `u × B=0` and quasineutrality gives electron number
density `q*n_i` in the model's units. Take

```text
n_i(R) = n_ref * exp(m*Omega^2*(R^2 - R0^2)/(2*(Ti + q*Te)))
pe(R)  = q*Te*n_i(R)
E(R)   = -Te*grad(log(n_i))
```

Then `(Ti + q*Te)*grad(log(n_i)) = m*Omega^2*R*e_R`. This is the kinetic
interior Maxwellian for rigid rotation: in the static axisymmetric potential
`phi=Te*log(n_i)` the distribution is proportional to
`exp(-(H - Omega*P_phi)/Ti)`. The purely toroidal magnetic field admits a
gauge with `A_phi=0`, so `P_phi=m*R*v_phi`. The stored fields use the
same represented `R` as the particle and node geometry.

```julia
ions = ParticleSet{3,T}(27*N; q=1, m=1)
pe0 = load_toroidal_annulus_rotating!(ions, mesh;
    number_density=1, ion_temperature=0.02, electron_temperature=0.01,
    angular_velocity=0.02, particles_per_cell=M)
simulation = ToroidalAnnulusHybridPIC(mesh, [ions]; beta0, pe0)
```

The example uses the mesh, `T`, `N`, `M` and `beta0` defined above.
With `Omega=0` the analytic reference has constant density and zero bulk
flow. At nonzero rotation the analytic electric field can have a poloidal
tangential trace at a radial wall. The current equipotential contacts replace
that trace. Actual CIC moments, force, boundary response and convergence are
measured by subsequent validation. The warm distribution also exercises the
existing particle contact policy. The loader preserves all IDs and tags and
publishes no changes if the pressure, coordinates, weights or distinct
thermal velocities exceed the represented domain.

### Canonical finite-temperature load in an imported field

`load_toroidal_annulus_canonical!` loads one classical ion population as a
function of the canonical toroidal momentum in an imported axisymmetric
field and returns an independent electron-pressure array for `pe0`. With
the importer's convention `B = grad(psi) × grad(phi) + F*grad(phi)`, the
toroidal vector potential is `A_phi = psi/R`, so

```text
P_phi    = m*R*v_phi + q*psi = m*(x*v_y - y*v_x) + q*psi
psi_star = P_phi/q = psi(R,Z) + (m/q)*(x*v_y - y*v_x)
f(x,v)   = N(psi_star) * (m/(2*pi*Ti))^(3/2) * exp(-m*|v|^2/(2*Ti))
```

In a static axisymmetric magnetic field with `E=0`, `P_phi` and the kinetic
energy are invariants, so `f` is a Vlasov steady state of that field. To
leading order in the label shift the moments are `n_i = N(psi)` and
`n_i*u_phi = (Ti*R/q)*dN/dpsi`, a diamagnetic toroidal flow with no rigid
rotation. Both hold exactly for the quadrature below while all labels at a
point lie in one linear segment of `N`; a kink between table segments adds a
density error of the order of the squared label shift.

`equilibrium` is the same table passed as `axisymmetric_equilibrium` and is
admitted by the same parser. Only `psi` is sampled. Each marker uses the
nodes' rule: bilinear interpolation at the represented `R` and
`Z=kappa*r*sin(theta)`. The table must cover every marker; the extreme
markers can lie outside the node extents, and an uncovered marker rejects.
`ion_density` is a positive constant or a `(psi=labels, values=N)` table of
nonnegative values; `density_exterior=:edge_constant` clamps labels to the
table ends, so the density remains a function of `P_phi` alone.

Each quiet subcell point carries 27 markers with speeds `(-1,0,1)*sqrt(3*Ti/m)`
and weights `(1,4,1)/6` along the local `(e_R, e_phi, e_Z)` frame. Stored
Cartesian velocities are rounded once and come in exact opposite pairs. For
`N` linear across a point's labels, its stored weights therefore sum to
`N(psi)` times the physical subcell volume to within their rounding. Each marker's label uses its exact Cartesian
position, the one used by the mechanical angular-momentum diagnostic. The
returned pressure is `q*Te*n_i` at every node, with `n_i` the same toroidal
quadrature of `N` at the node's exact label, major radius and unrounded
speeds. It is independent of the toroidal turn. Deposited density and this
seed differ by marker placement and velocity rounding.

```julia
ions = ParticleSet{3,T}(27*N; q=1, m=1)
pe0 = load_toroidal_annulus_canonical!(ions, mesh;
    equilibrium=magnetic_seed, ion_density=(psi=labels, values=density),
    ion_temperature=0.02, electron_temperature=0.01, particles_per_cell=M)
simulation = ToroidalAnnulusHybridPIC(mesh, [ions];
    axisymmetric_equilibrium=magnetic_seed, pe0,
    pressure_reservoir=(p_inner, p_outer))
```

The constructor needs `magnetic_seed` without a `pressure` entry when
`pe0` is supplied. The hybrid Ohm field from electron flow and pressure
gradient is not zero in general, so `f` is not a coupled equilibrium unless
the imported field and pressure balance it; force and Grad–Shafranov residuals are
measurements. The orientation of `psi` follows the importer's `poloidal_sign`.
Hosted execution of the regression suite is pending.

## Coupling, pressure and radial contacts

The units are coherent Omega_ci hybrid normalization, with elementary charge and
mu0 equal to one. Weights are physical particle numbers. Electron density is
`n=sum(q*w*S)/V`, Ji is the charge-weighted Cartesian ion current, `ui=Ji/n` and
`ue=ui-Jcurrent/n`. Only the ideal nonrelativistic, massless-electron closure
`EvolvingElectrons` with gamma greater than one is admitted. Pressure is stored
and evolved. [Optional Raycon heating](RAYCON_ANNULUS_HEATING.md) adds
a fixed calibrated electron power profile to the pressure equation. There are no resistive,
hyperresistive, electron-inertia, conductive, collisional or active RNG channels.

Canonical CIC coefficients use folded radial endpoint nodes and periodic angular
indices. Exact whole-collection deposition and complete Cartesian vector gather
use the same stored tensor coefficients. Their finite-sum particle/grid work
identity uses actual physical volumes. Materialized moments/gathers have
measured signed work and charge defects; no deposit renormalization or charge
repair is applied.

Each private stage refreshes actual density/current, B and its covariant form,
canonical mixed curl current, pressure gradient, ideal Ohm field, electron
velocity and mapped pressure divergence. Canonical differentiated-source-risk
rejection applies before any boundary override, including initialization,
endpoint and restore. A finite local electric field does not certify its
differentiated source. Fresh beta must pass the actual physical divergence gate;
no projection, filter or clipped tolerance repairs a rejected field.

Each radial face is a stationary equipotential electrical contact. The complete
Ohm result is retained as Cartesian `Eohm`. At a face, consumed covector `eused`
keeps its normal component and sets both tangential components to stored zero.
The reconstructed Cartesian `Eused` drives every gathered particle force;
Faraday consumes that same intended field through `eused`. Initial normal-beta
face data are frozen and checked exactly; a changed trace or nonzero consumed
normal-beta rate rejects rather than being reset. These traces may be nonzero.
The contact does not impose a Meissner condition.

`pressure_reservoir=(p_inner,p_outer)` supplies fixed nonnegative incoming
pressure data. Each face accepts a scalar or a matrix indexed by poloidal
and toroidal node. `pressure_reservoir=:initial_trace` takes both fixed
profiles from the represented initial electron pressure, including an
imported flux-surface seed. The model owns the stored profile arrays.

At each boundary node, `p_res` is the corresponding scalar or matrix entry.
With outward sign `s=-1` at the inner face and `s=+1` at the outer, actual electron
contraflux `U^r=J*(ue dot er)/h1`, and radial norm entry Hf,

```text
a_in = max(-s*U^r, 0)
nu = a_in/(J*Hf)
S_p = -nu*(pe-p_res)
```

Outflow receives no pressure penalty; zero radial electron flux activates
neither reservoir. The canonical complete primitive pressure rate and exact
incoming SAT are added before one final rounding. Pressure is never overwritten
with p_res or clipped. Every stage and endpoint must retain finite nonnegative
pressure. Exact `h*nu <= 1` admission limits only the local SAT relaxation
stiffness; it is not a full coupled stability bound or an RK4 positivity proof.

The contacts may exchange electrical and thermal energy with the domain; they
are not an isolated adiabatic material wall. Every actual logical radial
particle stage must lie in `[0,ell]`. A stage outside rejects the whole step.
The default `particle_boundary=:reject` uses folded CIC and admits only its
evaluated stages. The deposited normal-current trace is a field observation.
The opt-in material policies below admit physical ion reflection.

### Cartesian outward-contact queries

`toroidal_annulus_contact(mesh, X, v, h)` finds the first outward crossing on
the straight flight `X+t*v` for `0 ≤ t ≤ h`. Supply three Cartesian components
for `X` and `v`. The stored initial point must lie in the exact closed annulus.
The inputs are converted to mesh precision, then used as exact represented
numbers. A flight starting on a wall and immediately leaving the annulus
reports contact at zero. A flight reaching a wall at `h` reports that event
if continuing the line would leave the annulus. A touch that stays admitted
is skipped. A zero-duration query validates the starting point.

For each wall radius `r_w` and `D = Xx(t)^2 + Xy(t)^2`, the polynomial is
`P(t) = (D + (Xz(t)/κ)^2 + R₀^2 - r_w^2)^2 - 4*R₀^2*D`. The expression
before squaring is positive because `R₀ > r_w`. Thus the exact polynomial
sign agrees with the sign of the physical radial-level residual. Outside
corresponds to negative sign at the inner wall and positive sign at the
outer wall. Rational Sturm counts isolate roots, and one-sided signs select
outward crossings, including those that a flight's endpoints alone miss.
The earliest wall is ordered before either contact time is rounded.

The result is `nothing` for a flight with no outward crossing. Otherwise,
`wall` is `:inner` or `:outer`, `face` is `1` or `2` respectively, and
`outward_sign` gives the corresponding polynomial sign. `exact_time`
contains two rational isolating bounds. If the exact root is identified
directly they coincide. `time` encloses the root at mesh precision, with
adjacent values when the root lies between representable times. The query
does not update particle phase, fields, work ledgers or restart state.

### Single-contact specular reflection

`toroidal_annulus_specular_contact(mesh, X, v, h)` uses the same first
outward event and returns the velocity reflected off its stationary physical
normal. It returns `nothing` when the contact query has no outward event.
At the root, write `A=D+(Xz/κ)^2+R₀^2-r_w^2`. The positive identity
`A=2*R₀*sqrt(D)` gives a polynomial normal proportional to the physical
radial gradient. Its Cartesian components are
`(Xx*(A-2*R₀^2), Xy*(A-2*R₀^2), A*Xz/κ^2)`. The inner face reverses the
outward orientation of this normal.

The reflection `v′=v-2*(v·N)*N/(N·N)` preserves kinetic energy in exact
arithmetic. Component comparisons at the algebraic root determine nearest
storage rounding without substituting a rounded contact coordinate. The
incident velocity must point strictly outward and the stored result must
point strictly inward in that same physical normal. An outward departure
with zero normal speed, including an adverse start tangency, rejects. A
tangential touch that stays admitted is skipped by the contact query.

The result includes opposite ion and wall impulses per unit mass, zero
wall heat, and the signed represented kinetic change per unit mass under
`specific_velocity_rounding_work`. `remaining_time` contains the exact
rational lower and upper bounds after the event. A nonzero remainder
can be propagated by the complete independent drift below. The
single-contact result leaves positions and coupled fields unchanged.

### Complete stationary-specular Cartesian drift

`toroidal_annulus_specular_drift(mesh, X, v, h)` consumes
the entire duration, with reflection and residual flight after each
outward contact. The returned `position` is a Cartesian tuple of exact
rationals for the represented drift. Passing it into the next call keeps
that exact position. Other input position components and the velocity
and duration use mesh precision. An optional `max_wall_contacts` bounds
the accepted event count over the call. An exhausted budget or adverse
grazing event rejects the operation without a partial result.

When the root is isolated at a single rational time, the new segment
starts from the exact line contact. Otherwise the straight leg stops at
the admitted lower time bound. Two dyadic stereographic parameters give
exactly unit rational poloidal and toroidal directions, which define an
anchor exactly on the struck wall at its actual radius and elongation.
The anchor is admitted after the incident velocity is strictly outward
and the reflected stored velocity strictly inward at that point. Both
velocities must also have those signs at the algebraic contact itself.

The local contact certificate bounds the signed difference between the
anchor and the algebraic line contact in each Cartesian coordinate.
Each component is at most `2^-precision(T)` times its axis scale,
`R0+r_outer` in the horizontal directions and `κ*r_outer` vertically.
For each event `time` is the represented elapsed time and
`exact_contact_time` brackets the first crossing on that event's
incoming line. `anchor_displacement` records the exact change from
that segment's represented endpoint to the wall anchor. The result
retains this displacement summed over all events. The position change
equals the sum of the constant-velocity segments and these explicit
wall-anchor corrections. The per-event enclosure applies to the
incoming segment from its represented start. A global trajectory-error
bound across repeated contacts requires separate analysis.

The particle and wall impulses are opposite and based on the stored
pre-contact and post-contact velocities. `specific_velocity_rounding_work`
is the signed kinetic rounding per unit mass summed over the events.
It equals the specific kinetic change between the initial and final
velocities, because straight flight keeps the velocity fixed. The
stationary specular wall has zero material heat. The drift reports the
path and receipts independently of the field and checkpoint state.

### Material phase and CIC handoff

`toroidal_annulus_material_phase(mesh, X)` keeps the exact
Cartesian `position` and derives its mesh-precision `logical` view.
Use `coordinates=:logical` to lift initial logical coordinates into the
exact physical annulus. That lift gives the radial endpoints their original
wall radii and uses two exact unit rational directions. The Cartesian
position then owns the phase for the rest of the material evolution.

The inverse classifies the original Cartesian point using both exact
radial-level comparisons. At a physical wall it returns the matching
logical endpoint. In the interior it rounds the radial offset directly from
comparisons at `r_inner+offset`, before any cancellation with a rounded
minor radius. The angular components are deterministic half-open mesh views
from scaled meridional and toroidal directions. They feed interpolation,
while the exact Cartesian coordinates feed contact, position and drift.
`wall` maintains the exact physical classification even when an interior
point's rounded logical offset coincides with an endpoint.

Pass a material phase to `toroidal_annulus_specular_drift` in place of
the Cartesian position. The call checks that both representations agree,
runs the drift on the exact Cartesian position and returns a new `phase`
prepared from the exact endpoint. A zero-duration drift retains the same
Cartesian value. Passing `result.phase` into the next step preserves the
material path without lifting the rounded view back to Cartesian space.

`toroidal_annulus_material_stencil(mesh, phase)` returns
one-based node pairs and exact complementary CIC weights for each axis.
It uses the actual stored mesh nodes and the periodic angular seam. The
three-dimensional product weights sum to one exactly. Applying the same
weights to both deposition and gathering gives adjoint pairing before
materializing the grid density, current or gathered field. The chart and
stencil handoff applies to the new material phase. The existing smooth
RK4 solver continues to use its original represented stencil arithmetic.

### Coupled specular ion walls

Pass `particle_boundary=:specular` to `ToroidalAnnulusHybridPIC` to use
the material phase and CIC handoff for every bound ion. Initialization
lifts the bound logical positions and publishes the synchronized views
from those exact Cartesian positions. The material step applies a full
Cartesian specular drift for `dt` between two fixed-position collective
RK4 source halves of `dt/2`. Each source stage recomputes charge, current,
Ohm's law, magnetic flux and electron pressure rates at its current
velocities and fields. The endpoint refresh uses the completed markers
and fields. An exactly representable positive half duration is required.
The `max_wall_contacts` budget is shared by all markers over the step.

The material mode uses the exact complementary stencil in both kernels.
Raw deposited charge sums to the particle inventory before density
rounding. The paired raw scatter and gather also have the same work
bilinear form before their respective storage rounding. The stage
receipts retain the represented particle/grid work difference. The
current is the instantaneous Cartesian velocity moment. The model has no
discrete trajectory-current continuity theorem for the anchored drift.

The diagnostics `material` field includes the detached Cartesian phases,
per-face event counts, signed impulse to each wall, stored kinetic
rounding, and raw deposited charge. The last step report stores both
source quadratures and the ordered recent contact trace. A rejected
source, contact or endpoint leaves the accepted Cartesian and logical
phase and all work receipts unchanged.

### Stationary normal restitution ion walls

Set `particle_boundary=:restitution` and supply the independent inner and outer
normal restitution coefficients in `wall_restitution`.

```julia
state = ToroidalAnnulusHybridPIC(mesh, species;
    particle_boundary=:restitution, wall_restitution=(0.8, 0.6))
init!(state)
step!(state, species, dt)
wall = toroidal_annulus_diagnostics(state).material
```

Each coefficient uses mesh precision and must lie in `(0, 1]`. Choose one
for an elastic face. That face uses the original specular contact map,
including its outgoing velocity and contact phase. Zero restitution would
leave the ideal velocity tangent to the wall, and the drift requires strict
inward release. A nonunit value that would become one at mesh precision also
rejects. Restitution uses a stationary wall and takes no thermal settings.

The material drift and both frozen-position collective RK4 source halves keep
the existing Cartesian-to-metric coupling. For a dissipative face, the law
acts on the exact inward normal `n` at the represented on-wall anchor.
The ideal outgoing velocity is `v - (1+e)*(v⋅n)/|n|²*n`. This leaves ideal
tangential velocity unchanged, reverses and scales the normal component by
`e`, and changes ideal ion kinetic energy per unit mass by
`-(1-e²)*(v⋅n)²/(2*|n|²)`. The incoming velocity must be strictly outward
and the stored outgoing velocity strictly inward at both the anchor and the
algebraic crossing. Outward grazing and a rounded velocity that fails this
admission reject the step. The contact retains the original arrival
enclosure and signed anchor displacement. For an irrational crossing the
ideal loss uses the rational anchor's physical normal.

The signed ion heat in `last_wall.heat` and `cumulative_wall.heat` is
nonpositive. Each stationary wall receives the opposite amount.
`material.wall_heat` gives the total received by both walls. The work
ledger scales each specific change by marker mass times weight and records
the remaining stored kinetic change separately in `rounding`. Wall
mechanical work is zero. The stored wall impulse is the reaction to the
represented velocity change, and markers retain their identity, charge
and weight.

### Diffuse thermal ion walls

Set `particle_boundary=:thermal`, `wall_temperature=(T_inner,T_outer)`
and an integer `wall_seed` to use stationary walls with full diffuse
accommodation. Each temperature is a positive finite energy, in the
same units as the particle kinetic energy. Marker identity, species,
charge and weight survive each event. The same two collective source
halves and exact Cartesian residual drift used by the specular policy
also advance the thermal policy.

The first outward root, exact wall anchor, arrival-time enclosure and
anchor displacement follow the same curved-wall geometry. At the anchor,
the physical minor-radius normal is proportional to
`((R-R0)*X/R, (R-R0)*Y/R, Z/κ²)` with `R=sqrt(X²+Y²)`. The inward sign
faces the annulus from each wall. The toroidal tangent `(-Y/R,X/R,0)`
and the cross product with the inward unit normal give two unit tangents.
For a wall temperature `Tw` and ion mass `m`, the incoming-to-domain
normal speed is `sqrt(-2*(Tw/m)*log(U))` with an open uniform draw `U`.
The two independent tangential components each use a centered Gaussian
with variance `Tw/m`. This is the Maxwellian weighted by inward flux.
The normal and tangential samples are materialized in mesh precision.
Exact comparisons then round their Cartesian sum. The stored velocity
must point inward both at the represented anchor and at the isolated
original crossing. An adverse grazing or range case rejects the step.

Every contact derives a fresh local Xoshiro stream from the configured
seed, completed-step index, ordered population, marker slot and ID,
contact ordinal on that marker, and wall face. Repeated contacts consume
distinct keys. A rejected operation leaves the step index and physical
phase unchanged, so the same retry reuses the same draws. The keyed
replay is bound to the original Julia runtime and platform.

`last_wall.heat` and `cumulative_wall.heat` give per-face heat supplied
to the ions. Each event's heat uses the sampled kinetic energy before
storage minus the actual incident kinetic energy. The signed stored
kinetic change left after that heat is recorded separately in
`rounding`. `wall_heat` is the total received by the walls and has the
opposite sign to the cumulative heat supplied to ions. Impulse is the
exact represented reaction to the marker momentum change. In the ideal
flux distribution the mean outgoing kinetic energy per ion is `2*Tw`.

To rotate a thermal wall, set
`wall_angular_velocity=(omega_inner, omega_outer)` in radians per unit
simulation time. Each speed is finite and signed. At the exact Cartesian
anchor `(X,Y,Z)`, a wall with speed `omega` moves tangentially at
`u=omega*(-Y,X,0)`. This keeps the wall surface fixed for either elongation.
The same keyed distribution draws velocities in the wall frame. The
Cartesian rounding then stores their sum with `u`. Omitting both speeds
or specifying two zeros selects the stationary law and checkpoint format.

Define `K_rel(v)=|v-u|²/2` and let `K_sample` denote the sampled wall-frame
energy per unit mass before storage. Per contact, `heat` is
`K_sample-K_rel(v_in)`, `rounding` is `K_rel(v_out)-K_sample`, and
`mechanical` is `u⋅(v_out-v_in)`. Their sum equals the exact represented
laboratory kinetic-energy change per unit mass. The mechanical term is
`omega*(X*Δv_y-Y*Δv_x)`, where `Δv=v_out-v_in` is the ion velocity
change. The oriented contact normal plays no role in this sign. Each
ledger contribution uses the marker's mass times its stored weight.
`last_wall.mechanical` and `cumulative_wall.mechanical` expose the
signed work supplied to the ions on each rotating or stationary face.
Wall heat continues to describe thermal exchange in the wall frame.

### Independent inner and outer wall laws

Use `particle_boundary=:mixed` with a `wall_laws` named tuple. For example,
set a passive inner face and a rotating diffuse thermal outer face with

```julia
sim = ToroidalAnnulusHybridPIC(mesh, species; beta0, pe0,
    particle_boundary=:mixed,
    wall_laws=(
        inner=(law=:restitution, coefficient=0.8),
        outer=(law=:thermal, temperature=0.25, seed=51, angular_velocity=-0.4),
    ))
```

Each face accepts `:specular`, `(law=:restitution, coefficient=e)` with
`0 < e ≤ 1`, or `(law=:thermal, temperature=Twall, seed=seed)` with
positive temperature and a nonnegative integer seed. A thermal face also
accepts its own finite signed `angular_velocity` in radians per unit
simulation time. An omitted or explicit zero speed uses the same stationary
configuration. Specular and restitution faces stay stationary. The global
wall keywords belong to the single-law policies.

The Cartesian drift applies the law at each physical contact and spends the
remaining time on the new ray. The thermal draw uses that face's seed together
with the existing step, population, marker, ion ID, face and contact ordinal.
A specular or restitution contact before a thermal contact advances that
ordinal. The same whole-step contact budget applies across both walls. The
per-face heat ledger records ideal ion kinetic change in that face's wall
frame. Specular heat is zero and passive restitution heat is nonpositive.
Positive thermal energy received by a wall is the negative of that heat.
The represented velocity rounding and reaction impulse retain their own
receipts.

When either face rotates, `material.last_axial_wall_impulse` and
`material.cumulative_axial_wall_impulse` give the represented reaction
`X*Jwall_y-Y*Jwall_x` on each face, weighted by marker mass and weight.
The work supplied to the ion is the negative product of that reaction and
the corresponding wall's angular speed. A stationary face can carry axial
reaction while transferring zero mechanical work. The rotating
wall-frame heat, rounding and mechanical terms close the laboratory kinetic
change, including when the same marker visits both faces.

## Work observations, rollback and complete restart

Primary reservoirs use exact rational expressions of admitted stored operands:
particle kinetic K, represented-metric magnetic UB and thermal
`Ue=sum(V*pe)/(gamma-1)`, with `H=K+UB+Ue`. Every actual RK stage independently
observes particle force work, grid-ion/current work, magnetic/thermal power,
pressure work and physical outward Poynting/enthalpy powers. Cartesian rotation,
metric reconstruction, canonical curl, shape/gather and pressure assembly defects
remain signed observations. Actual face Poynting power is retained even when
the prescribed tangential covector is exactly zero.

Electrical controller power is the face sum of
`V*(Ji-Jcurrent) dot (Eused-Eohm)`. Thermal controller power is the face sum of
`V*S_p/(gamma-1)`. Positive power supplies domain energy; negative power removes
it. Physical enthalpy flux uses the evolved face pressure, not p_res. Per-face
controller powers, physical fluxes, incoming relaxation coefficients and complete
pressure-rate assembly defects remain visible.

Accumulated outward work Wout, controller work Wcontroller, wall heat to ions
Qwall, wall mechanical work Mwall, represented contact kinetic rounding Rwall,
stage residual Dstage and finite-step residual DRK satisfy

```text
Hnew-Hold + Wout-Wcontroller-Qwall-Mwall-Rwall = Dstage+DRK
Hcurrent-H0 + Wout_cumulative-Wcontroller_cumulative-Qwall_cumulative-Mwall_cumulative-Rwall_cumulative
    = Dstage_cumulative+DRK_cumulative
```

The default mode uses one four-stage quadrature and zero wall terms. The
material modes add the two source-half quadratures. Their wall terms sum
to the actual stored kinetic change in the drift. Stationary walls have
zero mechanical work, and specular walls have zero material heat. The
endpoint receipt is separate from stage work.

All trial stages and fields are private. Complete expected validation, report
and ledger checks precede fixed-length ordinary publication. A separate committed
primary shadow detects external evolving-state changes; failed scratch work does
not replace it. Rejected init/step/load calls retain the preceding public phase,
fields, provenance, clock, report and ledger. Exclusive operation ownership
prevents reentry; callers must not mutate live state concurrently.

Profiled reservoirs use schemas 29 through 56, corresponding to the
geometry, RF and material choices in scalar schemas 1 through 28.
Restore requires the same nodal pressure profiles and checks their
storage alongside the particle and field data. A
[scheduled RF launch power](RAYCON_ANNULUS_HEATING.md#time-dependent-launch-power)
adds 56 to its RF schema and stores the opening of the last RF interval.

The distinct closed schema `:toroidal_annulus_hybrid` records fixed geometry,
operator/shape/component/source policies, closure, tolerances, pressure
reservoirs, frozen normal-beta data, every ordered particle leaf and provenance,
primary beta/pe, complete derived fields including Eohm/E/Ecov, synchronous
clock, endpoint receipt, complete last four-stage report and cumulative work.
RF heating adds its fixed source profile and completed exposure in schema 2.
Elongated geometry uses schema 3, or schema 4 with RF heating. Its fixed
configuration includes the elongation and full-metric contact policy.
Unit elongation preserves the original circular checkpoint identities.
The specular modes use schemas 5 through 8 in the same geometry and RF
order. They store exact Cartesian positions, material ledgers, both source
quadratures, and the latest ordered contact trace. Restore checks the
logical views, replays the most recent reflected flights against their
Cartesian endpoints, and applies the usual detached field refresh.
Thermal schemas 9 through 12 also retain wall temperatures, seed,
runtime, and exact heat receipts. Replay regenerates the thermal draws
from the saved completed step and incoming particle IDs before
publication. A nonzero wall speed uses schemas 13 through 16, binding
both represented angular velocities and per-face mechanical work.
Restore checks the latest work against the represented angular
impulses and replays the rotated events. Restitution uses schemas 17
through 20 in the same geometry and RF order. They bind both represented
coefficients and replay the latest impacted trajectories from their original
incoming rays and velocities, including exact anchor geometry, ideal
wall heating, velocity rounding and Cartesian endpoint.
Independent stationary wall laws use schemas 21 through 24 in the same order.
Restore requires the same per-face laws and effective parameters, including
the thermal RNG runtime when either face uses diffuse reemission. Replay
applies the original policy to each recorded contact in order and checks the
resulting heat, reaction, rounding and Cartesian endpoint.
An active independent rotation uses schemas 25 through 28. The checkpoint
binds each effective nonzero speed and retains the opening and completed
per-face wall ledgers and axial impulses. Restore replays the latest
original contacts with the configured laws and checks their exact fold
from the opening totals. It checks the axial-impulse work relation for
each face at both boundaries. Earlier contacts contribute to the opening
totals.
The smooth, specular and thermal payloads retain their original keys and
report types. Private FFT plans and warm scratch are rebuilt for restore.

Restore checks original incoming aliases before detachment, exact fixed
configuration, fresh source/divergence/boundary receipts and the controller-aware
ledger before publication. Saved fields restore verbatim after validation;
restore does not call init!, project beta, overwrite pressure, recenter particles
or silently change reservoirs. Old destination evolving state may be stale;
fixed owners, components and configuration must still match. Raw checkpoint and
checksummed archive restoration share the same physical restore. The archive's
rng_seed is provenance for this deterministic family.

Fixed configuration includes immutable tuples of the actual represented metric,
trigonometric, SBP-norm and transverse-symbol factors. Current endpoint contact
powers and incoming relaxation coefficients are checked exactly against saved
fields. Refreshed endpoint powers and defects use the configured relative
allowance scaled by both receipts' complete raw powers and physical face powers;
native derivative refresh does not require bit-identical cancelled residuals.
Historical RK stages validate their own saved algebra and intervals.

## Required independent acceptance

The following gates remain unverified until exercised remotely on the exact
frozen revision, in both admitted precisions:

- Map/inverse, orientation and nonconstant-J measures; independent marker-weight
  and nodal-flux references, including range and unresolved-coordinate rejection.
- Imported manufactured flux surfaces with independent poloidal signs, toroidal
  profile interpolation, both contact traces, out-of-domain rejection, divergence
  and refinement measurements, and raw/archive continuation.
- Nonuniform-weight, multispecies particle/grid work; both-face physical/logical
  curl and pressure work; independently assembled incoming/outgoing SAT signs,
  zero flux and outflow-reservoir independence.
- Genuine nonconstant particles+beta+pe evolution compared with an independent
  direct small-reference RK4 calculation; both Eused consumers and nonzero
  electrical/thermal controller work; observed normal-flux preservation.
- Zero-step, pressure/radial/source/divergence/stiffness rejection and complete
  rollback; exact cumulative ledger; raw/archive continuation into a stale
  destination; original alias, fixed-boundary, schema and checksum rejection.
- Independent mesh/time refinement of a compatible coupled annular wave or
  equilibrium perturbation, boundary-mode growth/reflection and incoming-pressure
  response, plus decay of the electrical contact reaction in its smooth
  conductor limit. An unexplained growing boundary mode or nonconvergent
  reaction fails boundary acceptance even when the ledger closes.
- Cartesian contact query against analytic radial intersections, a transverse
  tangent to the inner wall and a vertical elongated flight with an irrational
  root. Include initial and terminal contacts, near-grazing and closely spaced
  roots, both-wall flight order, and extreme finite represented scales.
- Single-event reflection against an independent Cartesian normal on both
  walls and both elongation paths, including irrational contact times, exact
  ties in stored velocity, grazing rejection, speed, signed impulses, and
  rounding work.
- Cartesian drift against exact repeated radial bounces, and independent
  circular and elongated off-axis trajectories. Verify anchor equations,
  the displacement enclosure, positive residual progress, represented
  impulse and kinetic closure, and exact-position continuation. Include
  zero duration, endpoint contacts and contact-budget rejection.
- Material chart endpoints on both walls and at both angular seams, exact
  Cartesian continuation after an irrational contact, interior positions
  that round to a radial endpoint, and exact CIC partition and adjoint
  pairing at nodes, seams and off-grid material positions.
- Coupled specular mode with nonuniform populations and live fields across
  both source halves, both wall impulses and the exact stored work ledger.
  Compare split refinement with an independent physical reference and verify
  rejected-contact/field rollback, stale-destination raw and archive replay,
  immutable smooth-mode checkpoint schemas and material-step cost.
- Diffuse wall normal and tangential moments in both geometries and precisions,
  independent heat, kinetic rounding and impulse checks, repeated-contact keys,
  and explicit grazing or unrepresentable sample rejection. Verify reproducible
  retry and exact raw and archive continuation before measuring whole-step cost.
- Rotating-wall tangential drift on both faces with either sign and one
  stationary face, exact mechanical work from an independent angular
  impulse, and exact lab-frame work closure. Verify the explicit zero
  tuple against the stationary state, and restore with altered speed or
  mechanical receipts to exercise rejection and rollback.
- Stationary restitution with unequal coefficients, a coefficient-one face,
  curved and elongated anchors, exact normal/tangential decomposition,
  separate heat and rounding, and outward grazing or stored non-inward
  rejection. Check rollback on exhaustion of the shared contact budget and
  raw/archive continuation with rejected coefficient and receipt changes.
- Independent walls with all three laws across each face and an ordered
  flight that reaches both faces. Check unchanged draw ordinals after an
  earlier passive contact, zero mechanical work, same-configuration raw and
  archive replay, and rollback after changing a side's seed or swapped law.
- Independent rotating thermal faces with opposite signed speeds, and
  either rotating face paired with stationary specular or restitution.
  Check zero-speed stationary-schema identity, signed axial reaction, exact
  cumulative work closure and raw/archive rejection of changed speed,
  opening ledger or latest contact.
- Minimum/latest supported Julia, package/compiler/format checks and measured
  memory, mapping, gather, FFT and complete-timestep cost. Source inspection
  supplies no speed or allocation claim.

Full CAP006A still requires a solid-axis owner with regularity/parity and
axis-crossing particles, changing wall geometry and closed field/thermal-wall
physics, boundary-qualified finite-temperature equilibria and independent
imported references, general nonorthogonal maps/topologies, and distributed
ownership and device operators.

Source entry points are the [mesh and metric owner](../src/meshes/toroidal_annulus_mesh.jl),
[cold, rotating and canonical loads and magnetic seed](../src/initial_conditions/toroidal_annulus_hybrid.jl),
[coupling owner](../src/coupling/toroidal_annulus_hybrid_coupling.jl),
[Cartesian contact query](../src/models/toroidal_annulus_contacts.jl),
[single-contact specular reflection](../src/models/toroidal_annulus_specular.jl),
[complete specular drift](../src/models/toroidal_annulus_specular_drift.jl),
[material phase and CIC handoff](../src/coupling/toroidal_annulus_material_phase.jl),
[coupled material step](../src/models/toroidal_annulus_material_step.jl),
[diffuse thermal wall law](../src/models/toroidal_annulus_thermal_wall.jl),
[normal restitution law](../src/models/toroidal_annulus_restitution_wall.jl),
[field/boundary owner](../src/fields/toroidal_annulus_hybrid_operators.jl),
[coupled lifecycle](../src/models/toroidal_annulus_hybrid_pic.jl),
[diagnostics](../src/diagnostics/toroidal_annulus_hybrid.jl) and
[physical restore](../src/io/toroidal_annulus_hybrid_checkpoint.jl).
