# Coupled toroidal annulus hybrid

`ToroidalAnnulusHybridPIC` evolves full-f kinetic ions, primary magnetic flux
and scalar electron pressure on a bounded toroidal annulus with circular,
elongated, displaced or triangular surfaces and a hollow inner boundary.
Every classical RK4 stage
deposits all populations and recomputes their common fields. Both radial walls
conduct and hold back the electrons, which can exchange heat with prescribed or
finite pressure reservoirs there. Ions can be rejected at the walls (default) or
reflected by specular, normal-restitution or diffuse thermal walls (optionally
rotating), with an independent law on each face.

The annulus excludes the magnetic axis. A separate solid mesh supports
[electrostatics](TOROIDAL_SOLID_POISSON.md), [axisymmetric Hall induction](TOROIDAL_SOLID_POISSON.md#axisymmetric-hall-induction)
and [live-ion Hall evolution](TOROIDAL_SOLID_POISSON.md#live-ion-hall-hybrid-pic).
Closed electron thermal walls, boundary-qualified equilibria, general mesh
import and distributed or device execution remain open for the annulus.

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

These parameters are not a validated equilibrium or timestep; measure source,
force, boundary and refinement errors for the problem at hand.

Constructor keywords and defaults: `closure = EvolvingElectrons{T}(5/3)`,
`beta0`, `axisymmetric_equilibrium`, `pe0`, `pressure_reservoir = (nothing, nothing)`,
`div_rtol = sqrt(eps(T))`, `div_atol = 0`, `refresh_rtol = sqrt(eps(T))`,
`rf_heating`, `ion_rf_heating`, `particle_boundary = :reject`, `max_wall_contacts = 4096`,
`wall_temperature`, `wall_seed`, `wall_angular_velocity`, `wall_restitution`,
`wall_laws`. `init!` and `toroidal_annulus_diagnostics` default `species` to
the bound populations.

Requirements:

- CPU `Float32`/`Float64` arrays, nearest rounding and gradual underflow.
- At least three radial nodes; odd periodic sizes of at least three.
- `ParticleSet.x` holds logical `(xi, u, v)` positions (angles in turns,
  `[0,1)`); velocities are physical Cartesian components.
- Positions, velocities, `beta` and pressure share one integer time level; there
  is no half-step priming or field subcycling. Four RK4 stages evolve the
  primaries, and a fifth endpoint refresh synchronizes derived fields without
  entering the work quadrature. Each step first re-evaluates the committed
  state to check it; when the step size and RF gain equal the previous ones,
  that evaluation is the first stage.
- Step sizes may vary. Zero duration is a no-op; negative, nonfinite or
  non-advancing durations reject.
- Species order, component identities, counts, positive `q/m` and nonnegative
  weights are fixed after binding. Empty populations and zero-weight tracers are
  allowed, but the collection must deposit positive density at every node (no
  density floor). `init!` may re-admit changed primary data within the same
  configuration and resets the clock and ledger; changing geometry, sources,
  closure, boundaries or tolerances needs a new model.

## Coordinates, metric and cold loading

With `r = r_inner + xi`, elongation `kappa = mesh.elongation`,
`a = mesh.radial_shift`, `b = mesh.vertical_shift` and
`delta = mesh.triangularity`, the physical map is

```text
theta = 2*pi*u; phi = 2*pi*v
R = R0+r*(a+cos(theta)+delta*sin(theta)^2)
Z = Z0+r*(b+kappa*sin(theta))
x = (R*cos(phi), R*sin(phi), Z)
```

The mesh requires `0 < r_inner < r_outer` and `kappa > 0`. With zero
triangularity, `a^2+(b/kappa)^2 < 1` keeps the surfaces nested.
`R0+r_outer*(a−1) > 0` keeps the outer inboard point away from the
cylindrical axis. The hollow inner boundary avoids the poloidal singularity.
`to_cartesian(mesh, logical)` and `to_logical(mesh, cartesian)` convert
between the coordinate systems. For the exact Cartesian owner of a wall
point, use `toroidal_annulus_material_phase(mesh, logical; coordinates=:logical)`.

`MixedShockOperators` supply SBP-(2,1) radial derivatives and periodic
transverse derivatives over logical lengths `(ell, 1, 1)`,
`ell = r_outer - r_inner`. With `tau = T(2*pi)`, the undisplaced circular
metric is `h = (1, tau*r, tau*R)`, `J = prod(h)`, `Gii = hi²`.

The coordinate order `(r, theta, phi)` is left-handed, so the curl orientation
is `sigma = -1`. The primary field is `beta^i = J*B^i` with covector
`B_cov = G*beta/J`. Public `B`, current, electric and velocity fields are
Cartesian. `simulation.fields.E` is the field of Ohm's law at every node and
`simulation.fields.Ecov` its covector, whose curl changes `beta`.

Nodal quadrature is `Hradial[i]*du*dv` times `J` for physical volume. The
positive-radial face area vector is `J*grad(xi)*du*dv`, reversed at the inner
face. Collocated flux arrays have no staggered face degrees of freedom and no
exact local finite-volume Gauss law.

### Elongation and displaced surfaces

`elongation` scales the vertical semi-axis. `Z0` sets the vertical axis
location. `radial_shift` and `vertical_shift` give the radial and vertical
motion of the surface center per unit minor radius. All three parameters
default to zero. For `s = sin(theta)`, `c = cos(theta)` and `h_u = tau*r`,
the nonzero metric entries and positive volume Jacobian are

```text
G_rr = (a+c)² + (kappa*s+b)²
G_ru = h_u*((kappa*s+b)*kappa*c-s*(a+c))
G_uu = h_u²*(s² + kappa²*c²)
G_vv = (tau*R)²
J    = (kappa*(1+a*c)+b*s)*tau²*r*R
```

The signed map determinant is `−J`. In coordinates `(R − R0, (Z − Z0)/kappa)`,
two surfaces at radii `r1 < r2` have center separation
`sqrt(a^2+(b/kappa)^2)*(r2−r1) < r2−r1`. The inverse evaluates the exact
sign of `(R−R0−a*q)^2 + ((Z−Z0−b*q)/kappa)^2 − q^2` at trial radius `q`.
Each fixed wall uses that same level and its own center.
Contact reconstruction uses exact rational unit directions and retains
exact wall membership in the material phase.

For example, let `R0=3`, `r_inner=0.5`, `r_outer=1`, `elongation=1.5`,
`Z0=0.5` and both shell shifts equal to `0.25`. These are the
cylindrical coordinates at the four extrema of each surface.

| Surface | At `u=0` | At `u=0.25` | At `u=0.5` | At `u=0.75` |
|---|---|---|---|---|
| Inner | (3.625, 0.625) | (3.125, 1.375) | (2.625, 0.625) | (3.125, −0.125) |
| Outer | (4.25, 0.75) | (3.25, 2.25) | (2.25, 0.75) | (3.25, −0.75) |

The full Gram matrix is used for magnetic covectors and energy, the reciprocal
frame for pressure gradients and logical ion drift, and `J*a^i·u_e` for
electron volume flux. Loaders use the mapped volume and Raycon locates
absorption midpoints in the same geometry. The torus volume between the walls
is `kappa*tau^2*(r_outer^2*R_center_outer−r_inner^2*R_center_inner)/2`.

### Triangular cross sections

`triangularity` defaults to zero. A nonzero signed value applies a
height-dependent radial displacement to each shell. With `B = b/kappa`,
the mesh admits the conservative global bounds

```text
abs(delta) < 1/2
sqrt(a^2+B^2) + abs(delta)*(1/2+abs(B)) < 1
```

The first bound makes the major radius increase with `cos(theta)`, so
the inboard and outboard extremes stay at `theta=pi` and `theta=0`.
The second keeps `kappa*(1+a*c+B*s−delta*s*c*(s+2B))` positive at every angle.
This is the meridional determinant after dividing out `r`. Positivity
persists throughout the deformation from the nested ellipse and ensures
the angle about `(R0,Z0)` winds once with strictly positive derivative.
The cross sections are nested scaled copies of that closed curve. The
constructor also checks representable positive Jacobian and major-radius
bounds and distinct inner and outer major-radius extrema.

The analytic meridional derivatives are

```text
R_r = a+c+delta*s^2           Z_r = b+kappa*s
R_u = tau*r*(-s+2*delta*s*c)  Z_u = tau*r*kappa*c
```

Their Gram matrix and reciprocal frame drive field pairing and transport.
The signed determinant remains `−J`. The positive radial area vector has
meridional components proportional to `(kappa*c, s*(1−2*delta*c))`.
The horizontal shear of the elliptic disk preserves its cross-sectional
area and displaces its mean major radius to `R0+(a+delta/4)*r`. Substituting
that centroid in the torus volume formula gives the represented nominal
volume between the walls.

For the example above with `triangularity=0.25`, the top and bottom have
`R=3.25` on the inner surface and `R=3.5` on the outer surface. Their
`Z` values and the inboard and outboard coordinates are the same as in the
table. The same map supplies physical heights and radii to imported
equilibria, loaders and Raycon projection.

The inverse evaluates the fixed-radius level using
`Yz=(Z−Z0−b*r)/kappa` and `C=R0+a*r+delta*Yz^2/r`. Its exact sign is
that of `(R−C)^2+Yz^2−r^2`, evaluated without a rounded Cartesian major
radius. At an admitted trial root, the poloidal direction follows from
`s=Yz/r` and `c=(R−C)/r`. The material phase uses this level to distinguish
exact wall points from rounded logical endpoints.

The cold loader `load_toroidal_annulus_cold!(ions, mesh; number_density,
velocity = (0,0,0), particles_per_cell = (1,1,1))` needs exactly
`(Nr-1)*Nu*Nv*prod(M)` particles. Markers sit on a quiet lattice of strict
subcell interiors with weight

```text
w = number_density * J(marker) * logical_cell_volume / prod(M)
```

and the given constant Cartesian drift. IDs and tags are kept; nothing is
published if any check fails. Uniform deposited density is not promised.

`toroidal_annulus_vacuum_flux(mesh; strength = 1)` returns `beta` for
`B = (strength/R) e_phi`, i.e. only `beta3 = J*strength/(h3*R)`. Cold
stationary ions with constant pressure in this field are not a solved
equilibrium; measure the current, force and residual.

### Imported axisymmetric magnetic seed

Pass an axisymmetric table as `axisymmetric_equilibrium` (instead of `beta0`)
to seed poloidal and toroidal field. `psi[i,j]` is poloidal flux per radian at
`(R[i], Z[j])`; `F` is `R*B_phi`, a constant or a profile:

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

Axes must be strictly monotone (either direction). `psi` is interpolated
bilinearly at the annular `(R, Z)` nodes and `F` linearly at the sampled flux
label. An uncovered node or label rejects the constructor. Supply the `R`
and `Z` axes in the same frame as the mesh map. For the example above,
`R = 2.25` to `4.25` and `Z = −0.75` to `2.25` cover both spatial extents.

`read_toroidal_geqdsk(path_or_io; ...)` builds the same table from an EFIT or
other ASCII G-EQDSK file (fixed-width or whitespace-separated, Fortran D
exponents accepted; metres, Wb/rad, T·m). Keywords:

| Keyword | Default | Meaning |
|---|---|---|
| `flux_units` | `:per_radian` | `:total` converts total Wb to Wb/rad |
| `poloidal_sign`, `toroidal_sign` | `1` | set `-1` to flip a source convention |
| `z_origin` | `0` | explicit height, or `:magnetic_axis` to center on the axis |
| `f_exterior` | `:strict` | `:edge_constant` extends `F` beyond the plasma boundary |
| `electron_pressure_scale` | `nothing` | import tabulated pressure times this factor as electron pressure |
| `pressure_exterior` | `:strict` | `:edge_constant` extends the pressure profile beyond the boundary |

[G-EQDSK format](https://w3.pppl.gov/ntcc/TORAY/G_EQDSK.pdf).
With `z_origin=0`, set `Z0` in the exported height frame. With
`z_origin=:magnetic_axis`, use `Z0=0` for a mesh centered at that axis.
For a pre-normalized table, add `pressure = (psi = labels, values = pe)`; it is
interpolated at the same flux labels. Supply either that profile or `pe0`.

The convention is `B = grad(psi) × grad(phi) + (F(psi)/R) e_phi`. With
`A_v = tau*psi` and the left-handed orientation,

```text
beta^xi = -D_u A_v
beta^u  =  D_xi A_v
beta^v  =  J F(psi)/(h_v R)
```

using the solver's own SBP and Fourier derivatives. `init!` checks the
resulting divergence with the usual gate. The imported normal traces on both
walls become the fixed flux through their faces (zero where the face is a flux
surface). Checkpoints store the evolved fields and both traces, so the table is
only needed at construction; a destination must be built with matching data or
a `beta0` with the same traces.

### Finite-temperature rotating load

`load_toroidal_annulus_rotating!(ions, mesh; number_density, ion_temperature,
electron_temperature, angular_velocity = 0, particles_per_cell = (1,1,1))`
loads one ion population and returns an electron-pressure array for `pe0`. Each
quiet subcell point carries 27 velocity markers: per Cartesian component,
weights `(1,4,1)/6` at `(-1,0,1)*sqrt(3*Ti/m)` around the local drift (exact
Gaussian moments through degree five).

For `B = strength*e_phi/R`, rigid rotation `u = Omega*R*e_phi` with constant
`Ti`, `Te` gives the interior kinetic Maxwellian `f ∝ exp(-(H - Omega*P_phi)/Ti)`:

```text
n_i(R) = n_ref * exp(m*Omega^2*(R^2 - R0^2)/(2*(Ti + q*Te)))
pe(R)  = q*Te*n_i(R)
E(R)   = -Te*grad(log(n_i))
```

`number_density` is `n_ref` at `R0`.

```julia
ions = ParticleSet{3,T}(27*N; q=1, m=1)
pe0 = load_toroidal_annulus_rotating!(ions, mesh;
    number_density=1, ion_temperature=0.02, electron_temperature=0.01,
    angular_velocity=0.02, particles_per_cell=M)
simulation = ToroidalAnnulusHybridPIC(mesh, [ions]; beta0, pe0)
```

At nonzero rotation this field has a tangential part on the walls, whose faces
have none. Currents therefore start there. Velocity tails are not resolved.

### Canonical finite-temperature load in an imported field

`load_toroidal_annulus_canonical!(ions, mesh; equilibrium, ion_density,
ion_temperature, electron_temperature, particles_per_cell = (1,1,1),
density_exterior = :strict, angular_velocity = 0, electrostatic_potential = 0)`
loads an ion equilibrium of prescribed static axisymmetric fields and returns
the matching `pe0`:

```text
P_phi    = m*R*v_phi + q*psi = m*(x*v_y - y*v_x) + q*psi
psi_star = P_phi/q = psi(R,Z) + (m/q)*(x*v_y - y*v_x)
H        = m*|v|²/2 + q*Phi
f(x,v)   ∝ N(psi_star) * exp(-(H - Omega*P_phi)/Ti)
```

Here `Phi` is the electrostatic potential and `Omega` is the signed angular
velocity. The shifted Maxwellian has quadrature centre `Omega*R*e_phi`.
Its density multiplier is `exp(D/Ti)`, where

```text
D = m*Omega²*(R² - R_ref²)/2 + q*Omega*(psi - psi_ref) - q*(Phi - Phi_ref)
```

The reference values are taken at the first radial/poloidal mesh node, where
the multiplier is one. A constant shift of `Phi` cancels. At zero rotation
and constant potential the original canonical distribution is recovered.
Its quadrature gives `n_i = N(psi)` and `n_i*u_phi = (Ti*R/q)*dN/dpsi`
while a point's labels stay in one linear segment of `N`. For constant
`N`, the flow is rigid rotation and the density is `N*exp(D/Ti)`.

- `equilibrium` is the same table as `axisymmetric_equilibrium`; only `psi` is
  sampled, at each marker's `(R, Z)`. An uncovered marker rejects.
- `ion_density` is a positive constant or a `(psi = labels, values = N)` table;
  `density_exterior = :edge_constant` clamps labels to the table ends.
- `electrostatic_potential` is a finite constant or a
  `(psi = labels, values = Phi)` table. The table must cover the local magnetic
  flux at every mesh node and load point.
- Markers use the same 27-point quadrature in the local `(e_R, e_phi, e_Z)`
  frame. Particle weights use the canonical momentum of the rounded
  Cartesian velocities. The returned pressure is `q*Te*n_i` at every node.
  When the spatial exponential exceeds the ordinary evaluation range,
  its enclosure is narrowed after applying the weight or pressure factors.

```julia
ions = ParticleSet{3,T}(27*N; q=1, m=1)
pe0 = load_toroidal_annulus_canonical!(ions, mesh;
    equilibrium=magnetic_seed, ion_density=(psi=labels, values=density),
    ion_temperature=0.02, electron_temperature=0.01, particles_per_cell=M,
    angular_velocity=0.02, electrostatic_potential=(psi=labels, values=potential))
simulation = ToroidalAnnulusHybridPIC(mesh, [ions];
    axisymmetric_equilibrium=magnetic_seed, pe0,
    pressure_reservoir=(p_inner, p_outer))
```

`magnetic_seed` must omit `pressure` when `pe0` is given. The potential
profile defines the ion distribution used at loading. The hybrid model
computes its evolving electric field from Ohm's law.
Measure the force and Grad–Shafranov residuals and check the wall traces
to assess coupled equilibrium. Checkpoints use the same particle and field
phase for both canonical loads.

## Coupling, walls and pressure

Units are Omega_ci hybrid normalization with unit elementary charge and `mu0`.
Weights are physical particle numbers. Electron density is `n = sum(q*w*S)/V`,
`ui = Ji/n` and `ue = ui - Jcurrent/n`. The only closure is ideal massless
`EvolvingElectrons` with `gamma > 1`; pressure is evolved. There are no
resistive, hyperresistive, electron-inertia, collisional or electron heat
conduction terms. [Raycon heating](RAYCON_ANNULUS_HEATING.md) can add an electron
power profile through `rf_heating` and an endpoint ion receiver through
`ion_rf_heating`. Both channels support scheduled power, finite launch
capacity and opening-state Raycon feedback.

CIC deposition and gather use the same tensor coefficients (folded radial
endpoints, periodic angles) with no renormalization or charge repair. Vectors
are interpolated by their Cartesian components, so a uniform field stays
uniform. Components in the plane of the torus turn with `ϕ`, and markers spread
over the cells find them weakened by about `Δϕ²/12`. A plasma that does not
depend on `ϕ` therefore needs a fine mesh along the torus as well: with three
nodes the ring wave of case [44](../validation/44_toroidal_annulus_walls/README.md)
has a velocity error of 98%. With 33 nodes the
[measured error](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51466205841/job/159048890687)
is 3.73% in velocity and 3.47% in the magnetic field. Each
stage refreshes density, current, `B`, curl current, pressure gradient, Ohm
field, electron velocity and pressure divergence. Ohm products
outside the normal range are recomputed exactly and rounded once. A stage whose whole Ohm
field underflows rejects, and fresh `beta` must pass the divergence gate; no
projection or filter repairs it.

### Conducting walls

A node on a wall stands for the half cell between the face of the wall and the
middle of the first cell. The conditions hold on the face:

- The tangential electric field vanishes, so the normal flux `beta^r` through
  the face keeps its initial value, which may be nonzero.
- No electrons pass the face.

Ohm's law and the particles use the full fields of the node. Only the derivatives
across the half cell start from the face. Let `s = -1` at the inner and `+1` at
the outer wall, `Hf` the radial norm entry of the wall, which is half of the radial
spacing, `U = J*(a·ue)` the electron contraflux, and `beta_f` the flux through
the face. The nodes on a wall then use

```text
d(beta^u)/dt = curl^u(Ecov) + s*E_v/Hf
d(beta^v)/dt = curl^v(Ecov) - s*E_u/Hf
J*div(ue)    = D_i U^i - s*U^r/Hf
J*div(B)     = D_i beta^i - s*(beta^r - beta_f)/Hf
```

The radial derivatives are then differences between the middle of the first cell
and the face. Summation by parts gives three exact balances:

- The magnetic power is minus the current work, and the thermal power of the
  electrons is their pressure work. Nothing passes through the walls, so the total
  energy of a plasma between them is constant apart from its sources and the
  errors of time integration and rounding.
- Small waves in a uniform plasma without a current therefore cannot grow. The
  script [`annulus_waves.jl`](../benchmark/annulus_waves.jl) measures this.
- `div(B)` does not change. `beta^r` at the nodes on a wall follows the field,
  but its sum over the wall stays constant.

Electrons that do not cross a wall without normal flux have the tangential field
`-grad_t(pe)/n` there. Both conditions therefore agree only where `pe` is constant
along the wall. In a linear model with a pressure that varies along the wall, the
solution between the walls converged to that of another consistent wall law, but
the field and the pressure on the walls did not converge.

### Pressure reservoirs

`pressure_reservoir = (p_inner, p_outer)` gives each wall a fixed nonnegative
pressure, which is a scalar or a poloidal-by-toroidal matrix. A wall with `nothing`
exchanges no heat. `:initial_trace` uses the initial pressures on both walls.
The electrons that Ohm's law draws away from the wall take the place of equally
many electrons, which leave with the pressure of the plasma:

```text
a_in = max(-s*U^r, 0)
nu   = a_in/(J*Hf)
S_p  = -nu*(pe - p_res)
```

Outflow receives no penalty. Pressure is never clipped or overwritten, must
stay finite and nonnegative, and each step requires `h*nu <= 1` (a local
stiffness limit, not a full stability or positivity proof).

With the default `particle_boundary = :reject`, every RK stage must keep each
particle's radial coordinate in `[0, ell]`; otherwise the step rejects. The
material policies below reflect ions physically.

### Finite electron-pressure bath

Either face can take a lumped thermal bath in place of a fixed pressure.
The other face can keep a fixed scalar or profile.

```julia
bath = (number_density=1.0, heat_capacity=10.0, initial_temperature=0.1)
simulation = ToroidalAnnulusHybridPIC(mesh, ions; beta0, pe0,
    pressure_reservoir=(bath, 0.1))
```

The bath's `number_density` is a prescribed normalized number density
`n_b > 0`. Its `heat_capacity` is the energy per unit normalized temperature
`C_b > 0` for the whole face, in the same energy units as the plasma
reservoirs. The initial temperature is nonnegative. The bath evolves its
thermal energy `E_b` with the heat that it exchanges on that face.

```text
E_b(0) = C_b * initial_temperature
p_res  = n_b * E_b/C_b
P_f    = sum_face(V*S_p/(gamma-1))   # positive into the plasma
dE_b/dt = -P_f
```

The heat that ions exchange with the wall is separate. The solver evaluates
bath energy at the same four RK4 stages as the plasma and uses the same
signed heat to debit the bath. A material step advances the bath
through the first source half and starts the second source half from that
temperature. A negative provisional or completed energy rejects the step.
The reported heat uses exact original factors. Pressure-rate and RK
rounding remain in the existing defect ledger.

For a manufactured fixed inflow with uniform plasma pressure `p_*`, let
`G = sum_face(V*nu/(gamma-1))`. The bath approaches
`E_* = C_b*p_*/n_b` with rate `G*n_b/C_b`. A single RK4 map multiplies
`E_b−E_*` by the classical RK4 stability polynomial at `−h*G*n_b/C_b`.

### Cartesian outward-contact queries

`toroidal_annulus_contact(mesh, X, v, h)` returns the first outward wall
crossing of the straight flight `X + t*v`, `0 ≤ t ≤ h`, or `nothing`. The start
must lie in the closed annulus. For wall radius `r_w`, set
`D = Xx² + Xy²`, `Yz = (Xz − Z0 − vertical_shift*r_w)/κ` and
`C = R0 + radial_shift*r_w + triangularity*Yz²/r_w` along the flight.

```text
P(t) = (D + Yz² + C² − r_w²)² − 4 C² D
```

has the sign of the physical radial residual. The other factor,
`(sqrt(D)+C)^2 + Yz² − r_w²`, is strictly positive. Outside the vertical
span this follows from `Yz² > r_w²`. Within the span, inboard clearance
implies `C > sqrt(r_w²−Yz²)`. The polynomial has degree up to eight with
triangularity and four on elliptical walls.

For a flight of duration `h`, the substitution `t = h*u/(1+u)` maps positive
`u` onto the open flight. After clearing denominators, zero or one sign change
in the coefficients gives the exact number of roots there by Descartes' rule.
For more sign changes, rational Sturm sequences isolate the distinct roots.
The search checks endpoints separately and skips a touch that stays inside.
For bisection at `t = a/b`, clearing the coefficient denominators and multiplying
by `b^degree` gives the same sign using only integers.

The result has `wall` (`:inner`/`:outer`), `face` (1/2),
`outward_sign`, `exact_time` (rational bracket) and `time` (mesh-precision
enclosure). The query changes no state.

### Single-contact specular reflection

`toroidal_annulus_specular_contact(mesh, X, v, h)` reflects the velocity at the
first outward contact. At `R=sqrt(D)` the physical normal is proportional to
`((R−C)*Xx/R, (R−C)*Xy/R, Yz*(1−2*triangularity*(R−C)/r_w)/κ)`
and reverses at the inner wall. The contact solver evaluates a polynomial
multiple of this gradient at the isolated root. Material anchors use the
same gradient for thermal and restitution laws.

```text
v′ = v − 2 (v·N) N/(N·N)
```

The incident velocity must be strictly outward and the stored result strictly
inward; grazing rejects. The result includes opposite ion/wall impulses per
unit mass, `specific_velocity_rounding_work` and `remaining_time`.

### Complete stationary-specular Cartesian drift

`toroidal_annulus_specular_drift(mesh, X, v, h; max_wall_contacts = 4096)`
consumes the whole duration with reflections. The returned `position` is an
exact rational Cartesian tuple that can be passed to the next call. After each
contact the path restarts from an anchor exactly on the wall; each component of
`anchor_displacement` from the line contact is at most `2^-precision(T)` times
the axis scale (`R0 + (1+radial_shift)*r_outer` horizontally,
`(κ+abs(vertical_shift))*r_outer` vertically). Each
event records `time` and `exact_contact_time`. Impulses and
`specific_velocity_rounding_work` are summed over events; specular walls supply
no heat. An exhausted budget or grazing event rejects without a partial result.
The per-event bound does not give a global trajectory-error bound.

### Material phase and CIC handoff

`toroidal_annulus_material_phase(mesh, X; coordinates = :cartesian)` keeps the
exact Cartesian `position` and derives a mesh-precision `logical` view and a
`wall` classification; `coordinates = :logical` lifts logical input onto the
exact annulus. Passing a phase to `toroidal_annulus_specular_drift` runs on the
exact position and returns a new `phase`.
`toroidal_annulus_material_stencil(mesh, phase)` returns node pairs and exact
complementary CIC weights per axis (product weights sum to one), so deposition
and gather are adjoint before rounding.

### Coupled specular ion walls

`particle_boundary = :specular` uses the material phase for every ion. Each
step is a collective RK4 source half of `dt/2` at fixed positions, a full
Cartesian specular drift for `dt`, and a second source half; `dt/2` must be
exactly representable. `max_wall_contacts` is shared by all markers in a step.
Raw deposited charge sums to the particle inventory before rounding. There is no
discrete trajectory-current continuity theorem for the anchored drift.

`toroidal_annulus_diagnostics(...).material` includes `phases`, `last_wall`
and `cumulative_wall` (per-face `count`, `impulse`, `rounding`, plus `heat` and
`mechanical` where applicable), `wall_heat` and
`charge_before_density_rounding`. A rejected step leaves phases and ledgers
unchanged.

### Stationary normal restitution ion walls

```julia
state = ToroidalAnnulusHybridPIC(mesh, species;
    particle_boundary=:restitution, wall_restitution=(0.8, 0.6))
init!(state)
step!(state, species, dt)
wall = toroidal_annulus_diagnostics(state).material
```

Each coefficient lies in `(0, 1]`; `1` is the specular law. At the exact inward
normal `n` of the wall anchor,

```text
v_out = v − (1+e) (v·n)/|n|² n
ΔK/m  = −(1−e²) (v·n)² / (2|n|²)
```

so tangential velocity is unchanged. Ion `heat` is nonpositive and the wall
receives the opposite; stored kinetic rounding is separate in `rounding`, and
mechanical work is zero. Outward grazing or a non-inward stored velocity rejects.

### Diffuse thermal ion walls

`particle_boundary = :thermal` with `wall_temperature = (T_inner, T_outer)`
(positive energies) and a nonnegative integer `wall_seed` gives full diffuse
accommodation at stationary walls. At the anchor, the outgoing normal speed is
`sqrt(-2*(Tw/m)*log(U))` with an open uniform `U`, and the two tangential
components are Gaussian with variance `Tw/m` (a flux-weighted Maxwellian; mean
outgoing energy `2*Tw`). The stored velocity must point inward.

Each contact draws from a `Random.Xoshiro` stream keyed by the seed, completed
step, population, marker slot and ID, contact ordinal on that marker, and face.
A rejected step does not advance the step index, so a retry repeats the same
draws. Replay is tied to the Julia runtime and platform.

Per contact, `heat` is the sampled minus incident kinetic energy and `rounding`
the remaining stored change; `wall_heat` is the total received by the walls.

`wall_angular_velocity = (omega_inner, omega_outer)` (signed, radians per unit
time) rotates thermal walls about the Cartesian z axis with surface velocity
`u = omega*(-Y, X, 0)`; draws are made in the wall frame. With
`K_rel(v) = |v − u|²/2`,

```text
heat       = K_sample − K_rel(v_in)
rounding   = K_rel(v_out) − K_sample
mechanical = u·(v_out − v_in) = omega*(X*Δv_y − Y*Δv_x)
```

and their sum equals the represented laboratory kinetic change (each weighted by
mass times weight). Omitting both speeds or passing two zeros selects the
stationary law.

### Independent inner and outer wall laws

```julia
sim = ToroidalAnnulusHybridPIC(mesh, species; beta0, pe0,
    particle_boundary=:mixed,
    wall_laws=(
        inner=(law=:restitution, coefficient=0.8),
        outer=(law=:thermal, temperature=0.25, seed=51, angular_velocity=-0.4),
    ))
```

Each face is `:specular`, `(law=:restitution, coefficient=e)` with
`0 < e ≤ 1`, or `(law=:thermal, temperature=Twall, seed=seed)` with a
nonnegative integer seed and optional signed `angular_velocity`. Specular and
restitution faces are stationary. The global wall keywords are for the
single-law policies only. Thermal draws use that face's seed with the same
keys; every earlier contact on the marker, of any law, advances the ordinal.
The contact budget is shared across both faces.

When either face rotates, `material.last_axial_wall_impulse` and
`material.cumulative_axial_wall_impulse` give the reaction
`X*Jwall_y − Y*Jwall_x` per face; the work supplied to ions is minus that times
the face's angular speed.

## Work observations, rollback and complete restart

Reservoirs are exact rationals: kinetic `K`, metric magnetic `UB` and thermal
`Ue = sum(V*pe)/(gamma-1)`, with `H = K + UB + Ue`. Each RK stage records
particle force work, grid current work, magnetic and thermal power and pressure
work; discretization defects stay visible as signed observations. The thermal
controller power is the sum of `V*S_p/(gamma-1)` over each wall (positive
supplies energy). With the controller work `Wcontroller`, wall heat to ions `Qwall`, wall mechanical work
`Mwall`, contact rounding `Rwall`, ion RF work stored in the velocities
`Qion`, stage residual `Dstage` and RK residual `DRK`, the ledger is

```text
Hnew − Hold − Wcontroller − Qwall − Mwall − Rwall − Qion = Dstage + DRK
```

The same ledger holds cumulatively. In `:reject` mode the wall terms are zero.

Each rational wall anchor can introduce a different denominator. Within a
step, sums of wall heat, mechanical work, rounding and axial impulse combine
equal-sized groups of contacts. The angular momentum diagnostic uses the same
method over markers. All terms stay exact, and the total energy combines the
three work terms on each rotating face before adding the faces.

All trial stages are private. A rejected `init!`, `step!` or restore leaves the
previous public state, clock, report and ledger unchanged. One instance must not
be used concurrently.

`save_checkpoint`/`load_checkpoint!` and `archive_run`/`load_archive!` share
one restore path under integrator tag `:toroidal_annulus_hybrid`. Restore
validates the fixed configuration, source, divergence, boundary and ledger
receipts, then restores fields verbatim; it never calls `init!`, projects
`beta`, overwrites pressure or changes reservoirs. The archive `rng_seed` is
metadata; thermal walls draw from their own `wall_seed` or per-face `seed`,
which the checkpoint binds, and replay regenerates the latest draws. States with
reflecting walls also store exact Cartesian positions and replay the latest contacts
against their endpoints.

The saved endpoint divergence and its tolerance must both match a new
calculation from the saved magnetic flux. Use a compatible FFT environment
to reproduce the divergence exactly.

All states have the schema 86017. The saved configuration names the geometry, the
walls, the reservoirs and all sources, and a state fits only a model with an equal
one. Earlier schemas described walls that clamped the field at their nodes, and
they are refused.

Finite-bath checkpoints bind each face's density, heat capacity and initial
temperature. They store the latest interval's opening and closing bath
energies. Restore recomputes the provisional and closing bath energies from
the saved thermal stage work, including both material halves when present.
It then checks the endpoint fields and work at the restored bath temperature.

Every RK4 stage, including both halves of a material step, must obey
the [face power bounds](../benchmark/measurements/mapped_loading_2026_12_30/README.md#intermediate-pressure-contacts).
An insulated face has zero relaxation and zero power. With no inflow,
the power vanishes even on a prescribed face. Positive input is at most
the maximum recorded rate times the face nodes’ volume-weighted target
pressure divided by γ − 1. The target of a finite bath uses that stage’s
energy. The bound uses exact arithmetic. The full stage pressure fields
are absent from the saved report, so the bound alone cannot identify
every possible exchange.

`toroidal_annulus_diagnostics(...).pressure_bath` reports per-face energy,
temperature, and recent and cumulative work to the plasma. Its combined
accounting includes the bath energy and removes reciprocal bath work from
the cumulative external controller work.

## Manufactured annulus geometry and face work

Run the [operator campaign](../benchmark/annulus_geometry.jl) with
`julia --startup-file=no --threads=1 --project=. benchmark/annulus_geometry.jl`.
It covers circular, elongated, displaced and both signs of triangular shaping
in `Float32` and `Float64`. Complex-step differentiation of the Cartesian
embedding supplies a reference frame, inverse transpose, signed determinant
and radial area vector. A separate check compares the public maps at an
interior point.

Write `V(r) = 2π² κ r² (R0 + (a + δ/4)r)` for the enclosed volume and
`Zc(r) = Z0 + b r` for its mean height. The radial trapezoid integrates
`V′(r)` with signed excess `π² κ (a + δ/4) (r_outer − r_inner) Δr²`.
The campaign checks this bias and integrates two independent nonzero face
fluxes, reversing the sign on the inner boundary.

| Cartesian data | Divergence of flux | Positive radial surface integral |
| --- | --- | --- |
| `p = 1+z`, `u = (x,y,z)` | `div(p u) = 3+4z` | `(3+4Zc)V` |
| `E = (0,x(1+z),1)`, `B = (−y,x,1)` | `div(E×B) = z−1+xy` | `(Zc−1)V` |

The weighted sum of `p div u + u·grad p` must equal the outward pressure
flux. The weighted sum of `B·∂t B + E·curl B` must cancel the outward
Poynting flux. The magnetic check also compares each volume term with
the logical work budget and accounts for the reversed orientation.

On 4, 8 and 16 radial cells with 13 by 5 periodic nodes, the Cartesian
induction rate `−curl E = (x,0,−1−z)` must converge at order two at the
radial midpoint and order one at the faces, each within 0.25. The campaign
also checks a uniform Cartesian field for zero curl. These measurements
use the open operators without the conditions of the walls, so the manufactured
tangential electric field exercises the power through both surfaces.

[The Julia 1.13.5 run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49449093843/job/152217770744)
passed 2,273 regression checks and all 30 manufactured cases. Across the
20 refinement pairs, the observed induction orders were 1.995–2.003 at
the midpoint and 1.002–1.012 at the faces.

## Tests and open scope

The files `test/models/toroidal_annulus_hybrid*.jl` run the coupled model in `Float64`. They
compare the fields, powers, rates and diagnostics of a prescribed plasma with independent values,
follow tracers along their orbits, measure the fourth order of a step and close the account
of every energy, with a finite pressure bath and a pressure profile. Ions that meet the
highest point of each wall must return with the exact momentum, heat and work of the
specular, restitution, rotating thermal and mixed laws. Runs with a finite bath and with
mixed walls restart bit for bit. Changed models, damaged states and changed wall receipts
are refused.

[`test/models/toroidal_annulus_walls.jl`](../test/models/toroidal_annulus_walls.jl) follows
single ions through shifted, elongated and triangular sections and compares each contact with
the section equation. Contacts with closed forms, among them a tangency, run in both
precisions.
The [annulus tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875283896/job/160381687037)
at `abc5037f` passed with the integer sign and root count checks, exact partial sums
through 65 terms and an independent sum of the axial angular momentum for each wall law.
The [solid torus tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875283896/job/160381687243)
also passed with the same root solver.

[`test/initial_conditions/toroidal_annulus_hybrid.jl`](../test/initial_conditions/toroidal_annulus_hybrid.jl)
compares the cold, rotating and canonical loads and the imported flux with their closed forms,
and [`test/meshes/toroidal_annulus_mesh.jl`](../test/meshes/toroidal_annulus_mesh.jl) compares
the metric with the derivative of the documented map and, in both precisions, the map with its
inverse.
[`test/io/toroidal_geqdsk.jl`](../test/io/toroidal_geqdsk.jl) checks the
G-EQDSK reader. Status is tracked in [package status](OPENCODE_PACKAGE_STATUS.md).

The [manufactured campaign](#manufactured-annulus-geometry-and-face-work)
provides metric and volume references for shifted and triangular geometry.
[Case 44](../validation/44_toroidal_annulus_walls/README.md) compares waves between the
walls and a rotating gas with separate solutions.
The P19 results below cover the conducting walls and rotating gas.
Projection across both surfaces and restart with material walls and RF
heating together remain open in both precisions.

Source files: [mesh and metric](../src/meshes/toroidal_annulus_mesh.jl),
[loaders and magnetic seed](../src/initial_conditions/toroidal_annulus_hybrid.jl),
[G-EQDSK reader](../src/io/toroidal_geqdsk.jl),
[coupling](../src/coupling/toroidal_annulus_hybrid_coupling.jl),
[contact query](../src/models/toroidal_annulus_contacts.jl),
[specular reflection](../src/models/toroidal_annulus_specular.jl),
[specular drift](../src/models/toroidal_annulus_specular_drift.jl),
[material phase and CIC](../src/coupling/toroidal_annulus_material_phase.jl),
[material step](../src/models/toroidal_annulus_material_step.jl),
[thermal wall](../src/models/toroidal_annulus_thermal_wall.jl),
[restitution wall](../src/models/toroidal_annulus_restitution_wall.jl),
[fields and boundaries](../src/fields/toroidal_annulus_hybrid_operators.jl),
[model lifecycle](../src/models/toroidal_annulus_hybrid_pic.jl),
[diagnostics](../src/diagnostics/toroidal_annulus_hybrid.jl) and
[checkpoint](../src/io/toroidal_annulus_hybrid_checkpoint.jl).

## Rotating wall cost and reproducibility

The gas in [case 44](../validation/44_toroidal_annulus_walls/README.md)
has 17,280 ions. Each pair used the same machine for both revisions.
The first three pairs used one thread and the final two used
`--threads=auto`. The two times are the second and third
steps, in seconds. The first step includes compilation. After a fourth
profiled step both runs agreed on all saved values and each restored
its own checkpoint exactly.

| Paired run | Before (s) | After (s) | Allocated per warm step before → after (GB) |
| --- | ---: | ---: | ---: |
| [`d8734c36` → `abc5037f`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875281242/job/160381677721) | 227.81, 212.36 | 93.89, 90.79 | 130.32 → 37.15, 117.38 → 36.82 |
| [`abc5037f` → `acfb541a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51881183135/job/160400642649) | 102.91, 97.62 | 48.64, 48.36 | 37.15 → 20.51, 36.82 → 20.40 |
| [`acfb541a` → `aa646fcc`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51883310910/job/160407541848) | 63.49, 61.94 | 43.42, 42.87 | 20.51 → 17.30, 20.40 → 17.23 |
| [`cc7e8edc` → `b2f5f1df`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51884488516/job/160411352403) | 42.61, 41.88 | 35.93, 35.47 | 17.30 → 17.30, 17.23 → 17.24 |
| [`b2f5f1df` → `c4586d06`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51884948706/job/160412836098) | 35.18, 34.70 | 32.70, 32.99 | 17.30 → 16.66, 17.24 → 16.42 |

In the second comparison, saving went from 69.80 to 41.61 seconds
and loading from 59.92 to 31.66 seconds. The outer wall heat denominator
grew from 2,293,972 to 6,589,377 bits over the first three steps. These
timings cover only early steps. The [full gas run](../validation/44_toroidal_annulus_walls/README.md#results)
at `02a7ddb0` passed all 19 checks in 15,492 seconds, with a peak of
7.92 GB. The last 64 steps averaged 69.7 seconds per step.

Starting with `b2f5f1df`, material wall flights can use shared-memory
threads. Ranges write disjoint particles in the proposed endpoint. Each
uses a share of the contact budget. If a particle needs more contacts,
the ordered merge resumes that particle from its original phase and
spends the remaining global budget in marker order. Thermal draws use the
marker and contact identities. The merge preserves event order. Run
[`annulus_gas.jl scaling`](../benchmark/annulus_gas.jl) to launch all three
thread counts on the same machine.

At `4e6091e6` the [one-host comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51922397378/job/160532530337)
used Julia 1.13.5 on an AMD EPYC 9V45. Every saved value after four
steps agreed across the three thread counts, including the ordered
contacts and wall receipts. Restoring the one-thread file on two and
four threads reproduced the uninterrupted fifth step.

| Threads | Steps 2 and 3 (s) | Mean relative speed | Save / load (s) | Peak through load (GB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 31.88, 31.83 | 1.00× | 33.12 / 26.23 | 3.59 |
| 2 | 30.38, 28.89 | 1.07× | 32.87 / 23.26 | 4.68 |
| 4 | 24.42, 24.36 | 1.31× | 30.67 / 22.90 | 6.39 |

Relative speed divides the serial mean time by each mean time. These
two early steps measure the complete solver. They do not predict
scaling over the full rotating gas run.

## Package gates

The following table records the earlier CPU qualification. P19 reopened
after [independent checks](../benchmark/measurements/mapped_hybrid_replay_2026_12_29/README.md)
of sheared equilibria, storage and annular replay. The passes below
refer to the cited revisions. The integrated changes require renewed
threaded continuation, cost review and CI.

Earlier record of P19 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers this model and the [sheared periodic hybrid](SHEARED_PERIODIC_HYBRID.md) on one CPU
process. Imported equilibria and further geometry belong to P20.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | Maps, metric, equations, walls, reservoirs, precision and limits are in the two guides. |
| G2 architecture | pass | One set of operators and one step serve all sections, walls and sources of the annulus. |
| G3 discriminators | pass | [Seeded faults](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51406516859) in the operators, reservoirs and the model with the present walls: 54 of 60 noticed. An [earlier run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51378408462) noticed 54 of 60 in the sheared model. The others repeat a check, skip a zero, widen a tolerance that the test brackets, or belong to other tests. |
| G4 independent result | pass | The [manufactured geometry](#manufactured-annulus-geometry-and-face-work) and the [sheared wave](SHEARED_PERIODIC_HYBRID.md#circular-hall-mode) reach their orders. Small waves [do not grow](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51403441883) between the walls. [Case 44](../validation/44_toroidal_annulus_walls/README.md#results) passed all 49 checks at `02a7ddb0`, including [30 wave checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51922297030) and [19 rotating gas checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51887640432). |
| G5 failure | pass | The tests check that a rejected step, a contact limit and an empty bath leave the state unchanged. |
| G6 persistence | pass | Raw and archive files continue with the same bits for each wall, and damaged files are refused. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51936386500) passed all 11 jobs at `a34fc618`, including the [sheared restart checks](SHEARED_PERIODIC_HYBRID.md#tests). |
| G8 backends | pass | [One, two and four threads](#rotating-wall-cost-and-reproducibility) reproduced the wall history and continued step. The sheared model is serial. GPU and distributed toroidal work belongs to P20. |
| G9 resources and review | pass | The [annulus benchmark](../benchmark/annulus_step.jl) uses the default `:reject` particle boundary. A step takes [12 µs per ion](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51406510165) in a circular section and 21 µs in a shaped one, and allocates 6 to 7 kB per ion. The [gas benchmark](../benchmark/annulus_gas.jl) measures rotating thermal walls separately. A step of the sheared model with 27,000 ions takes [417 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51382000251), or 15 µs per ion, and 62 MB. Saving takes 94 ms and loading 109 ms. ANNULUS-COST-001 in the [cost record](DEEP_DEBUG_TRACKER.md) tells how the annulus reached this cost. |
| G10 documentation | pass | The two guides, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
