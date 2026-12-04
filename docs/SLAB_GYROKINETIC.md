# Full-f slab gyrokinetics

This family evolves a self-consistent gyrocentre population and potential in a
3D periodic Cartesian box. Source implementation is separate from runtime,
scientific convergence, independent-code and resource acceptance. Those gates
remain open; the broader CAP-006 fusion/gyrokinetic/AMR goal is incomplete.

`GyrocentreSet{T}` stores three `X` vectors, `vpar`, physical `mu`, number
`weight`, `id`, `tag`, fixed signed nonzero charge `q` and positive mass
`m`. It is a full-f population with one parallel velocity and physical
magnetic moment. `T` is Float32
or Float64; `FourierGrid{3,T}` needs at least three nodes per axis. Both odd and
even grids are admitted. Each population may be empty or have zero-weight
tracers; the whole collection must carry positive full-f number.

```julia
g = FourierGrid((9, 9, 9), (8.0, 8.0, 8.0))
population = GyrocentreSet{Float64}(2; q=1, m=1)
population.X[1] .= (2.0, 6.0)
population.X[2] .= (3.0, 5.0)
population.X[3] .= (2.0, 6.0)
population.vpar .= (-0.1, 0.1)
population.mu .= 0.01
species = [population]
simulation = SlabGyrokineticPIC(g, species; B0=1, Te=1, e=1, nring=16)
init!(simulation, species)
step!(simulation, species, 0.001)
report = slab_gyrokinetic_diagnostics(simulation)
save_checkpoint("slab.bin", simulation, species)
load_checkpoint!(simulation, species, "slab.bin")
```

The example is an API illustration, not a validated physical equilibrium or
accepted numerical result. Choose the timestep and marker sampling through the
physical problem and convergence studies; there is no gyrokinetic timestep
certificate borrowed from the hybrid whistler recommendation.

## Physical model and units

The default fixed field is `(0,0,B0)`, with B0 positive. The electrostatic model
uses uniform equilibrium densities. By default, it leaves magnetic moments
fixed. The optional pitch diffusion source evolves them as described below.
Counts, charges, masses and full-f number weights stay fixed. An optional
static planar or full-vector field adds mirror and curvature forces. The
kinetic electron policy is described below. The constant-guide kinetic slab also
admits a self-consistent parallel vector potential. Toroidal geometry, nonlinear
polarization and adaptive, MPI or device execution remain open.

Equations use coherent SI form. Supply Te in energy units for the modified
adiabatic policy. The default e=1 is appropriate only when the selected
charge unit gives that value; supply a consistent elementary-charge magnitude
for SI data. There is no implicit Gaussian c, vacuum permittivity or hybrid
mu0 normalization. For normalized inputs the reference scales must satisfy
`v*=L*/t*`, `B*=m*/(q*t*)`, `phi*=m*L*²/(q*t*²)`, and
`mu*=m*L*²/(t*²*B*)`, with consistent number/volume units. Archive metadata defaults
to this coherent SI-form convention; conversion through PlasmaUnits is not
performed.

Stored mu means `m*vperp²/(2B(X))`, where `B(X)=B0` in the uniform slab.
Thus `rho²=2*m*mu/(q²*B(X))`. Radius construction retains the complete source
factors through the shared exact square-root owner. Positive mu must yield a
finite nonzero radius. Zero mu has exactly zero radius, with the same ring count.

Physical number weights already include their initial phase-space quadrature
and Jacobian. Let `W_s=sum(weight_s)`, `V=prod(L)`, `n0_s=W_s/V`. For
modified adiabatic electrons, the exact
background is `rho0_Q=sum(q_s*W_s)/V`, `ne0_Q=rho0_Q/e`. It neutralizes the exact
inventory. Rounded ne0_display is metadata, never the owner of that identity.
The field uses independently rounded susceptibilities
`chi=sum(m_s*n0_s)/B0²`, `alpha=e²*ne0_Q/Te`; both and displayed ne0 must be
positive finite normal values.

Define P as subtraction of the y-z plane average at each x. The electron law is
`ne=ne0_Q+(alpha/e)*P(phi)`. It has no response to zonal y/z-zero modes. Every
stage requires its complete electron density to materialize finite and positive;
there is no density floor. This is a linear modified adiabatic approximation.
The reported response amplitude and k-perp-radius coverage do not certify the
small-fluctuation/long-wavelength ordering.

The equilibrium polarization and modified adiabatic ingredients follow the
model distinctions in [Lanti et al., ORB5, sections 2.2, 2.3.1 and 2.3.3](https://arxiv.org/pdf/1905.01906v1).
Their toroidal discretization and validation do not transfer to this slab family.
The physical magnetic-moment convention is also given by
[Fitzpatrick, guiding-centre motion](https://farside.ph.utexas.edu/teaching/plasma/Plasmahtml/node18.html).

## Coupling, field equation and time phase

The default fixed-radius rings use the robust slab geometry and phase order. The
existing TSC basis deposits physical gyroaveraged ion charge and interpolates
the same potential. Force differentiates that interpolated basis, using centered
potential differences that annihilate a constant represented potential. It is
not a TSC gather of a separately differentiated spectral electric field.

With modified adiabatic electrons the field equation is
`chi*(-Delta_perp)phi+alpha*P(phi)=Pi0(rho_gc)`, with zero
potential DC. Its symbol uses full perpendicular Fourier k, including even-grid
Nyquist. Only DC is null; using the centered first-derivative k squared would
create an incorrect unscreened zonal checkerboard nullspace. The non-DC symbols
must be finite positive normal values with finite inverse gain.

A fresh potential transform checks the original coefficient expression against
the source transform before acceptance. The norm is the maximum real/imaginary
modal residual divided by grid count, with `atol+rtol*source_norm` in density
units. Gauge allowance is `atol/lambda_min+rtol*potential_norm` in potential
units. These comparisons retain exact physical scales; saturated displayed
receipts cannot cause Inf/Inf acceptance. Source DC mean, charge-deposition
defect and gauge residual remain visible.

Characteristics are `Xdot=(-psi_y/B0,psi_x/B0,vpar)` and
`vpardot=-(q/m)*psi_z`, retaining original charge/mass factors. All four classical
RK4 stages re-deposit the entire collection and solve the common field. A fifth
endpoint refresh synchronizes stored phi/rho with completed X/vpar. The existing
RK affine owner retains original durations through range repair. No field is
frozen across stages, and no velocity is at a hidden half time.

Initialization privately wraps initial coordinates and constructs the field,
then publishes time=step=last_dt=0. Actual zero dt is a validated no-op;
nonzero inputs disappearing under conversion reject. Positive steps require a
representably advancing clock. Failed stages leave all public physical arrays,
clock and previous receipt unchanged. There is no automatic timestep retry or
partial species publication. Public arrays/owners retain identity and count.

Nearest rounding and gradual underflow are checked entry conditions. Lost
nonzero FFT rescaling or modal division rejects before publication; the family
does not promise arbitrary active-mode FFT cancellation accuracy. Ordinary
CPU storage and all public/private/FFT/metadata roles must be independent,
including empty arrays. Give each concurrent simulation its own grid and work.
The busy guard prevents reentry; it is not synchronization against external
mutation. Ready public arrays are read-only between calls; use init! after
editing positions/parallel velocities or fields.

## Static planar mirror geometry

Use `SlabGyrokineticPIC(g, species; B0, Te, mirror_amplitude=0.5)` to enable a
periodic magnetic mirror. The dimensionless amplitude `a` is finite and
nonnegative. Zero selects the original slab. The collisionless mirror mover
holds physical magnetic moments fixed. The optional pitch source evolves them
in separate fixed-position substeps.

With `u(z)=a*sin(2π*z/Lz)` and `W=sqrt(1+u²)`, the imposed field is
`B_vec = B0*(u,0,1)`, its magnitude is `B=B0*W`, and its direction is
`b=(u,0,1)/W`. The field is divergence free in the Cartesian box. Along
each field line `b_z=1/W > 0`, so particles encounter a varying magnitude.
`B'=B0*u*u'/W` and `curl(b)=(0,u'/W³,0)`. In particular `b⋅curl(b)=0` and
`b⋅B_star=B`, with `B_star=B_vec+(m*vpar/q)*curl(b)` at every parallel
velocity.

For `psi` the gyroaveraged potential and `A=mu*grad(B)+q*grad(psi)`, the
guiding-centre Hamiltonian bracket gives

```text
Xdot    = (vpar*B_star + b × A/q)/B
vpardot = -(B_star ⋅ A)/(m*B)
```

The gyroangle-integrated phase-space measure is `2π*B/m * d³X*dvpar*dmu`.
The weighted flow has zero divergence. In the spatial divergence of
`B*Xdot` the term `curl(b)⋅A/q` cancels the parallel-velocity derivative
of `B*vpardot`. Particle weights represent physical number with the initial
quadrature measure already included, and remain fixed along characteristics.
The deposit divides this fixed marker inventory by Cartesian cell volume.

Each RK stage computes the local ring radius `sqrt(2*m*mu/(q²*B))` and
uses the smooth perpendicular frame `e1=(1,0,-u)/W`, `e2=(0,1,0)`.
The same cached stage geometry drives TSC deposition and potential evaluation. The
gather differentiates the ring with respect to its centre z, including
`rho'=-rho*B'/(2B)` and `e1'=-u'*b/W²`. The gathered force is the centre
derivative of the same gyroaveraged coupling, including the varying
finite-Larmor-radius response. The ring model presumes the usual separation
of gyro-radius and geometry scales.

The default self-consistent field uses homogeneous reference polarization
and adiabatic response with `B0` and the reference x-y perpendicular projection.
Every stage and the endpoint redeposit the local rings before solving that
field law. With exact spatial operators, the symmetric field quadratic
gives the potential gradient `q*grad(psi)`. The continuous-time energy
balance follows from `A⋅Xdot + m*vpar*vpardot = 0` and the field pairing.
Transform, interpolation, geometric rounding and time advancement have
separate numerical errors. With the default polarization, the inhomogeneity
enters through the kinetic geometry and ring coupling.

For a source-free orbit with constant potential, the particle invariant is
`E=m*vpar²/2+mu*B(z)`. For `mu > 0` and `mu*B_min < E < mu*B_max`, the
parallel velocity reverses at `mu*B(z)=E`. Between turning points
`zdot=b_z*vpar`. The analytical bounce period is twice the integral of
`1/(b_z*sqrt(2*(E-mu*B)/m))` between the two turning points of a well.
The mover evolves through `vpar=0` using the smooth force. A self-consistent
nonuniform potential contributes to the actual mirror force.

The diagnostics use the current `mu*B(z)` energy and current local ring
radii. The reported `k_perp*rho` coverage uses the full-k corner envelope
relative to the local frame. Parallel momentum remains a diagnostic since
the static mirror breaks parallel translation symmetry.

### Full-vector periodic guide field

Use `mirror_y_amplitude` together with `mirror_amplitude` to prescribe
both transverse components:

```julia
simulation = SlabGyrokineticPIC(g, species; B0=1, Te=1,
    mirror_amplitude=0.4, mirror_y_amplitude=0.25,
    polarization=:local_perpendicular)
```

With `u=aₓ sin(kz)`, `v=aᵧ cos(kz)` and `k=2π/Lz`, the field is
`B=B0*(u,v,1)`. It is divergence free because its variation is along z
and its z component is constant. The represented sine/cosine pair lies on
the exact rational unit circle. Equal amplitudes give a constant magnetic
magnitude with a rotating direction. Zero y amplitude retains the existing
planar policy. Either source amplitude may be zero, and active amplitudes
must survive conversion to grid precision.

Let `W²=1+u²+v²`, `b=(u,v,1)/W`, and let primes denote z derivatives.
The vector geometry includes `curl(b)=(-b_y',b_x',0)` and the torsion
`b·curl(b)=(v*u'-u*v')/W²`. With the original signed particle charge, use

```text
B* = B + (m*vpar/q)*curl(b)
B*par = |B| + (m*vpar/q)*b·curl(b)
A = mu*grad(|B|) + q*grad(gyroaverage(phi))

Xdot = (vpar*B* + cross(b,A)/q)/B*par
vpardot = -dot(B*,A)/(m*B*par)
```

The same force and denominator in both rows give
`A·Xdot + m*vpar*vpardot = 0` in the original-factor stage algebra.
The solver admits strictly positive `B*par` at its evaluated stages and
synchronized endpoints. When the torsion contribution opposes `|B|`,
the admission also compares its exact square with the original `|B|²`
before square-root approximation. A pitch event checks the factor before
and after scattering even if the represented ring radius stays equal.
The diagnostic reports `minimum_parallel_Bstar` over the stored markers.
These checks cover the evaluated phases, while a continuous path between
stages needs its own guiding-centre domain qualification.

The ring uses `e₁=(1,0,-u)/sqrt(1+u²)` and `e₂=cross(b,e₁)`, a smooth
frame over the full admitted periodic field. Deposit and gather evaluate
the same periodic TSC ring. The parallel electric force differentiates
the ring pullback in z, including the analytic derivatives of both
directions and `rho'=-rho*|B|'/2|B|`. The local radius and pitch energy
use the actual local magnitude. The `k_perp*rho` diagnostic uses the
full-k rectangular corner envelope of `|k×b|`.

### Local perpendicular polarization

Set `polarization=:local_perpendicular` on the same constructor to make the
polarization operator follow the static local field. It uses the uniform
reference mass density and the existing coefficient `chi`, replacing the
reference scalar perpendicular operator by the local tensor

```text
A(z) = chi/(1+u(z)^2) * (I - b(z)b(z)ᵀ)
L    = (D₊ᵀ A D₊ + D₋ᵀ A D₋)/2 + alpha*P_yz
```

Here `P_yz` is the original subtraction of the y-z plane average for each
x. `D₊` and `D₋` use periodic forward and backward differences with the
grid spacings. Each gradient is attached to its base node, and the paired
forms cancel the first-order difference terms for smooth fields and
coefficients. The implementation applies each oriented row and accumulates
its exact transpose. At a node the tensor quadratic is
`chi*((Dx-u*Dz)^2/(1+u^2)^2 + Dy^2/(1+u^2))`. The tilt is sampled at the
periodic Fourier grid nodes from the same analytic profile used by the ions.
This construction is symmetric and positive semidefinite for the original
represented factors. With zero mirror amplitude, the local perpendicular x-y
symbol uses `4 sin²(k_d dx_d/2)/dx_d²` from the paired differences. The default
`polarization=:reference` retains the full-k Fourier operator.

For the full-vector field the local tensor is `chi/W²*(I-b*bᵀ)`. Its
quadratic is the positive sum
`chi/W⁴*((Dx-u*Dz)²+(Dy-v*Dz)²+(u*Dy-v*Dx)²)`. All cross terms are
included in the original paired differences and their transpose. The
x-only coercivity bound uses the local `A_xx=chi*(1+v²)/W⁴`. The reference
policy continues to use the reference z-directed Fourier polarization.

The only null mode of `L` is constant. Zero electron-response energy
requires an x-only potential, and the x difference has a strictly positive
coefficient on every plane since `b_z > 0`. This also treats the x Nyquist
mode on even grids. On the zero-mean subspace, put
`lambda_x = 16 min_z(A_xx)/(nx dx)^2` and
`Lambda = 4 chi sum_d(1/dx_d^2)`. Here `lambda_x` bounds the x-only
operator below and `Lambda` bounds the polarization operator above. Split
an arbitrary zero-mean field into its zonal part and `P_yz` part. The squared
triangle inequality for the polarization norm gives a lower bound on `L`
of `min(lambda_x/2, alpha/(1+2*Lambda/lambda_x))`. This bound supplies the
gauge scale in the shared field receipt.

Each field stage forms the original projected source `rho_gc-mean(rho_gc)`.
An augmented constant projector fixes the gauge during a normalized cold
CG solve, which is capped at twice the number of nodes. The code then
subtracts the exact mean of the candidate before rounding the stored grid
potential. It recomputes `L*phi-(rho_gc-mean(rho_gc))` with the original
rational rows and compares its mean absolute value to the existing
`field_atol + field_rtol*source_norm`. The mean absolute value bounds all
normalized Fourier components. The source norm keeps its original modal
definition. The fresh residual excludes the gauge augmentation, includes
every row, and remains independent of the CG residual estimate. It also
checks the exact stored potential mean and the same electron-density domain.

The diagnostic polarization energy uses `cell_volume * <phi,L_pol*phi>/2`
from the same tensor rows. The electron term remains the quadratic of
`alpha*P_yz`, and the pairing diagnostic uses the projected particle source.
The four RK4 stages and final refresh still use the actual local-ring
deposition and its matching gather. The bounded CG solve and tensor field
actions operate on private scratch and can reject a step before publication.

## Kinetic electrons with finite vacuum permittivity

Supply a positive `permittivity` and omit `Te` to evolve a signed full-f
collection with kinetic electrons. Put the electron mass and negative charge
on the electron markers. Each marker retains a nonnegative number weight. The
complete represented charge inventory `sum_s(q_s sum_p(w_s,p))` must be exactly
zero and have positive total marker mass. The adiabatic policy still requires
positive-ion markers and a positive `Te`.

```julia
ions = GyrocentreSet{Float64}(1; q=1.0, m=1.0)
electrons = GyrocentreSet{Float64}(1; q=-1.0, m=0.01)
ions.X[3][1] = 2.0
electrons.X[3][1] = 2.1
species = [ions, electrons]
kinetic = SlabGyrokineticPIC(g, species; B0=1.0, permittivity=0.05)
init!(kinetic)
step!(kinetic, species, 0.001)
```

Both signs deposit their gyroaveraged charge and move through the same
stage potential using their own signed `q/m`, local magnetic moment and
Larmor radius. The deposition combines signed contributions from the original
represented marker and TSC factors before rounding each node once. With
reference polarization the field equation is

```text
(chi*(-Delta_perp) + permittivity*(-Delta)) phi = Pi0(rho_gc)
chi = sum_s(m_s * n0_s) / B0^2
```

The conventional and polarization Laplacians also appear in the long-wavelength
gyrokinetic Poisson equation. [Jenkins and Lee, section II.A](https://bp-pub.pppl.gov/pub_report/2006/PPPL-4185.pdf#page=7).
Here the reference symbol `chi*(kx^2+ky^2)+permittivity*(kx^2+ky^2+kz^2)`
uses full wavenumbers, retaining purely parallel and even-grid Nyquist modes.
Only DC is projected. The removed numerical mean and original signed inventory
defect remain visible through the legacy `ion_dc_*` fields of the receipt.
The Boltzmann response is inactive, so its amplitude is zero.

For local perpendicular polarization the dielectric tensor uses the same
paired rows as in the adiabatic model. Its additional vacuum term uses
ordinary periodic forward/backward differences in all three axes. The
positive vacuum term supplies a lower bound
`16*permittivity*min_d((1/(n[d]*dx[d]))^2)` on the zero-mean operator.
The solver uses this bound for the gauge scale and checks a fresh residual
from the original paired tensor and vacuum rows. Both modes support the
planar and full-vector mirrors and the fixed-position pitch source.

The vacuum quadratic is reported as `energy.vacuum_electric`. The total
also includes both species' parallel and magnetic-moment energies and the
polarization quadratic. Finite vacuum permittivity is part of the model.
Small values can make purely parallel modes stiff for explicit RK4. The
kinetic electron ordering, timestep and spatial/velocity resolution require
problem-specific validation. The parallel-vector-potential option and
interspecies relaxation are described below. A constrained
quasineutral kinetic limit remains open.

## Optional local Lorentz pitch diffusion

Supply a positive `pitch_collision_rate` and an explicit `collision_rng` to
activate a constant-rate test-particle source for either magnetic geometry,
polarization or electron policy.

```julia
using Random
simulation = SlabGyrokineticPIC(
    g, species; B0 = 1, Te = 1, e = 1, nring = 16,
    pitch_collision_rate = 0.25, collision_rng = Xoshiro(38),
)
```

The collision subflow holds each gyrocentre position X fixed and scatters
its direction at fixed speed. It preserves the local particle kinetic sphere
`m*vpar²/2+mu*B(X)` up to represented rounding. After integrating gyrophase,
the velocity-space measure is `2π*B(X)/m * dvpar*dmu`. Its Jacobian is constant
in the velocity coordinates at each frozen X, including in the mirror.
The source samples directions on their velocity sphere with fixed particle
number weights. This is a long-wavelength local approximation to the
gyrophase-averaged Lorentz test-particle operator. It omits gyrodiffusion
of the gyrocentre, interspecies recoil, speed diffusion, field-particle
momentum correction and detailed bath dynamics. Use it when omission of
the collision-induced spatial shift is consistent with the chosen physical
ordering. The general numerical context is described in
[Zhang, Fu and Qin](https://doi.org/10.1103/PhysRevE.102.033302), whose
Cayley method differs from the two-angle sampling law used here.

Write ξ=vpar/vspeed. The target continuous pitch generator at fixed speed
is `ν/2 * ∂ξ[(1-ξ²)∂ξ]`. Its Legendre mode `l` decays at
`ν*l*(l+1)/2`. The discrete subflow uses a uniform azimuth and samples a
deflection cosine C of 1 or `1-b`. For half-step s=νh/2, define
`d=1-exp(-s)`, `b=(2/3)*d*(3-d)`, and probability `p=3/(2*(3-d))`
for the nonzero angle. Then `p*b=d` and
`(3/2)*p*b²=d²*(3-d)`. Azimuthal averaging maps the incoming mode
`P_l(ξ)` to `E[P_l(C)]*P_l(ξ)`. The first two factors are
`1-p*b=exp(-s)` and `1-3*p*b+(3/2)*p*b²=exp(-3s)` in exact-real
arithmetic. For fixed l put `a=l*(l+1)/2`. Since `P_l'(1)=a` and
`P_l''(1)=a*(a-1)/2`, the first two complement moments give
`E[P_l(C)]=1-a*d+a*(a-1)*d²/2+O(d³)`. This matches `(1-d)^a`
through second order. The remainder is O(s³) because the nonzero
deflection complement scales with s. The full coupled weak order still
needs refinement.

The source requires `0 < νh/2 <= 1` and a represented positive interval
for each admitted positive h. The rate is in inverse time units and
remains fixed after grid conversion. Ordinary stochastic error and
represented dispersion affect accuracy. Unscattered and zero-speed
markers retain their state. A nonzero-speed marker draws the deflection,
then draws an azimuth if it scatters, in population and marker order.
Zero-weight tracers follow the same rule. The active family owns a copy
of the caller's Xoshiro stream.

With the nonzero deflection, the new parallel target is
`C*vpar + cos(azimuth)*sqrt((1-C²)*2*mu*B(X)/m)`. The complete signed
target uses original factors and a downward-rounded scaled root.
If rounding places the result outside the original sphere, the adjacent
inward representable value is used. New mu uses the remaining speed
squared and must materialize finite, retaining a nonzero remainder.
The rebuilt reference radius and the physical ring radius at X must be
finite, and positive for positive mu.

Two collision half-steps enclose the full four-stage kinetic RK4 map.
Every RK stage uses the moments after the first half. Mirror rings use
the local field at the stage position and the mirror force uses those same
staged moments. The last half acts at the wrapped endpoint and updates mu
and vpar. If a represented radius changes there, the solver redeposits and
refreshes the field for the new rings. When the position and all represented
radii remain fixed, the pre-collision field already represents the endpoint.
A lost range, invalid candidate or failed field solve leaves physical arrays,
phase, report and live RNG unchanged. The
next attempt starts from the live stream. `init!` resets phase and the
last collision receipt while preserving the live pitch RNG.

The diagnostic's `last_pitch_collision` contains counts for both halves,
exact represented kinetic rounding at each half's local B and signed ion
parallel momentum change. The latter represents exchange with the prescribed
scattering bath. A separate signed `field_energy_change` sums the changes in the
stored field quadratic across both fixed-X source halves when a radius
changes. Changing a finite-radius ring can change charge deposition and
field energy even with speed conserved. This receipt does not replace the
usual field pairing diagnostic or establish a total-energy theorem.

## Optional conservative gyrocentre pair relaxation

Pass a positive `pair_collision_rate` and an explicit `collision_rng::Xoshiro`
in the electrostatic slab. The source supports both electron
responses and both polarization discretizations. The default
`pair_collision_weighting=:equal` requires equal positive number weights
within each population for same-population pairs. Use
`pair_collision_weighting=:weighted` for unequal weights within a population
in either a constant or mirror guide. `pair_collision_populations=(i, j)`
pairs two populations in either guide. Zero-weight tracers are outside
the pairing pool. The model admits one collision policy per run.

```julia
using Random
simulation = SlabGyrokineticPIC(
    g, [ions, electrons]; B0 = 1, permittivity = 1, nring = 16,
    pair_collision_rate = 0.25, collision_rng = Xoshiro(38),
)
```

For same-population pairs, the source groups positive-weight gyrocentres by
the containing periodic mesh cell and their population at each half-step. It
shuffles each cell's markers and pairs neighbors in the shuffled order. An
unpaired marker keeps its velocity and moment. An eligible pair relaxes with
probability `1-exp(-pair_collision_rate*dt/2)`. The two
half-steps choose pairs independently using the evolving stream. Positions,
number weights and particle identities are fixed during either source half.
This is a constant-rate model for long-wavelength gyrophase-averaged
relaxation. Gyrocentre displacement and velocity-dependent cross sections
require separate operators.

### Constant-guide parallel and perpendicular relaxation

Write `u=(v₁+v₂)/2` and
`H=m*(v₁-v₂)²/4+B₀*(mu₁+mu₂)`. Both source invariants are multiplied by
the common number weight to give macro-particle quantities. Pairs with
positive `H` are eligible. At fixed `u`
and `H`, the flat velocity measure
`dv₁ dv₂ dmu₁ dmu₂` gives a density proportional to `1-x²` for
`x∈[-1,1]`, where `x` is the signed parallel deviation normalized by
`sqrt(H/m)`. For each fixed `x` the two nonnegative magnetic moments share
the rest of `H` uniformly. The update samples that density using uniform
rejection sampling and sets `v₁′=u+x*sqrt(H/m)` and
`v₂′=u-x*sqrt(H/m)`. A fresh uniform fraction divides the remaining
perpendicular energy between the two markers. The exact-real map
preserves the pair parallel momentum and kinetic energy and has an
expected parallel share of `H/5` after relaxation.

The stored update uses a downward-rounded scaled root and checks the
represented relative kinetic energy before assigning the two moments.
If the velocity stores would exceed the budget, the inward stores are
used, or the rounded mean when no distinct inward pair exists. The
moment stores use the available relative energy and must remain
nonnegative and finite.

### Unequal weights in a constant guide

Add `pair_collision_weighting=:weighted` to the example to allow distinct
positive weights in each population of the constant-guide electrostatic
simulation. Pairs still come from one cell and one population, so both
markers have the same physical mass `m`. With weights `w₁,w₂`, define
`W=w₁+w₂`, the weighted centre velocity `u=(w₁*v₁+w₂*v₂)/W`, the reduced
weight `λ=w₁*w₂/W` and the parallel difference `d=v₁-v₂`. The kinetic energy
above the centre energy `m*W*u²/2` is

`H=m*λ*d²/2+B₀*(w₁*mu₁+w₂*mu₂)`.

Fixing `u` preserves the macro-pair parallel momentum `m*W*u`. The
change from `(v₁,v₂)` to `(u,d)` has unit absolute determinant, and
changing from magnetic moments to their weighted energies has a constant
Jacobian. The signed difference `d′=x*sqrt(2H/(m*λ))` therefore uses the
same density proportional to `1-x²`. The update sets
`v₁′=u+(w₂/W)*d′` and `v₂′=u-(w₁/W)*d′`. It splits the remaining
perpendicular energy uniformly and divides each share by its own `B₀*wᵢ`.
The exact-real law preserves weighted parallel momentum and kinetic energy
and gives a mean relative parallel energy of `H/5`.

The stored update uses a downward-rounded scaled root and checks the
relative budget after storing the velocities. It assigns the remaining
energy to nonnegative moments and records the actual signed differences
in total kinetic energy and parallel momentum using both weights. A
pair with identical weights follows the equal-weight update and draw
sequence. The weights themselves stay fixed.

### Interspecies pairs

Add `pair_collision_populations=(1, 2)` to the example to enable pairs between
the first two populations. The indices are ordered, distinct and one-based.
Each selected population must contain at least one positive-weight marker.
They may have different physical masses and arbitrary positive marker weights.
This option selects interspecies pairs in place of all same-population pairs.
Leave `pair_collision_weighting` at its default `:equal`, which applies to
same-population pairs only. The explicit `:weighted` option selects a different
law and is rejected in combination. Interspecies pairing requires a positive
pair rate and an explicit Xoshiro. It also supports the fixed-canonical
zero-Larmor electromagnetic policy below.

At each source half, the operator sorts the two positive-weight marker lists
into the same periodic cells used by same-population pairing. In each common
cell it shuffles the two lists independently with separate draws from the
staged Xoshiro, then pairs their entries in order up to the lower occupancy.
Each marker is used at most once in that half. Surplus markers and markers
outside common cells retain their source-half velocities and moments. An
empty intersection of occupied cells is a valid no-event half and consumes
no draws. In all cases, particle positions, weights, and identities stay fixed
during the source.

In a constant guide, define the macro masses `Mᵢ=mᵢ*wᵢ`, perpendicular
factors `Cᵢ=B₀*wᵢ`, centre velocity `u=(M₁*v₁+M₂*v₂)/(M₁+M₂)`, reduced mass
`λ=M₁*M₂/(M₁+M₂)` and difference `d=v₁-v₂`. The relative kinetic energy is

`H=λ*d²/2+C₁*mu₁+C₂*mu₂`,

and the full kinetic energy is `H+(M₁+M₂)*u²/2`. The coordinate changes to
`(u,d)` and `(C₁*mu₁,C₂*mu₂)` have constant Jacobians. At fixed `u` and `H`,
the signed difference `d′=x*sqrt(2H/λ)` therefore uses density proportional
to `1-x²`. The velocities are `u+M₂*d′/(M₁+M₂)` and `u-M₁*d′/(M₁+M₂)`.
Uniformly splitting the remaining energy and dividing by each `Cᵢ` gives
the two nonnegative moments. The exact-real source conserves each population's
number weight, total parallel momentum, and total kinetic energy at fixed
positions. Each stored radius uses that marker's own physical mass and charge.
The shared pair receipt measures the weighted kinetic and parallel momentum
rounding and the field work across the two source halves.

### Mirror-guide perpendicular energy exchange

The planar and full-vector mirror guides use each marker's local field
magnitude `Bᵢ=|B(Xᵢ)|` from the same geometry as the gyro-ring. During
either collision half, `Xᵢ` and `vparᵢ` are fixed. The mechanical momentum
vector `m*vparᵢ*b(Xᵢ)` and the spatial guiding-centre symplectic term of
each marker therefore stay fixed. So does its admitted `B*par` in the
full-vector model. These statements apply to the source half at frozen
positions. Parallel motion and the mirror force still act in the kinetic step.

To share perpendicular energy between populations, set
`pair_collision_populations=(i, j)` on a planar or full-vector mirror run.
The same cell matching applies. Each matched pair uses its actual local
field magnitudes and marker weights. The two markers may have different
masses and charges, which enter their own ring radii and symplectic factors.
An eligible pair shares perpendicular energy at fixed parallel velocities.

For positive marker weights `wᵢ`, write `Cᵢ=wᵢ*Bᵢ` and
`S=C₁*mu₁+C₂*mu₂`. A pair is eligible when `S` is positive. A uniform
fraction `s` gives `mu₁′=s*S/C₁` and `mu₂′=(1-s)*S/C₂`. At fixed
parallel velocities the factors `B*parᵢ` in the guiding-centre phase
measure are constant. Changing variables from `muᵢ` to `Cᵢ*muᵢ` adds
the constant Jacobian `1/(C₁*C₂)`, so the share is uniform on the line
of fixed total perpendicular energy. The exact-real update preserves
weighted pair kinetic energy and gives each marker an expected share `S/2`.
With equal weights the common factor cancels from the moment update and
the pair follows the original one-draw path. Both weighted same-population
pairs and interspecies pairs use each marker's own factor for unequal weights.

The diagnostic `last_pair_collision` records
the pair count in each half, exact signed represented kinetic and
parallel momentum rounding, and the change in the stored field quadratic
across both source halves. With a mirror, `parallel_rounding` is exactly
zero and `perpendicular_energy_transfer` sums the part of one marker's
weighted perpendicular energy loss balanced by its partner's gain. With
`Δᵢ=Cᵢ*(muᵢ′-muᵢ)` computed on the stored moments, that contribution is
`(|Δ₁|+|Δ₂|-|Δ₁+Δ₂|)/2`. The signed sum `Δ₁+Δ₂` is kinetic rounding.
Moving the finite-radius charge from the old rings to the new ones can
perform field work. The receipt keeps this field work separate from the
kinetic quantities.

The first half's moments feed every stage of the kinetic RK4 map. The
last half refreshes the completed field if a represented radius changes,
using the same deposition and field solver as the normal endpoint. Loss
of range or failure of the field solve leaves the accepted markers,
fields, clock, receipt and RNG unchanged. Stage fields, cell grouping,
trial velocities, collision moments, radii and trial RNG are scratch and may
have been written before rejection. A retry reloads the accepted particle
phase, moments, radii and live RNG, rebuilds the active cell groups, and
recomputes each staged field. A new initialization resets the receipt and
preserves the live RNG. A zero-step call consumes no random draws.

### Mirror-guide thermal relaxation

Add `pair_collision_law=:mirror_thermal` to a planar or full-vector mirror
run with a positive `pair_collision_rate` and an explicit Xoshiro. The law
relaxes parallel and perpendicular energy together. It accepts the
`:weighted` option or `pair_collision_populations=(i, j)`, but not both,
and it rejects a constant guide, the electromagnetic slab and pitch diffusion.
Cell grouping, Bernoulli selection, the two source halves, staging and
rollback are the same as for the other pair laws.

Positions stay frozen during each source half. With local magnitudes
`Bᵢ=|B(Xᵢ)|`, macro masses `Mᵢ=wᵢ*mᵢ` and perpendicular factors `Cᵢ=wᵢ*Bᵢ`,
the source conserves the scalar weighted parallel momentum
`P=M₁*v₁+M₂*v₂` and the kinetic energy `Σ(Mᵢ*vᵢ²/2+Cᵢ*muᵢ)`. These are the
`parallel_momentum` and `parallel+magnetic_moment` diagnostics. With
`u=P/(M₁+M₂)`, `λ=M₁*M₂/(M₁+M₂)` and `d=v₁-v₂`, the relative energy is
`H=λ*d²/2+C₁*mu₁+C₂*mu₂`. The update sets `d′=x*D` with `D` the
downward-rounded root of `2H/λ`, then `v₁′=u+M₂*d′/(M₁+M₂)` and
`v₂′=u-M₁*d′/(M₁+M₂)`. It splits the remaining energy uniformly and sets
`muᵢ′=shareᵢ/Cᵢ`. Equal weights use the same weighted row.

At frozen `Xᵢ` the velocity measure of marker `i` is
`(2π/mᵢ)*B*parᵢ dvparᵢ dmuᵢ`. In the planar mirror `b⋅curl(b)=0`, so
`B*parᵢ=Bᵢ` is constant. The shell density of `x` is then `1-x²`, exactly
the constant-guide weighted law, and the draw sequence is the same. In the
full-vector mirror, `B*parᵢ=Bᵢ+cᵢ*vᵢ` with `cᵢ=(mᵢ/qᵢ)*b⋅curl(b)` at `Xᵢ`.
Both factors are affine in `x` on the fixed-momentum line, and the shell
density is `(1-x²)*J(x)` with `J=B*par₁*B*par₂`. Omitting `J` would not
keep the guiding-centre Maxwellian stationary. Each rejection trial draws
`x` and its acceptance uniform, as in the flat law, then the split
fraction and a uniform `r`. A trial is accepted when both factors pass the
exact positive-`B*par` admission and `r*Jmax<J(x)`. `Jmax` is the product of
each factor's larger endpoint value on `[-1,1]`. Before sampling, the source
looks for an interval of `x` wider than `4*eps(T)` on which each torsion
change `cᵢ*vᵢ` exceeds `-min(Bᵢ, |B|ᵢ²/Bᵢ)`. Here `Bᵢ` is the represented
magnitude and `|B|ᵢ²` its exact square. If no such interval exists, the
source raises `ArgumentError` and the step rolls back. A narrow interval
makes the loop slow, but it still terminates. The stored velocities are
admitted again after rounding.

The vector mechanical momentum `Σ Mᵢ*vᵢ*b(Xᵢ)` is not conserved when the
two markers sit at different `z` in one cell, since their directions
differ. The receipt is the constant-guide `last_pair_collision` record. Its
`kinetic_rounding` and `parallel_rounding` are the exact signed represented
changes in kinetic energy and scalar parallel momentum. `field_energy_change`
is the work done when the local rings are redeposited. A half refreshes the
field when the local radius `sqrt(2*m*mu/(q²*Bᵢ))` of a moved moment
changes. Parallel velocity changes alone do not move a ring.

## Electromagnetic slab with kinetic electrons

Pass a finite positive `permeability` along with `permittivity` and an
exactly neutral signed collection. This selects paired local polarization
and full vacuum permittivity by default. It advances the reduced parallel
vector potential in a constant guide `B0`. Finite-Larmor averaging is
the default and uses fixed magnetic moments, with optional parallel exchange
on identical represented ring rows. The explicit zero-Larmor option admits
perpendicular pair exchange. Mirror geometry, pitch diffusion and
reference spectral polarization are outside the electromagnetic slab. Supply vacuum permeability and
permittivity in the same units as the rest of the model.

```julia
simulation = SlabGyrokineticPIC(g, [ions, electrons]; B0=1,
    permittivity=1, permeability=1, nring=16)
init!(simulation)
step!(simulation, [ions, electrons], 0.001)
Ap = simulation.electromagnetic.apar
budget = slab_gyrokinetic_diagnostics(simulation)
```

Let `G_p` be the average of the fixed TSC ring for gyrocentre `p`.
The field equations share these shape rows with the characteristic.
The TSC polynomials and their spatial derivatives are evaluated using
the exact coordinates of the represented ring points with periodic cell
lengths `L[d]/n[d]`. Charge is deposited from the ring adjoint
`Gᵀ(wq)/ΔV`; the existing paired electrostatic operator and global
potential gauge still apply. The field residual checks both the original
ring charge and its rounded nodal representation.

For the magnetic solve, let `P` remove the x–y plane mean at each z.
The magnetic energy uses `L⊥ = (D_xᵀD_x + D_yᵀD_y)/permeability`
with forward periodic perpendicular edge differences. The retained
parallel vector potential satisfies `A∥ = P A∥` in the equations.
The perpendicular magnetic perturbation is the compatible curl of
`A∥ e_z`. This model omits the plane-mean parallel current channel,
and reports the maximum absolute omitted plane mean in
`last_ampere.excluded_current`. Compressional magnetic perturbations
and displacement current are outside the reduced field model.

The mover advances `U = p∥/m`, and the mechanical parallel velocity is
`v∥ = U − (q/m) G(A∥)`. The model solves the shared current equation
at each stage and completed endpoint.

```text
L⊥ A∥ + P Gᵀ diag(w q²/m) G P A∥ / ΔV = P Gᵀ(w q U) / ΔV
F = ∇G(phi) − v∥ ∇G(A∥)
Xdot = (-F_y/B0, F_x/B0, v∥)
Udot = -(q/m) F_z
```

The first equation is the kinetic Ampère row `L⊥ A∥ = P Gᵀ(w q v∥)/ΔV`.
The positive skin term in the canonical form uses each marker's gather
and its exact transpose together. The perpendicular edge term is
strictly positive on every retained mode, including even-grid
checkerboards. The matrix-free normalized CG solve uses an independent
plane-mean gauge row. A fresh check applies the original kinetic current
equation and gauge to the candidate before it supplies particle rates.
The endpoint also checks the current deposited from represented
mechanical velocities. `ampere_atol` is an absolute current-density
tolerance and `field_rtol` gives the relative tolerance. The published
potential is a rounded array, so the plane mean has its own residual
bound. The mover uses the exact plane projection of that array.
[Parallel-canonical electromagnetic gyrokinetics](https://arxiv.org/abs/1905.01906)

Initialization accepts mechanical velocities. It solves the projected
Ampère row for the supplied current and builds the canonical
velocities, then checks the resulting current and reconstructed
velocities before publication. The initial mechanical-velocity change
cannot exceed `max(field_rtol,8eps(T))` times the maximum supplied
parallel speed. `GyrocentreSet.vpar` remains the represented mechanical
velocity after initialization, each step and restore. Ready particle
and field arrays are read-only between calls.

In exact spatial arithmetic the constrained Hamiltonian is the sum of
mechanical kinetic energy, fixed `mu*B0` energy, positive polarization
and vacuum electric energies, and `ΔV*A∥ᵀ L⊥ A∥/2`. The variation of
the last term against the shared kinetic current cancels the implicit
A-dependent variation of the mechanical kinetic energy. The remaining
derivatives are the gyrocentre force above and `m v∥`. The antisymmetric
constant-guide bracket gives zero continuous-time energy derivative.
[Gyrokinetic variational energy balance](https://arxiv.org/abs/1903.10812)

The numerical method materializes represented fields, rates and states
and uses explicit RK4. `energy.last_total_change` and
`energy.cumulative_total_change` give the signed represented energy
changes, and `last_ampere.current_pairing_defect` compares the magnetic
energy to half the current–potential pairing. These receipts leave
time-integration and field-admission errors visible.

### Zero-Larmor perpendicular pair exchange

Select `electromagnetic_gyroaverage=:zero_larmor` to use a drift-kinetic
approximation on the same constant-guide field equations. Every exact TSC
shape row and its gradient use the gyrocentre position. This choice applies
at initialization, every field stage and restart, including with zero pair
rate. The physical `mu*B0` energy remains in the Hamiltonian. The radius
and resolved `kperp*rho` diagnostics still use the physical moments and
indicate the relevant long-wavelength regime.

```julia
simulation = SlabGyrokineticPIC(g, [ions, electrons]; B0=1,
    permittivity=1, permeability=1, electromagnetic_gyroaverage=:zero_larmor,
    pair_collision_rate=0.25, pair_collision_weighting=:weighted,
    collision_rng=Xoshiro(38))
```

The source uses the same cell grouping and two independent half-step draws
as the electrostatic pairs. Each accepted pair keeps its two gyrocentre
positions and canonical parallel momenta fixed. For `S = B0*(w₁*mu₁ + w₂*mu₂)`,
a uniform share of S becomes the first marker's weighted perpendicular
energy and the complementary share goes to the second marker. The
conditional measure in the two moments has a constant Jacobian, so the
ideal share exchange is reciprocal for unequal positive weights. Two zero
moments skip relaxation. The default same-population policy uses equal
positive weights. The `:weighted` option allows unequal weights, and
`pair_collision_populations=(i, j)` selects two populations with their
own masses, charges and weights.

At fixed positions the zero-Larmor shape rows and skin rows have no
dependence on the moments. The pair leaves charge, canonical and mechanical
parallel momentum, the original projected Ampère current and both field
energies unchanged. The local Hamiltonian change is the signed stored
perpendicular-energy rounding defect. It appears in
`last_pair_collision.kinetic_rounding` and in the represented total-energy
change. `last_mover_energy_change` subtracts it from the macro energy
change.

### Finite-Larmor parallel exchange on equal ring rows

With electromagnetic finite-Larmor averaging, select
`pair_collision_law=:fixed_ring_parallel`, a positive
`pair_collision_rate` and an explicit `collision_rng::Xoshiro`.
The default `:equal` policy requires equal positive macro weights within
each population's pairing pool. The opt-in `:weighted` policy also admits
unequal positive weights as described below. Only markers with positive
weight and magnetic moment participate. A pair shares an identical exact sparse ring gather and
adjoint row. The comparison uses the full node and weight inventory
after periodic folding. Each marker retains its position and moment.

After the RK4 mover, group and shuffle eligible markers within each
population by their equal rows and pair neighbors in the shuffled order.
An equal-weight pair with identical positions and moments would only
relabel markers and is skipped. An unequal-weight pair can change the
weighted velocity distribution even at the same position and moment.
An equal-weight selected pair swaps its two stored
canonical parallel velocities. Over duration `h` with proposal rate `ν`,
the Bernoulli probability is `(1-exp(-2νh))/2`. This is the probability
of an odd number of Poisson exchanges, because two admitted exchanges
restore the opening state. The shuffle and Bernoulli draws are independent
of parallel velocity.
`last_pair_collision.relaxed_pairs` records zero opening exchanges and
the number of actual endpoint exchanges.

The two markers have the same charge-to-mass ratio, weight and
`G(A∥)`. Swapping their canonical velocities exchanges their exact and
stored mechanical velocities without changing their current, weighted
momentum or parallel energy. The charge, perpendicular energy, Ampère
operator, projected and excluded current, and both field energies
stay fixed during the source. The canonical endpoint still passes the
original rounded-field and represented-current gates.

Distinct gyrocentres can coincide in the represented quadrature. For a
unit square transverse periodic box with `nring=4`, `B0=q=m=1` and
`mu=1/8`, the radius is `1/2`. At the same z, centres
`(1/8,1/8)` and `(5/8,5/8)` each sample periodic points
`(5/8,1/8)` and `(1/8,5/8)` twice. They have the same row but their
parallel velocities belong to different spatial positions.

For unequal weights in one population, add `pair_collision_weighting=:weighted`
to the fixed-ring configuration. With canonical parallel velocities `Uₐ`
and `Uᵦ`, the source reflects both about their weighted mean
`Ū = (wₐ Uₐ + wᵦ Uᵦ)/(wₐ+wᵦ)`, giving `U′ = 2Ū − U`. The weights
are proportional to the markers' macro masses because both markers
belong to the same population. The reflection preserves the weighted mean,
reverses the relative velocity and has unit absolute Jacobian. This is a
parallel elastic exchange of weighted markers on the fixed rings.

The source uses the vector potential solved from the pre-exchange canonical
velocities at the RK4 endpoint. Exact equal ring rows give both markers
the same mechanical offset `(q/m) G(A∥)`. Their reflected canonical velocities
must store exactly and reverse to the original bits. With the common offset,
the exact mechanical velocities have the same reflected form and preserve
weighted momentum and parallel kinetic energy. The source also requires the
rounded mechanical velocities to preserve the original weighted momentum.
Consequently the canonical current and both original kinetic Ampère rows
are unchanged, including their excluded current. Both fields and their
energies stay fixed, along with marker positions and magnetic moments. The signed difference of the
two stored weighted parallel kinetic energies is
`last_pair_collision.kinetic_rounding`. The energy report subtracts this
defect in `last_mover_energy_change`.

A failed represented check leaves that pair unchanged and consumes its
already scheduled draw. The phase-dependent rejection can lower the
realized collision rate below the proposal law. In the weighted policy,
`last_pair_collision.sampled_pairs` counts successful Bernoulli draws
on eligible pairs. `representation_rejected_pairs` counts the subset
declined by represented admission. Selected pairs with identical
velocities leave the phase unchanged without a represented rejection.
Weights, moments and marker identities remain fixed.

For unequal ring rows, let `M = diag(w*m)`, let `D` apply the
charge-to-mass-scaled ring gather from the projected field space, and let
`b(U) = Dᵀ M U / ΔV`. In exact arithmetic,
`K = L⊥ + DᵀMD/ΔV` and `A(U)=K⁻¹ b(U)`. For a pair direction with
entries `1/M₁` and `-1/M₂`, the exact reduced Hamiltonian along
`U+t*d` is quadratic. Its linear coefficient is `v₁-v₂` and its
second derivative is `dᵀMd - ΔV*b(d)ᵀK⁻¹b(d)`. The curvature is
strictly positive because the jointly minimized kinetic and magnetic
quadratics are positive on nonzero pair directions and retained field
modes. The second root is the exact-real involution.

The production CG rounds its normalized right-hand side, operator
applications and retained potential. The published Hamiltonian also
uses rounded mechanical velocities. Thus the exact-real quadratic
cannot serve as a conservation check for unequal rounded ring rows.
A general implementation needs a separate affine predictor, signed
canonical, field and mechanical storage defects under a fresh production
solve, and a reverse-bit admission check to recover a reversible stored
map. That nonzero-response law and changes to finite-Larmor moments
remain open.

## Diagnostics and restart

Diagnostics report exact number/charge inventories, parallel momentum,
parallel kinetic energy, mu*B energy, equilibrium polarization energy,
quadratic electron-response free energy and their complete total. The field
terms use the full-k spectral quadratic with its FFT normalization or the
exact represented local tensor quadratic. Kinetic electrons include the
vacuum electric term and both species' kinetic contributions. A signed
source-pairing defect exposes numerical disagreement.
Saturated scalar outputs carry range flags. No empirical marker-log-weight
entropy estimator or exact finite-step energy/momentum theorem is claimed.

Checkpoint schema 1 `:slab_gyrokinetic_fullf` saves every population leaf, phi,
rho_gc, synchronous clock, preceding interval, scalar field receipt, actual
quadrature table and exact fixed configuration policies. A destination must
match species order/count/q/m/mu/weights, geometry, precision and field controls.
Original incoming aliases are checked before whole-snapshot detachment and
revalidation. Incoming density is privately re-deposited and saved potential
passes the same fresh field/gauge/electron gates. These validation computations
have a cost; the saved fields still restore verbatim, without initialization,
a replacement solve or recentering. Stale destination positions/velocities,
fields and clock can be replaced. Full fixed-length physical publication occurs
only after all validation and preparation.

An active pitch source in the uniform slab with reference polarization uses
schema 2 with the same completed marker and field phase. It adds fixed pitch law
and rate tags, advanced Xoshiro state and the last collision receipt. Active
restore requires the same Julia version, word size, architecture and kernel as
the saved RNG stream. Incoming mu can differ from the destination's initial mu.
Restore privately rebuilds radii from the saved moments before validating the
saved density and field. A checkpoint must match the requested source family
and configuration.

The collisionless planar mirror with reference polarization uses schema 3
with the same synchronous physical leaves.
The configuration retains the magnetic amplitude and geometry, Hamiltonian
characteristic, ring derivative, and reference polarization policies. Incoming
coordinates and moments reconstruct the local rings during density and field
validation. Restore requires the matching mirror configuration and moment
inventory and retains the saved fields verbatim. The ring cache is derived
scratch.

Collisionless local perpendicular polarization uses schema 4, with matching
geometry, discrete tensor and solver policies. Coefficient and CG scratch are
rebuilt from the configuration and grid. Incoming density is redeposited and
the saved potential is checked against the same original tensor residual,
gauge, and electron response before restore.

Pitch diffusion with a planar mirror or local perpendicular polarization
uses schema 5. It records the matching geometry and field policy, uses the
local-B collision tag for the mirror, and saves the advanced Xoshiro stream
and source receipt. Restore reconstructs physical rings from incoming X and
mu before checking density and the saved potential.

The kinetic electron policy uses schema 6 with the signed charge inventory,
vacuum permittivity and the selected vacuum operator. Fields, signed marker
phase and any active pitch RNG and work persist under the same physical
validation. The original adiabatic policies retain schemas 1–5.

Full-vector geometry uses schema 7 for either electron policy. It binds
both mirror amplitudes, the full-vector characteristic and ring policies,
and the active field or pitch configuration. Restore validates the
synchronized particles, positive parallel factor, and recomputed source
before publication. With pitch active it also restores the existing RNG
and collision receipt.

The electromagnetic slab uses schema 8. It binds the permeability,
Ampère tolerance, shape, gauge and canonical integrator policy and
records A∥, the canonical parallel velocities and the Ampère and total
energy receipts. Restore redeposits charge, reconstructs mechanical
velocities from the detached canonical phase and applies the original
projected Ampère row to the incoming A∥. The completed endpoint energy
is recomputed before the incoming phase publishes. The explicit zero-Larmor
collisionless model uses schema 15. Its paired version uses schema 16 with
the same field validation plus the source law, rate, weighting and optional
ordered population selection. An advanced pair checkpoint retains the original
opening positions, magnetic moments and Xoshiro state. The loader reconstructs
both sources from the saved opening and endpoint positions, then verifies the
represented moments, source work and closing Xoshiro bits. It also validates
the latest field and magnetic Hamiltonian against the post-source phase.
Schema 17 saves the equal-ring parallel policy, rate, pre-exchange
canonical velocities and Xoshiro state. Restore rebuilds the endpoint
ring rows, repeats pairing and exchange with those original operands,
checks the resulting canonical velocities and RNG, and validates the
stored mechanical, Ampère and Hamiltonian phase. Schema 18 binds the
weighted policy and additionally checks the recomputed opening potential,
sampled and rejected counts, and signed kinetic rounding. Both schemas
require the exact fixed weights and magnetic moments to match the
destination. Raw and archive restore replay before publishing any
of the incoming phase.

Hosted qualification should exercise the distinct-centre construction,
exact charge, current and Hamiltonian equality for equal weights, and
a weighted reflection of canonical velocities `(0,3)` to `(4,1)`
for weights `(1,2)` and zero common offset. With those weights, `(0,1)`
gives nonbinary canonical targets. With `(0,3)` and a Float64 mechanical
offset of `2⁻⁵²`, canonical storage is exact and the rounded mechanical
momentum check rejects. Check reverse-bit admission, kinetic rounding and
current at nonzero offsets, RNG rollback after a rejected solve, and raw
and archive replay from the original canonical rows. Unequal ring rows should retain ordinary finite-Larmor
field evolution.

Equal-weight constant-guide pair relaxation uses schema 9. The payload
binds the pair law and rate, the electron response and the polarization
discretization. It retains the advanced Xoshiro and the represented
collision receipt. Restore validates the pair count and receipt, rebuilds
the radii from the saved moments and checks the detached charge and field
against the same endpoint equations before publishing.

Equal-weight planar and full-vector mirror pair exchange uses schema 10 with
the frozen parallel source policy, mirror geometry, advanced Xoshiro, and
perpendicular transfer receipt. Restore checks that the stored parallel
rounding is zero, rebuilds the local mirror rings, and validates the accepted
phase against the same field equations.

Weighted constant-guide pair relaxation uses schema 11. Restore requires
the weighted policy, matching fixed per-marker weights and the original
Julia runtime and platform. It uses the same detached stream, receipt,
ring reconstruction and field validation as the equal-weight restart.

Constant-guide interspecies relaxation uses schema 12, which binds the ordered
population indices and the interspecies law. The raw and archive loaders require the same
ordered selection, fixed masses, charges and per-marker weights. The pair
receipt bounds each half's count by the smaller positive-weight inventory.
The detached stream and completed fields use the same validation and replay
path as the other pair policies.

Weighted mirror pair exchange uses schema 13. It binds the weighted mirror
law, the planar or full-vector geometry and the exact stored marker weights.
The raw and archive loaders apply the same detached stream, local-ring and
field validation as schema 10, including exactly zero parallel rounding.

Interspecies mirror pair exchange uses schema 14. The payload binds the
fixed-parallel interspecies law, ordered pair selection, mirror geometry and
exact stored marker weights. Restore checks that both source counts fit the
smaller eligible population. The detached stream, mirror receipt and local
ring and field checks apply to both raw checkpoints and archives.

Mirror thermal relaxation uses schema 19 for every population selection and
both mirror geometries. Its `pair_policy` is
`:cell_local_planar_mirror_local_B_microcanonical_relative_parallel` or
`:cell_local_full_vector_mirror_parallel_Bstar_jacobian_microcanonical_relative_parallel`.
`pair_weighting` is `:weighted` for interspecies or weighted pairs and
`:equal` otherwise. The payload keys, the detached stream and the local-ring
and field validation are the same as for schemas 9 to 14. The receipt is
validated like the constant-guide schemas 9, 11 and 12: bounded pair counts
and a finite exact ledger. Thermal pairs move `vpar`, so the receipt may carry
nonzero parallel rounding and has no perpendicular transfer field; the
zero-parallel-rounding check of schemas 10, 13 and 14 does not apply.
Schemas 1 to 18 are unchanged.

`archive_run` uses the same physical payload and shared checksum container.
Its required rng_seed argument is provenance metadata. The stochastic payload
preserves the active stream. `load_archive!(simulation, species, "run.bin")`
verifies the shared run-container schema and checksum before applying the same
physical restore as `load_checkpoint!`. Omitting species selects the bound owners.
`load_archive(path)` remains a read-only data/provenance reader. A malformed
container or rejected destination leaves the public physical phase unchanged.

## Acceptance status

Pair relaxation awaits Julia qualification on the minimum and latest
supported runtimes. Check the `H/5` parallel energy share, uneven cell
occupancy, exact represented work and momentum receipts, finite-radius
field refresh, rejected-step rollback and raw/archive continuation.
For weighted pairs, check both weight orderings, large weight ratios,
the equal-weight limit and rejection of mismatched policy or fixed weights.
For interspecies pairs, also check unequal physical masses, disjoint and
uneven cell occupancy, either selected population ordering, and rejection of
an incompatible schema or ordered pair selection.
For mirrors, also check perpendicular sharing at unequal local magnitudes,
exactly unchanged source-half parallel momenta and `B*par`, separate
transfer and rounding receipts, and refresh using the actual local radii.
Weighted mirror qualification also covers unequal weights and round-trip
replay of schema 13. For schema 14, run a distinct interspecies replay with
unequal masses and weights. Check the ordered pair and policy rejection,
the zero-perpendicular-energy case with distinct parallel velocities, and
rejected-step retry after a failed field refresh. Mirror thermal pairs
(schema 19) await hosted runs of
`test_slab_gyrokinetic_mirror_thermal_pairs.jl`. For zero-Larmor electromagnetic pairs, compare
charge, current and canonical phase against the zero-rate model, verify exact
perpendicular storage and zero source field work with unequal weights,
exercise both population selection policies, and check late Ampère rejection
and RNG replay through raw and archive continuation.

The electromagnetic slab awaits actual Julia qualification on minimum
and latest supported runtimes. The physics cases include a manufactured
oblique current, plane-mean-only current, strong signed cancellation,
a finite-Larmor-radius Alfvén wave and energy refinement. Also check
initial conversion, rollback on a rejected field, raw and archive
continuation and complete-step resource cost. Mirror, pitch, broader
electromagnetic geometry and additional field components remain open.

Full-vector geometry still needs independent constant-magnitude helix and
unequal-amplitude bounce references, finite-radius frame derivative checks,
full local tensor and work controls, torsion-domain rejection with pitch
RNG rollback, and schema-7 restart and whole-step cost measurements.

Source review of the kinetic policy covered the pure parallel symbol, local
vacuum quadratic, signed characteristics, field and charge receipts,
atomic operation admission and schema 6. Runtime checks need analytic
parallel/oblique kinetic dispersion, both polarizations and precisions,
signed cancellation, mirror and pitch continuation, rejection and complete
call resource measurements on supported Julia runtimes.

`test_slab_gyrokinetic.jl` covers boundary wrapping, the zonal full-k
polarization solve against an analytic amplitude, gather consistency, the
zero/nonpositive-dt guards, the parallel free-stream characteristic, uniform
equilibrium deposition, checkpoint and archive round-trips and the diagnostic
inventory on Float32/Float64.

`test_slab_gyrokinetic_oracles.jl` adds physics oracles on Julia 1.12.7 and
1.13.3, Float32 and Float64: an independently coded ring-TSC deposit (three
markers including finite and zero `mu`) matching `rho_gc` cell by cell and the
stored radii matching `sqrt(2 m mu/(q^2 B0))`; an independent FFTW solve of
`chi*(-Delta_perp)phi + alpha*P(phi) = rho` agreeing with `st.phi`, the stored
symbol table `st._lambda` and a recomputed modal residual inside the receipt
tolerance; per-marker E×B drift `-psi_y/B0` and parallel `vpar` transport on a
y-structured sheared configuration, where uniform x/z lattices keep `rho`
invariant so one RK4 step is an exact translation checked marker by marker;
and independent quadratic-form recomputation of the polarization, electron
free-energy, pairing-defect, parallel and magnetic-moment reservoirs. Guard
coverage includes weight/mu invariant mutation rejections with serialized
state intact and constructor domain failures (negative `mu`, `B0 <= 0`,
`Te <= 0`, `nring < 3`).

Still open for 006B acceptance: genuinely nonuniform-time (RK truncation)
order measurement, an analytic linear-mode dispersion oracle, independent
mirror/bounce and local-field-ring oracles, delta-f/weight-evolution
variants, field-solve failure rollback through a stage failure rather than the
boundary guards, independent-code (e.g. GX-class) comparison, marker/ring/field
resource budgets and MPI/device coverage. Runtime continuation, accuracy/
refinement, package/JET, latest Julia and cost acceptance require
exact-revision remote evidence.

Local perpendicular polarization needs independent assembled-operator
symmetry, nullspace, variable-coefficient refinement, energy, and schema-4
continuation controls.

The active pitch tests check the first two Legendre factors, kinetic
rounding and a charged run with a changed ring, an injected field failure
after trial draws, a valid retry and raw/archive continuation into a
different initial mu and RNG. Remote execution, coupled weak-order
refinement, full physical collision models and measured resources remain
open. The combined source needs independent fixed-position kinetic rounding
and field-work controls at distinct mirror strengths, stage-moment and failure
rollback controls, and schema-5 raw/archive continuation for both field policies.
