# Full-f slab gyrokinetics

`SlabGyrokineticPIC` evolves full-f gyrocentre populations and a
self-consistent potential in a 3D periodic Cartesian box. It is serial CPU only.
Options add static mirror guide fields, local perpendicular and Maxwellian
finite-Larmor-radius polarization, kinetic electrons, a reduced
electromagnetic slab with parallel vector potential, pitch-angle scattering,
gyrocentre pair collisions and a number-preserving full-f weight bath. Toroidal geometry, nonlinear polarization, AMR, MPI and device execution
are not supported.

`GyrocentreSet{T}(N; q, m)` holds fields `X` (three vectors), `vpar`, `mu`
(physical magnetic moment), `weight` (physical number), `id`, `tag`, and a fixed
nonzero charge `q` and positive mass `m`. `T` is Float32 or Float64. The
`FourierGrid{3,T}` needs at least three nodes per axis; odd and even sizes both
work. Populations may be empty or contain zero-weight tracers, but the
collection must carry positive full-f number.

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

This illustrates the API only. Choose the timestep and marker sampling from
convergence studies; there is no gyrokinetic timestep certificate.

Common keywords: `B0` (required, positive), `Te` (adiabatic electrons), `e`
(elementary charge, default 1), `nring` (ring points, at least 3), `field_rtol`,
`field_atol`. Option keywords are described in the sections below.

## Physical model and units

Equations use coherent SI form; there is no implicit Gaussian c, vacuum
permittivity or hybrid mu0 normalization. Supply `Te` in energy units and a
consistent `e`. For normalized inputs the reference scales must satisfy
`v*=L*/t*`, `B*=m*/(q*t*)`, `phi*=m*L*²/(q*t*²)` and `mu*=m*L*²/(t*²*B*)`.

Stored `mu = m*vperp²/(2B(X))`, so the Larmor radius is
`rho² = 2*m*mu/(q²*B(X))`. Zero `mu` gives a zero radius with the same ring
count.

Weights already include the initial phase-space quadrature. With
`W_s = sum(weight_s)`, `V = prod(L)` and `n0_s = W_s/V`, the default modified
adiabatic electron model uses

```
rho0  = sum(q_s*W_s)/V,     ne0 = rho0/e      (exact neutralizing background)
chi   = sum(m_s*n0_s)/B0²,  alpha = e²*ne0/Te
ne    = ne0 + (alpha/e)*P(phi)
```

where `P` subtracts the y–z plane average at each x (no response to zonal
modes). Electron density must stay positive at every stage; there is no floor.
Adiabatic mode requires positive total represented gyrocentre charge.
Positive and negative ion populations can coexist. When a gyrocentre
population has negative charge, each nodal sum retains its signed charge and
TSC factors exactly before rounding to grid precision. This is a linear
modified adiabatic approximation. The reported `k_perp*rho` coverage does not certify
the small-fluctuation, long-wavelength ordering. The model follows
[Lanti et al., ORB5, sections 2.2, 2.3.1 and 2.3.3](https://arxiv.org/pdf/1905.01906v1);
the magnetic-moment convention is
[Fitzpatrick, guiding-centre motion](https://farside.ph.utexas.edu/teaching/plasma/Plasmahtml/node18.html).

## Coupling, field equation and time phase

Fixed-radius gyro-rings deposit gyroaveraged charge with TSC and interpolate
the same potential. The force differentiates that interpolated basis; it is
not a TSC gather of a separately differentiated spectral field.

With reference polarization and adiabatic electrons the field equation is

```
chi*(-Delta_perp) phi + alpha*P(phi) = Pi0(rho_gc)
```

with zero potential DC. The symbol uses full perpendicular Fourier k,
including even-grid Nyquist, so only DC is null. Non-DC symbols must be finite
positive normal values. Each fresh potential is checked against the source: the
maximum modal residual must be within `field_atol + field_rtol*source_norm`.
Source DC mean, deposition defect and gauge residual are reported.

Characteristics (uniform guide):

```
Xdot    = (-psi_y/B0, psi_x/B0, vpar)
vpardot = -(q/m)*psi_z
```

Each step is classical RK4. All four stages re-deposit and solve the field; a
fifth endpoint refresh synchronizes `phi`/`rho_gc` with the final positions.
`dt = 0` is a validated no-op; a nonzero `dt` that rounds to zero rejects. A
rejected stage leaves public arrays, clock and the previous report unchanged.
Nearest rounding and gradual underflow are required. Call `init!` after editing
positions, velocities or fields. One call at a time per simulation.

The model keeps a private copy of the synchronized motion, charge
density, potential, clock and field report. For electromagnetic runs it
also retains the parallel vector potential, canonical velocities and
Ampère and energy reports. This takes storage proportional to the marker
and node counts. Steps, diagnostics and saves reject changes to these
values. Reinitialization solves the fields again and resets the clock.

## Static planar mirror geometry

`mirror_amplitude=a` (finite, nonnegative; zero gives the uniform slab) imposes

```
u(z) = a*sin(2π z/Lz),   W = sqrt(1+u²)
B = B0*(u, 0, 1),        |B| = B0*W,   b = (u, 0, 1)/W
```

which is divergence free with `b⋅curl(b) = 0`. With gyroaveraged potential
`psi`, `A = mu*grad|B| + q*grad(psi)` and `B* = B + (m*vpar/q)*curl(b)`:

```
Xdot    = (vpar*B* + b × A/q)/|B|
vpardot = -(B* ⋅ A)/(m*|B|)
```

The phase-space measure `2π*|B|/m d³X dvpar dmu` is preserved, and
`A⋅Xdot + m*vpar*vpardot = 0`. Each stage uses the local ring radius and the
frame `e1 = (1,0,-u)/W`, `e2 = (0,1,0)`; the gather differentiates the ring
with respect to its centre z, including `rho' = -rho*|B|'/(2|B|)`. The ring model
assumes the gyroradius is small compared with geometry scales. With constant
potential, `m*vpar²/2 + mu*|B|` is conserved and particles bounce where
`mu*|B(z)| = E`. Parallel momentum is a diagnostic only, since the mirror breaks
translation symmetry. By default, polarization uses the reference `B0` operator;
see local perpendicular polarization below.

### Full-vector periodic guide field

Add `mirror_y_amplitude` to prescribe both transverse components:

```julia
simulation = SlabGyrokineticPIC(g, species; B0=1, Te=1,
    mirror_amplitude=0.4, mirror_y_amplitude=0.25,
    polarization=:local_perpendicular)
```

With `u = aₓ sin(kz)`, `v = aᵧ cos(kz)`, `k = 2π/Lz`, `B = B0*(u, v, 1)` and
`W² = 1+u²+v²`:

```
curl(b) = (-b_y', b_x', 0),   b⋅curl(b) = (v*u' - u*v')/W²
B*      = B + (m*vpar/q)*curl(b)
B*par   = |B| + (m*vpar/q)*b⋅curl(b)
Xdot    = (vpar*B* + b × A/q)/B*par
vpardot = -(B*⋅A)/(m*B*par)
```

Equal amplitudes with the same mode and phase give constant `|B|` with a
rotating direction. `B*par` must be strictly positive at every evaluated
stage, endpoint and pitch event. A violation
rejects the step. `minimum_parallel_Bstar` reports the smallest stored value.
Continuous paths between stages are not checked. The ring frame is
`e₁ = (1,0,-u)/sqrt(1+u²)`, `e₂ = b × e₁`.

### Longitudinal modes and phase offsets

`mirror_modes=(nₓ,nᵧ)` sets independent positive integer modes. Each
component can also take a phase in turns through `mirror_phase_turns=(fₓ,fᵧ)`.
The default modes are `(1,1)` with zero phase. The phase is reduced modulo
one turn, and each component's settings apply when its amplitude is nonzero.

```julia
simulation = SlabGyrokineticPIC(g, species; B0=1, Te=1,
    mirror_amplitude=0.4, mirror_y_amplitude=0.25,
    mirror_modes=(2,3), mirror_phase_turns=(1//8,0),
    polarization=:local_perpendicular)
```

The guide uses `u = aₓ sin(θₓ)`, `v = aᵧ cos(θᵧ)` with
`θᵢ = 2π(nᵢ z/Lz + fᵢ)`. The periodic reduction applies to both the
values and the derivatives `u' = (2πnₓ/Lz)aₓ cos(θₓ)` and
`v' = -(2πnᵧ/Lz)aᵧ sin(θᵧ)`. Mirror drift, ring derivatives,
local polarization and collision sampling use the same profile.
Nondefault settings appear in the diagnostics and checkpoint configuration.
Their convergence depends on resolving the shortest guide wavelength
and its mirror motion.

### Transversely sheared guide

For exactly neutral kinetic species, supply `permittivity>0`,
`polarization=:local_perpendicular`, a positive `mirror_y_amplitude`, and
`mirror_x_shear=(mode=n, phase_turns=f)`. The transverse harmonic uses a
positive integer mode and reduces its phase modulo one turn.

```julia
simulation = SlabGyrokineticPIC(g, species; B0=1, permittivity=1,
    mirror_amplitude=0.4, mirror_y_amplitude=0.25,
    mirror_modes=(2, 3), mirror_x_shear=(mode=1, phase_turns=1//8),
    polarization=:local_perpendicular)
```

The static guide is `B = B0*(u(z), v(z)*s(x), 1)`, where `u,v` use the
longitudinal harmonics above and `s(x) = sin(2π*(n*x/Lx+f))`.
Its divergence is identically zero. Write `w = v(z)*s(x)` and
`W² = 1 + u² + w²`. The guiding-centre drift uses the analytic gradient of
`|B|` and curl of `b` in both varying coordinates, with
`b⋅curl(b) = (w*∂z(u) - u*∂z(w) + ∂x(w))/W²`. The positive `B*par` gate
uses this torsion, including its signed transverse term. Guide evaluation is
periodic at the x and z seams.

Each ring uses its local radius and two perpendicular frame vectors. Gather
differentiates the same radius and frame in x and z that deposition evaluates
on its ring. The characteristic uses
`A = q*grad(gyroaverage(phi)) + mu*grad(|B|)` in both position and parallel
velocity, giving `A⋅dX/dt + m*vpar*dvpar/dt = 0` for the unrounded rates.
Diagnostics use the local `mu*|B(x,z)|` reservoir and the same discrete
field energy as the solve. The finite RK4 energy error depends on resolution,
including resolution of the x and z guide harmonics.

This option is collisionless. Adiabatic electrons, the homogeneous and
Maxwellian FLR polarization options, and electromagnetic perturbations are
separate model configurations.

### Local perpendicular polarization

`polarization=:local_perpendicular` replaces the reference Fourier operator by
a real-space operator that follows the local field:

```
A(z) = chi/W² * (I - b bᵀ)
L    = (D₊ᵀ A D₊ + D₋ᵀ A D₋)/2 + alpha*P_yz
```

`D₊`/`D₋` are periodic forward/backward differences. `L` is symmetric positive
semidefinite with only the constant null mode. On zero-mean fields it is bounded
below by `min(lambda_x/2, alpha/(1+2*Lambda/lambda_x))`, with
`lambda_x = 16*min_z(A_xx)/(nx*dx)²` and `Lambda = 4*chi*sum_d(1/dx_d²)`; this
sets the gauge scale. For the transverse shear, the same paired stencil uses
`A(x,z)` at each distinct node in the x–z plane. Its kinetic field operator
adds the periodic vacuum Laplacian and uses the zero-mean lower bound
`16*min_d(permittivity/(n_d*dx_d)^2)`. Each stage solves
`L phi = rho_gc - mean(rho_gc)` by a normalized CG (at most twice the node count), then checks a fresh residual from
the original rows against `field_atol + field_rtol*source_norm`. The default
`polarization=:reference` keeps the full-k Fourier operator.

### Maxwellian finite-Larmor-radius polarization

In a uniform electrostatic slab, use `polarization=:maxwellian_flr` and
`polarization_temperatures` in population order. Each temperature is a
positive reference energy in the same units as `Te`.

```julia
simulation = SlabGyrokineticPIC(g, [population]; B0=1, Te=1,
    polarization=:maxwellian_flr, polarization_temperatures=(0.4,))
```

This option replaces `chi*k_perp²` in the Fourier field equation by

```
P_FLR(k_perp) = sum_s[(q_s²*n0_s/T_s)*(1 - Γ₀(b_s))]
b_s          = k_perp²*m_s*T_s/(q_s²*B0²)
Γ₀(b)        = exp(-b)*I₀(b)
```

Here `n0_s` is the population's fixed represented number divided by the box
volume. `I₀` is the modified Bessel function of order zero. The small-`b`
limit recovers the homogeneous long-wavelength coefficient. The fixed
Maxwellian susceptibility is independent of the evolving marker moments. See
[the gyrokinetic quasineutrality operator, Eq. 2.12](https://www.cambridge.org/core/journals/journal-of-plasma-physics/article/energetic-bounds-on-gyrokinetic-instabilities-part-1-fundamentals/B8C335991FAC854BD7B76D2B225B4755).

The Bessel complement uses a small-argument series, a scaled positive
series, and a large-argument expansion, with Float64 arithmetic. The
perpendicular coefficients are evaluated on the nonnegative quadrant.
The cached values are reused for opposite signs and across parallel modes
in the solve, the fresh residual and the quadratic polarization energy. The modified adiabatic response or the kinetic-electron vacuum term
still supplies the purely parallel modes. The potential DC stays zero. Diagnostics and checkpoints record the
reference temperatures.
Kinetic-electron configurations include the electron population in the sum.

## Kinetic electrons with finite vacuum permittivity

Pass a positive `permittivity` and omit `Te` to evolve electrons as gyrocentres.
Give electron markers their mass and negative charge. The total represented
charge `sum_s(q_s*sum(w_s))` must be exactly zero, with positive total mass.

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

With reference polarization the field equation is

```
(chi*(-Delta_perp) + permittivity*(-Delta)) phi = Pi0(rho_gc)
```

([Jenkins and Lee, section II.A](https://bp-pub.pppl.gov/pub_report/2006/PPPL-4185.pdf#page=7)).
The symbol uses full wavenumbers, so purely parallel modes are retained. With
local perpendicular polarization the vacuum term uses periodic differences on
all three axes. Both work with planar and full-vector mirrors and with pitch
diffusion. The vacuum energy is reported as `energy.vacuum_electric`. Small
permittivity makes parallel modes stiff for explicit RK4. A constrained
quasineutral kinetic limit is not implemented.

## Evolving full-f weights

`weight_bath` enables homogeneous Maxwellian relaxation on the current
gyrocentre support. It requires exactly neutral kinetic species with positive
`permittivity`, a constant guide, `polarization=:local_perpendicular`, and
collisionless electrostatic evolution.

Supply one tuple or vector entry per population. Use `nothing` for a passive
row and a named tuple `(rate, temperature, drift, quantum, phase_volumes)` for
an active one. The rate is in inverse time, temperature is an energy, and
drift is a parallel velocity. The positive `phase_volumes` are quadrature
measures in gyrocentre phase space tied to the original marker ID and row
order. A common factor in these volumes cancels in the normalization.

```julia
bath = (
    (rate=0.2, temperature=0.1, drift=0.0, quantum=2.0^-20,
     phase_volumes=ones(length(ions.weight))),
    nothing,
)
simulation = SlabGyrokineticPIC(g, [ions, electrons]; B0=1,
    permittivity=1, polarization=:local_perpendicular, weight_bath=bath)
```

At the end of the existing RK4 mover, hold the represented coordinates and
velocities fixed. With species number `N`, quadrature volumes `Ωᵢ`, and
reference drift `u`, define

```
Eᵢ = m*(vparᵢ-u)^2/2 + muᵢ*B0
pᵢ = Ωᵢ*exp(-Eᵢ/temperature) / Σⱼ Ωⱼ*exp(-Eⱼ/temperature)
dwᵢ/dt = rate*(N*pᵢ - wᵢ)
```

The exact frozen-support law over interval `h` blends the previous weights
and `N*p` with relaxation fraction `-expm1(-rate*h)`. The source evaluates
the represented thermal factors after subtracting the smallest `Eᵢ`.
For shifted energies above 512 temperatures, eight equal exponential
factors are multiplied as rationals before applying the phase volume.
Terms beyond 4096 temperatures are treated as zero. For Float64 their
total contribution is below `2^-3600` quanta even at the largest possible
phase-volume ratio, row count and number of quanta. The prefix rule applies
to these represented scores.
It then rounds each successive cumulative weight to the nearest integer
quantum. Differences of these nondecreasing cumulative counts are
nonnegative and differ from their unquantized slot by at most one quantum.
The final cumulative count is exactly the opening number. Active opening
weights must be multiples of the represented power-of-two quantum, with a
total quantum count up to `2^precision(T)` and finite total weight in grid
precision. A quantum too coarse for the desired interval can leave small
relaxation changes unresolved.

After relaxation, an actual weight change triggers signed ring redeposition
and another potential solve. The accepted state keeps the new weights,
density and potential together. The diagnostics report the latest and
cumulative signed changes of parallel kinetic energy, perpendicular kinetic
energy, field energy and parallel momentum due to the bath. The field
change uses the same polarization and vacuum quadratics as the ordinary
diagnostics. Each species keeps its exact represented number and charge.
This full-f model redistributes number among fixed markers. A reservoir
can exchange energy and momentum, and its reference distribution is resolved
only where the marker quadrature has support. The endpoint splitting has
first-order source coupling. Delta-f, momentum-conserving self-collisions,
marker creation, mirror guides and electromagnetic baths are separate work.

## Optional local Lorentz pitch diffusion

A positive `pitch_collision_rate` with an explicit `collision_rng::Xoshiro`
scatters pitch at fixed position and speed, in any geometry, polarization or
electron model (not the electromagnetic slab).

```julia
using Random
simulation = SlabGyrokineticPIC(g, species; B0=1, Te=1, e=1, nring=16,
    pitch_collision_rate=0.25, collision_rng=Xoshiro(38))
```

The target operator at fixed speed is `ν/2 * ∂ξ[(1-ξ²)∂ξ]` with `ξ = vpar/v`.
For half-step `s = νh/2` the sampler draws a uniform azimuth and a deflection
cosine `C` equal to 1 or `1-b`, with

```
d = 1 - exp(-s),   b = (2/3)*d*(3-d),   p = 3/(2*(3-d))   (probability of 1-b)
```

This reproduces the first two Legendre decay factors `exp(-s)` and `exp(-3s)`
exactly and the others to O(s³). Requires `0 < νh/2 ≤ 1`. The new
`vpar = C*vpar + cos(azimuth)*sqrt((1-C²)*2*mu*|B|/m)` and `mu` takes the
remaining energy. It omits gyrocentre displacement, recoil, speed diffusion
and momentum correction ([Zhang, Fu and Qin](https://doi.org/10.1103/PhysRevE.102.033302)
discuss the numerical context).

Two half-steps bracket the RK4 mover (Strang). If a ring radius changes in the
closing half, the field is re-deposited and refreshed. A failed step restores
particles, phase, report and the live RNG. `last_pitch_collision` reports
counts, represented kinetic rounding, parallel momentum change and
`field_energy_change`.

## Optional conservative gyrocentre pair relaxation

A positive `pair_collision_rate` with an explicit `collision_rng::Xoshiro`
enables cell-local pair collisions in the electrostatic slab, with either
electron model and any electrostatic polarization admitted by the guide.
Only one collision policy (pitch or
pairs) can be active. Options:

| Keyword | Values |
|---|---|
| `pair_collision_weighting` | `:equal` (default, equal weights within each population) or `:weighted` |
| `pair_collision_populations` | `nothing` for same-population pairs or `(i, j)` for one cross-population channel |
| `pair_collision_channels` | Ordered tuple or vector of `(populations=(i, j), rate=ν)` records for disjoint coupled ring exchanges |
| `pair_collision_law` | `:default`, `:mirror_thermal` (mirror guides), `:fixed_ring_parallel` or `:coupled_ring_parallel` (electromagnetic) |

```julia
using Random
simulation = SlabGyrokineticPIC(g, [ions, electrons]; B0=1, permittivity=1,
    nring=16, pair_collision_rate=0.25, collision_rng=Xoshiro(38))
```

Each source half groups positive-weight markers by mesh cell, shuffles them
and pairs neighbours (interspecies: pairs entries of the two shuffled lists up to
the smaller occupancy). Each pair relaxes with probability
`1 - exp(-rate*dt/2)`. Positions, weights and identities stay fixed during the
source. Two source halves bracket the RK4 mover. If a ring radius changes, the
field is refreshed. A failed step restores particles, fields, clock, receipt and
RNG; a zero step draws nothing. `last_pair_collision` records pair counts,
signed kinetic and parallel-momentum rounding and `field_energy_change`.

Every pair law tests its represented event probability against successive
digits from the Xoshiro stream. A scalar uniform draw in Float32 or Float64
specifies the lower end of an interval of width 2⁻²⁴ or 2⁻⁵³. Only a
threshold strictly inside that interval consumes another draw. In that
case the remaining conditional probability is the distance from the lower
end divided by the width. This subtraction and power-of-two rescaling are
exact. Repetition resolves even a positive subnormal probability. The
event probability itself still uses the stored precision and must be
representable. See [the two-precision comparisons](../benchmark/measurements/gyro_pair_probabilities_2026_12_27/README.md).

### Constant-guide parallel and perpendicular relaxation

For weights `wᵢ` and masses `mᵢ` (equal within a population), let
`Mᵢ = mᵢ*wᵢ`, `Cᵢ = B0*wᵢ`, `u = (M₁v₁+M₂v₂)/(M₁+M₂)`,
`λ = M₁M₂/(M₁+M₂)` and `d = v₁-v₂`. The relative energy is

```
H = λ*d²/2 + C₁*mu₁ + C₂*mu₂
```

At fixed `u` and `H` the flat phase-space measure gives the normalized
parallel deviation `x ∈ [-1,1]` a density proportional to `1-x²`. The update
samples `x` by rejection, sets `d' = x*sqrt(2H/λ)`,
`v₁' = u + M₂d'/(M₁+M₂)`, `v₂' = u - M₁d'/(M₁+M₂)`, and splits the remaining
energy uniformly into `Cᵢ*muᵢ'`. It conserves weighted parallel momentum and
kinetic energy; the mean relative parallel share after relaxation is `H/5`.
The same law covers `:equal`, `:weighted` and interspecies pairs.

### Mirror-guide perpendicular energy exchange

In planar or full-vector mirrors the default law exchanges only perpendicular
energy, at fixed positions and parallel velocities (so `B*par` is unchanged).
With `Cᵢ = wᵢ*|B(Xᵢ)|` and `S = C₁mu₁ + C₂mu₂ > 0`, a uniform fraction `s` gives
`mu₁' = s*S/C₁`, `mu₂' = (1-s)*S/C₂`. Same-population (`:equal` or `:weighted`)
and interspecies pairs are supported. The receipt has exactly zero
`parallel_rounding` and reports `perpendicular_energy_transfer`.

### Mirror-guide thermal relaxation

`pair_collision_law=:mirror_thermal` on a planar or full-vector mirror relaxes
parallel and perpendicular energy together. It accepts `:weighted` or
`pair_collision_populations`, not both, and rejects a constant guide, the
electromagnetic slab and pitch diffusion.

With local `Bᵢ = |B(Xᵢ)|`, `Mᵢ = wᵢmᵢ` and `Cᵢ = wᵢBᵢ`, each pair conserves the
scalar weighted parallel momentum `M₁v₁ + M₂v₂` and the energy
`Σ(Mᵢvᵢ²/2 + Cᵢmuᵢ)`, using the same `u`, `λ`, `H` and update as the
constant-guide law. The velocity measure at frozen `Xᵢ` is
`(2π/mᵢ)*B*parᵢ dvpar dmu`:

- Planar mirror: `B*par = |B|` is constant, so the density is `1-x²` and the
  draw sequence matches the constant-guide weighted law.
- Full-vector mirror: `B*parᵢ` is affine in `x`, and the density is
  `(1-x²)*B*par₁*B*par₂`. The source must certify an interval wider
  than `4*eps(T)` where both factors are positive. Otherwise it throws
  `ArgumentError` and the step rolls back. Stored velocities are checked
  again after rounding.

If the certified width is at least one, the full-vector sampler draws
from `1-x²` on the entire interval and tests the two Jacobian factors
as before. Narrower shells use a uniform proposal over an enclosure of
the true support. Each endpoint extends by at most one eighth of the
certified width. A rounded-up field magnitude can make the certified
interval smaller than the true support, so using it directly would
exclude valid velocities. The sampler tests both signs and the complete
density against the product of its three separate maxima. It draws the
perpendicular share independently after acceptance. The proposal grid
uses the midpoints of the scalar uniform intervals. See the
[conditional laws and restart measurements](../benchmark/measurements/gyro_mirror_pairs_2026_12_27/README.md).

The vector momentum `Σ Mᵢvᵢb(Xᵢ)` is not conserved when the two markers sit at
different `z`. The receipt may carry nonzero `parallel_rounding`.

## Electromagnetic slab with kinetic electrons

Pass a positive `permeability` together with `permittivity` and an exactly
neutral collection. This advances a reduced parallel vector potential `A∥` in
a constant guide `B0`. It requires kinetic electrons and
`:local_perpendicular` polarization (the default when `permeability` is set),
and rejects mirrors and pitch diffusion.

```julia
simulation = SlabGyrokineticPIC(g, [ions, electrons]; B0=1,
    permittivity=1, permeability=1, nring=16)
init!(simulation)
step!(simulation, [ions, electrons], 0.001)
Ap = simulation.electromagnetic.apar
budget = slab_gyrokinetic_diagnostics(simulation)
```

`G` is the TSC ring average for each gyrocentre. `P` removes the x–y plane mean
at each z, `L⊥ = (D_xᵀD_x + D_yᵀD_y)/permeability` with forward periodic
differences, and `U = p∥/m` is the canonical parallel velocity:

```
L⊥ A∥ + P Gᵀ diag(w q²/m) G P A∥ / ΔV = P Gᵀ(w q U) / ΔV
v∥   = U - (q/m) G(A∥)
F    = ∇G(phi) - v∥ ∇G(A∥)
Xdot = (-F_y/B0, F_x/B0, v∥)
Udot = -(q/m) F_z
```

The first line is the kinetic Ampère law `L⊥ A∥ = P Gᵀ(w q v∥)/ΔV`. It is solved
by CG at every stage and endpoint, and a fresh residual check against
`ampere_atol + field_rtol*norm` admits the result. The plane-mean parallel
current is omitted; its maximum is reported in `last_ampere.excluded_current`.
Compressional perturbations and displacement current are not modelled.
([Parallel-canonical electromagnetic gyrokinetics](https://arxiv.org/abs/1905.01906),
[variational energy balance](https://arxiv.org/abs/1903.10812).)

`init!` takes mechanical velocities in `GyrocentreSet.vpar`, solves for `A∥`
and builds `U`; the mechanical-velocity change may not exceed
`max(field_rtol, 8eps(T))` times the largest parallel speed. `vpar` always holds
the mechanical velocity. The energy is mechanical kinetic + `mu*B0` +
polarization + vacuum electric + `ΔV*A∥ᵀL⊥A∥/2`. `energy.last_total_change`,
`energy.cumulative_total_change` and `last_ampere.current_pairing_defect` expose
the represented energy changes.

### Finite-ring electromagnetic wave

Run `julia --startup-file=no --threads=1 --project=. benchmark/slab_gyrokinetic_em_wave.jl`
to compare the evolving marker and field solution with a scalar energy
integral. This is a cold parallel wave of two equal-mass populations
with opposite unit charges. It tests the discrete slab equations.

Each species starts with one unit-weight marker per unit cell of a
3 × 4 × 4 periodic mesh. The guide and masses are one, the permittivity
is 1/2 and the permeability is 16. The physical Larmor radius is 1/4.
Let `j,k` be zero-based y and z indices. Define the two harmonics

```text
S = (−1)^j sin(π k/2)
C = (−1)^j cos(π k/2).
```

Each marker of charge `q` has axial position `k + q a S`, mechanical
speed `q v S` and canonical speed `q u S`. The initial displacement
`a₀ = 1/8` lies within a single quadratic TSC piece and the particles
start at rest. The x rows are uniform and the y derivatives vanish by
reflection symmetry. For four equally spaced ring points the transverse
checkerboard transfer is `g = 1/2 − ρ²`. The zero-Larmor control uses
`g = 1/2` with the same physical magnetic moments.

Subtracting the two species' TSC weights cancels the quadratic part of
the charge. Adding their current weights cancels the linear part. At
each moving marker the central axial shape is `W = 3/4 − a²`. The two
field equations then give

```text
rho_gc = −2 g a C
phi    = −2 g a C / D         D = 4 χ + 6 ε = 11
A∥     =  2 g W v S / L       L = 4 / permeability = 1/4.
```

The canonical velocity includes the gathered vector potential, so
`u = M(a) v` with `M(a) = 1 + 2 g² W²/L`. Per unit volume, the sum
of parallel kinetic and magnetic energy is `M(a) v²/2`. The sum of
polarization and vacuum electric energy is `K a²/2` for `K = 2 g²/D`.
Their conserved sum gives the first arrival at `a₀/2` directly.

```text
t = ∫₀^(π/3) sqrt(M(a₀ cos θ)/K) dθ
v = −sqrt(K (a₀² − a²)/M(a)).
```

The [benchmark](../benchmark/slab_gyrokinetic_em_wave.jl) requires
192-bit Simpson sums on 1024 and 2048 panels to agree within 10⁻¹³.
It distinguishes the two ring laws, omission of the magnetic response
and freezing the response at launch. At 8, 16 and 32 steps it compares
displacement, both velocities and the vector potential. Success requires
order 3.5–4.5 on both halvings, with final scaled error and maximum
relative wave-energy drift below 10⁻⁷ at 32 steps.

Independent checks cover every marker, both fields and all energy
components at every accepted time. An occupied spatial and velocity
cell has reference number `(1 − exp(−1))/2` for temperature 1/16,
a parallel cut at zero and a normalized perpendicular energy cut at
one. Its observed count determines the entropy independently. A fresh
Julia process continues both checkpoint formats from the middle of the
eight-step finite-ring run. This test leaves thermal dispersion, unequal
mass ratios and turbulent transport open.

[The electromagnetic wave](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51882706179/job/160405590713)
at `115eb806` passed both limits and reproduced the finite-ring endpoint
exactly after raw and archive restore. Julia 1.13.5 used one thread and
a 3 × 4 × 4 grid. The same revision passed the [electrostatic wave](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51882706179/job/160405591005)
and [separate refinements](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51882706179/job/160405591010).

| Response | Order 8→16 | Order 16→32 | Scaled error at 32 | Maximum energy drift at 32 |
| --- | ---: | ---: | ---: | ---: |
| Finite ring | 4.0585 | 4.0302 | 1.365 × 10⁻⁸ | 1.233 × 10⁻⁹ |
| Point | 4.0589 | 4.0304 | 1.366 × 10⁻⁸ | 1.348 × 10⁻⁹ |

### Full-f electromagnetic free energy and collision work

```julia
reference = (temperatures=(1.0, 0.5),
    parallel_edges=(-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0),
    moment_edges=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0))
simulation = SlabGyrokineticPIC(g, [ions, electrons]; B0=1,
    permittivity=1, permeability=1, electromagnetic_gyroaverage=:zero_larmor,
    pair_collision_rate=0.25, collision_rng=Xoshiro(38),
    electromagnetic_free_energy=reference)
init!(simulation)
step!(simulation, [ions, electrons], 0.001)
budget = slab_gyrokinetic_diagnostics(simulation).free_energy
```

Supply a reference temperature energy `θ_s = k_B T_s` in joules for
each population in order. An optional `drifts` tuple gives the
reference parallel velocities in metres per second and defaults to
zero. Each velocity cell is defined by the signed normalized speed
`ξ = (v∥−u_s)*sqrt(m_s/θ_s)` and the nonnegative normalized
perpendicular energy `η = μ*B0/θ_s`. Both lists contain interior cut
values. The partition includes the two parallel tails and the magnetic
moment tail. Its spatial cells are the periodic field-grid control
volumes. The diagnostic uses the represented mechanical velocity.

With a constant guide, the gyrophase-integrated volume measure is
`dΓ = (2π B0/m_s) d³X dv∥ dμ`. The parallel-canonical shift of
velocity has unit Jacobian. The homogeneous Maxwellian of the same
total population number has a standard-normal marginal in `ξ`, an
exponential marginal in `η`, and uniform spatial mass. For cell `b`
its represented reference number `F_b` is the product of that
population number, the spatial volume fraction and the Gaussian and
exponential interval probabilities. Each marginal is normalized exactly
after representing the probabilities. [Gyrocentre velocity-space measure](https://doi.org/10.1063/5.0066064).

For `N_b` the sum of the marker number weights in the cell, the
diagnostic evaluates

```text
D_s = Σ_b [N_b log(N_b/F_b) − N_b + F_b]
free_energy = Σ_s θ_s D_s + polarization + vacuum_electric + magnetic
```

Empty cells contribute their full reference number. This is the relative
entropy of the partitioned full-f measure, or equivalently of the
density that has each measured cell mass and the reference shape
within that cell. `D_s` has units of particle number and the free
energy is in joules. It depends on diagnostic resolution. Structure
within cells is unresolved, including the shape of the far tails.
Stochastic draws can have either sign in the measured entropy budget.

For zero-Larmor perpendicular exchange the budget samples the accepted
state, the first collision half-step, the closing mover state and the
second collision half-step. Each collision half-step keeps charge,
parallel velocity and both fields fixed. Its exact energy transfer is
`B0 Σ w (μ_after−μ_before)`, the magnetic-moment work over that
half-step. The diagnostic compares each value with the corresponding
source receipt before publication. `opening_collision`, `mover` and
`closing_collision` report the signed Hamiltonian, free-energy and
species entropy changes across the actual source and mover boundaries.
The source-free path, including finite Larmor averaging, has zero
collision entries.

With finite Larmor averaging, enable `pair_collision_law=:fixed_ring_parallel`
or `:coupled_ring_parallel` together with `electromagnetic_free_energy`.
The fixed-ring policy admits its equal-weight and weighted options. The
coupled policy admits within-population exchange, a selected interspecies
pair, or its ordered disjoint channel table. All use the full-step
endpoint exchange and have zero `opening_collision` work. The mover ends
at the RK4 endpoint after solving Ampère for the precollision canonical
velocities. The closing exchange uses that same physical phase. It
changes the measured parallel kinetic and, for coupled rings, magnetic
energies. The code compares these two signed changes separately against
the collision receipt. Fixed moments and electrostatic energies are
identical across the exchange. The diagnostic includes all five energy
components for each stage alongside the total Hamiltonian, free-energy
and species entropy changes.

### Zero-Larmor perpendicular pair exchange

`electromagnetic_gyroaverage=:zero_larmor` evaluates every shape row at the
gyrocentre position (drift-kinetic limit); `mu*B0` stays in the Hamiltonian.
It enables perpendicular pair exchange:

```julia
simulation = SlabGyrokineticPIC(g, [ions, electrons]; B0=1,
    permittivity=1, permeability=1, electromagnetic_gyroaverage=:zero_larmor,
    pair_collision_rate=0.25, pair_collision_weighting=:weighted,
    collision_rng=Xoshiro(38))
```

Each pair keeps positions and canonical parallel momenta fixed and shares
`S = B0*(w₁mu₁ + w₂mu₂)` uniformly. Equal, weighted and interspecies selections
are supported. Charge, current and both field energies are unchanged; the only
energy change is the stored perpendicular rounding, reported in
`last_pair_collision.kinetic_rounding` and removed from
`last_mover_energy_change`.

### Finite-Larmor parallel exchange on equal ring rows

With finite-Larmor averaging, `pair_collision_law=:fixed_ring_parallel`
exchanges canonical parallel velocity between same-population markers whose
exact sparse ring rows (nodes and weights after periodic folding) are identical.
Interspecies selection is rejected. After the RK4 mover, eligible markers
(positive weight and `mu`) are grouped by row, shuffled and paired.

- `:equal`: a selected pair swaps canonical velocities with probability
  `(1 - exp(-2νh))/2` (odd number of Poisson swaps).
- `:weighted`: the pair reflects about its weighted mean,
  `U' = 2Ū - U` with `Ū = (w₁U₁ + w₂U₂)/(w₁+w₂)`.

Both keep current, weighted momentum, parallel energy, charge and fields
unchanged in exact arithmetic. A swap is exact. A weighted reflection rounds
each velocity once, and the receipt holds the resulting changes of the stored
kinetic energy (`kinetic_rounding`) and momentum (`parallel_rounding`). The
potential stays, and the Ampère check of the endpoint includes the rounded
current. If the currents of a plasma cancel down to rounding errors, no
potential passes a relative check, so set `ampere_atol`. A pair is refused
(`representation_rejected_pairs`) only if a result overflows or both velocities
round to their old values. `sampled_pairs` counts successful draws. Distinct gyrocentres can share a row: e.g. in a unit
transverse box with `nring=4`, `B0=q=m=1`, `mu=1/8` (radius 1/2), centres
`(1/8,1/8)` and `(5/8,5/8)` at the same z sample the same points.

### Finite-Larmor parallel exchange with coupled Ampère response

```julia
simulation = SlabGyrokineticPIC(g, [ions, electrons]; B0=1,
    permittivity=1, permeability=1, collision_rng=Xoshiro(38),
    pair_collision_rate=0.25, pair_collision_law=:coupled_ring_parallel,
    pair_collision_weighting=:weighted)
```

The coupled law can exchange parallel energy between markers with different
ring rows. It pairs positive-weight, positive-`mu` markers from the same
population within each periodic cell after RK4. The pair list is randomly
ordered because each accepted exchange can change the vector potential used
by later draws. The draw probability is `(1 - exp(-2νh))/2`. The default equal
weighting requires equal positive weights within each population.

Let `U` be the canonical parallel velocity, `W = diag(wᵢmᵢ)`, `C` the projected
ring-adjoint canonical-current map, and `M` the projected perpendicular
Laplacian plus the kinetic skin operator. At the fixed positions and moments,
the charge, polarization, ring rows and `M` stay fixed. The parallel and
magnetic energy reduced by Ampère's law is

```text
H(U) = Uᵀ W U/2 − ⟨C U, M⁻¹ C U⟩/2
dₐ = w_b/(wₐ+w_b),  d_b = −wₐ/(wₐ+w_b)
S = C d,  M D = S,  M A = C U
b = dᵀ W U − ⟨S, A⟩
κ = dᵀ W d − ⟨S, D⟩
U′ = U − (2b/κ) d
```

The nodal inner products include the cell volume. The direction preserves
weighted canonical momentum. Each directional solve passes the original
linearized kinetic Ampère residual and plane-mean gauge. A spectral lower
bound for `M` converts the measured solve residuals into exact bounds for
positive curvature and for separation from a double root.

The exchange rounds each of the two canonical velocities once. The rounded
changes are a step along `d` and a small common velocity change, which carries
the rounded momentum. Two real weights rarely allow a pair of stored velocities
with exactly the old momentum, so the receipt records its change instead.
The kinetic Ampère and gauge gates apply at the newly solved endpoint, where
the slope along the exchange must have changed its sign. The stored change in
kinetic plus magnetic energy must lie within an error bound that includes the
solver residuals, the rounding of the mechanical velocities and both parts of
the rounded exchange. A reverse exchange returns to the old velocities up to
rounding. A draw is refused if the exchange is too close to a double root, if
its result overflows or rounds to the old velocities, or if the field gates
fail. It still advances the RNG and leaves the previous accepted phase intact.

`last_pair_collision` reports accepted, sampled and rejected counts, signed
mechanical kinetic and magnetic changes, the measured mechanical parallel
impulse, the work bound and the rounding of the canonical momentum
(`canonical_momentum_rounding`). The mover energy diagnostic removes the net
stored exchange work. Schema 31 replays the coupled sweep from its opening
canonical rows and Xoshiro state and checks its final potential and receipt.
The equal-ring law remains available under its existing checkpoint schemas.

### Coupled exchange between two populations

```julia
simulation = SlabGyrokineticPIC(g, [ions, electrons]; B0=1,
    permittivity=1, permeability=1, collision_rng=Xoshiro(38),
    pair_collision_rate=0.25, pair_collision_law=:coupled_ring_parallel,
    pair_collision_populations=(1, 2))
```

The selection uses the declared rate for exchanges between those two
populations. In each common cell the solver shuffles their eligible lists
independently and matches them up to the shorter list. The resulting
disjoint pairs enter one randomly ordered sweep. Masses and weight values
can differ, and the charges keep their signs.

For a marker of mass `mᵢ`, number weight `wᵢ` and charge `qᵢ`, set
`Mᵢ=mᵢwᵢ`. The canonical momentum held fixed is `MₐUₐ+M_bU_b`, which gives
the direction and projected current source

```text
dₐ = M_b/(Mₐ+M_b),  d_b = −Mₐ/(Mₐ+M_b)
S = P[(qₐ*wₐ*dₐ)*Gₐ + (q_b*w_b*d_b)*G_b]/V
```

`P` removes the plane mean, `Gᵢ` is a ring row and `V` is the cell volume.
These independently signed row coefficients enter the directional Ampère
solve and the reduced energy derivative. Rounding, gates and receipts are
those of the exchange within one population.

Schema 32 binds the selected populations and rate and replays the sweep
from its opening canonical phase and Xoshiro state. A declared zero cross
rate disables the source and uses the ordinary electromagnetic schema.

### Ordered disjoint coupled channels

```julia
simulation = SlabGyrokineticPIC(g, [ions1, electrons1, ions2, electrons2];
    B0=1, permittivity=1, permeability=1, collision_rng=Xoshiro(38),
    pair_collision_law=:coupled_ring_parallel,
    pair_collision_channels=((populations=(1, 2), rate=0.25),
                             (populations=(3, 4), rate=0.5)))
```

Each active population belongs to at most one declared cross channel.
The two indices in a channel are ordered by population index. The declaration
order of active channels determines their matching draws. Zero-rate entries
claim no populations and consume no draws. An optional scalar
`pair_collision_rate` pairs the unlisted populations internally using
`pair_collision_weighting`. Supply `pair_collision_populations` for the
single-channel selector or use the channel list for the ordered sweep.

Each cross channel independently matches its positive-weight, positive-`mu`
markers in common cells. The combined set of disjoint pairs is shuffled as
one sweep. An eligible pair is drawn with its channel's
`(1 - exp(-2νh))/2` probability, and each accepted pair updates the Ampère
field before the next proposal. Matching uses positions and magnetic
moments, which stay fixed throughout the sweep. Consequently a permutation
and its reverse have the same scheduling probability.

`last_pair_collision.total` and `.same_population` report accepted, sampled
and rejected counts, signed kinetic and magnetic work, mechanical impulse,
the represented energy bound and the rounding of the canonical momentum. `last_pair_collision.cross_population`
provides the same receipt under each cross channel's indices. A channel
with no sampled pairs has a zero receipt. The per-channel changes reconcile
exactly to the measured change over the combined sweep.

Schema 33 binds the ordered active channel table, scalar rate and its
weighting. Raw and archive replay reconstruct the sweep from its opening
canonical rows and Xoshiro state and verify its complete endpoint field,
canonical velocity and per-channel work. An all-zero table uses the
corresponding ordinary or legacy single-channel schema and draw sequence.

## Diagnostics and restart

`slab_gyrokinetic_diagnostics` reports exact number and charge inventories,
parallel momentum, parallel kinetic, `mu*B`, polarization, adiabatic electron
response energy (or vacuum and magnetic energy where active), their total, a signed
source-pairing defect and the receipts named above. Saturated values carry
range flags. No exact finite-step energy or momentum theorem is claimed.

Checkpoints use the `:slab_gyrokinetic_fullf` family. The schema is chosen by
configuration:

| Schema | Configuration |
|---|---|
| 1 | Adiabatic, uniform guide, reference polarization |
| 2 | 1 + pitch diffusion |
| 3 | Planar mirror, reference polarization |
| 4 | Local perpendicular polarization (adiabatic, no pitch) |
| 5 | Pitch with planar mirror or local perpendicular polarization |
| 6 | Kinetic electrons (optional pitch) |
| 7 | Full-vector mirror (either electron model, optional pitch) |
| 8 | Electromagnetic, finite Larmor, no pairs |
| 9 / 10 | Equal-weight pairs, constant / mirror guide |
| 11 / 13 | Weighted pairs, constant / mirror guide |
| 12 / 14 | Interspecies pairs, constant / mirror guide |
| 15 / 16 | Electromagnetic zero Larmor, without / with pairs |
| 17 / 30 | Fixed-ring parallel exchange, equal / weighted |
| 19 | Mirror thermal pairs (planar or full-vector) |
| 20 | Planar or full-vector mirror with nondefault modes or phases |
| 21 | Uniform electrostatic Maxwellian FLR polarization, with either electron model and optional collisions |
| 22 | Adiabatic electrons with signed gyrocentres and positive net charge |
| 26 | Collisionless kinetic electrostatics with transverse shear and local perpendicular polarization |
| 27 | Number-preserving Maxwellian full-f weight bath with uniform kinetic electrostatics |
| 28 | Kinetic electromagnetic full-f relative entropy and source-resolved work, with optional zero-Larmor perpendicular pairs |
| 31 | Electromagnetic coupled finite-Larmor parallel pair exchange |
| 32 | Electromagnetic coupled finite-Larmor exchange between two populations |
| 33 | Electromagnetic coupled finite-Larmor exchange with an ordered disjoint cross-channel table |
| 34 | Kinetic electromagnetic full-f budgets with fixed- or coupled-finite-ring parallel endpoint exchange |

A checkpoint stores every population, `phi`, `rho_gc`, the clock, last report
and the fixed configuration (plus `A∥`, canonical velocities and receipts for
electromagnetic runs, and the Xoshiro state and collision receipt for
stochastic runs). The destination must match configuration, species order and
fixed charges and masses. Ordinary models require matching fixed weights.
The first completed interval must equal the elapsed time. Each stored
field report must satisfy its own residual and gauge limits. Restore
reconstructs the nodal charge defect and electron response in every
configuration. For local perpendicular polarization, it also checks the
stored residual and gauge against the original nodal equations.
Schema 27 matches the active species number, declared quantum and marker
quadrature while restoring the individual evolved weights. Restore re-deposits charge, re-checks the
saved fields against the same field, gauge and electron gates, and restores
them verbatim. Electromagnetic pair schemas (16, 17 and 30–33) replay the saved
source from its opening state and verify the result. Schema 26 binds both
longitudinal harmonics and the transverse shear, rebuilds finite rings and
charge, and checks the saved exact nodal residual, gauge and charge-defect
displays against replay. Schema 27 stores the latest opening weights and
pre-relaxation potential and replays the weight transfer and signed work at
the published coordinates. Opening and closing potentials are admitted
against their respective deposits. For a fresh destination, supply any
admitted active weights with the saved species totals and compatible marker
IDs. Stochastic restores require the same Julia version, word size, architecture and kernel.
Nothing is published until all checks pass.

Pair configurations carry `pair_draw_policy` for the last completed
interval under the same schema numbers. Earlier files without this tag
used one scalar uniform for each event. An electromagnetic replay uses
the saved decision rule, including the original single draw on that
earlier interval. Saving a restored legacy step before advancing writes
`:xoshiro_single_v1`. Each new step uses `:xoshiro_refined_v1`. A zero
step or rejected step retains the previous witness. Older readers refuse
tagged configurations. When the probability lies inside a sampled
interval, refinement can change the event and subsequent RNG stream.

Full-vector thermal mirror configurations also record
`next_pair_proposal = :bounded_shell_v1`. Earlier electrostatic files
store the completed state and RNG, so the current reader can continue
from that boundary. The first new narrow shell can consume a different
sequence of uniforms. Earlier readers refuse the new proposal tag.

Schema 28 binds the represented reference probabilities and fixed
temperature, drift and cut declarations. It admits the two saved
field boundaries and reconstructs the four budget phases. If pairs are
active it replays both collision halves from the saved opening RNG
state, retaining the first half's moments for both sides of the mover.
It verifies the two source-work entries and all reconstructed entropy
and energy values. The mover contribution is the difference of its
admitted boundary phases.

Schema 34 also replays all four RK4 stages from the saved synchronized
opening. It compares the resulting positions, pre-exchange canonical
velocities, charge, potential and field receipt. It reconstructs the
Ampère solution and entropy at that point, replays the endpoint pair
schedule and RNG, and then checks the published canonical and mechanical
velocities, magnetic field and both parts of the collision work. The
same recovery checks apply to raw checkpoints and archives. Scientific
qualification still needs accepted and rejected collision draws for
each law, signed work and entropy, rollback and split-run continuation.

`archive_run(path, simulation, species; rng_seed)` uses the same payload in the
checksummed run container; `rng_seed` is provenance only (the active stream is
saved in the payload). `load_archive!` verifies the container, then applies the
same restore. `load_checkpoint!` and `load_archive!` also accept the path alone
and use the bound owners. `load_archive(path)` is a read-only reader.

## Nonlinear slab wave

Run the [collective wave campaign](../benchmark/slab_gyrokinetic_wave.jl) with
`julia --startup-file=no --threads=1 --project=. benchmark/slab_gyrokinetic_wave.jl`.
It measures time integration error against an exact mode of the spatially
discrete equations. All four RK stages evolve both ion populations.

The 4³ grid has spacings (2, 1, 1). Set `q = m = e = B0 = Te = 1`. Both
populations start with one marker per node and mean density `D = 1/2`, so
`chi = alpha = 1`. Write `X = (-1)^i`, `Y = (-1)^j` and `u = πk/2` for
zero-based node indices. The first population has radius 1/4, unit weight
and parallel displacement `A Y sin(u)`. The second has radius 1, weight
`1 + X/8` and zero displacement. Both start at rest.

At a displacement `s` of at most half a cell, TSC maps a checkerboard to
`1/2 - 2s²` times its central value. Averaging the four axial ring points
gives the first population a y factor `F = 7/16`. On the second ring the
two unit y shifts reverse the sign, so its y factor vanishes. Its x factor
is 1/4. Expanding the three z deposition weights gives the exact fields

```
Z = D X/32,   W = -D F A Y cos(u),   H = D A² cos(2u)
rho_gc = 1 + Z + W + H
phi    = Z/(π/2)² + W/(π² + 1) + H
```

The modified electron response excludes the zonal term `Z`. Symmetry cancels
transverse forces. The second ring cancels the oblique force, and the
parallel harmonic has zero derivative at its undisplaced nodes. The first
ring supplies another factor `F` on gathering the oblique force. The
quadratic harmonic contributes the cubic restoring force. Consequently

```
ω² = D F²/(π² + 1)
A'' = -ω² A - 4D A³
wave energy per volume = D (A'² + ω² A² + 2D A⁴)/4
```

Starting from `A₀ = 1/64`, the driver uses the energy integral with
`A = A₀ cos(θ)` to find the first time at `A₀/2` and the corresponding
velocity. It compares phase and potential at that time after 8, 16 and
32 steps. Each halving must give order 3.5–4.5. The finest normalized
phase error, potential error and maximum relative wave energy drift must
each be below 10⁻⁷. The driver also checks both populations, nodal fields,
electron response, momentum and energy components at every endpoint and
compares raw and archive continuation with uninterrupted evolution.

A separate parallel compression gives zero electron density on one plane
at RK stage four. It must reject without publishing the trial state, then
accept a shorter step. This campaign holds the mesh, marker sampling,
velocity distribution and four-point ring fixed.

The [Julia 1.13.5 run on `6ba7783d`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49444115299/job/152200702480)
passed 788 assertions, raw and archive replay and the stage-four rejection
and retry. A [repetition on `bb105b2a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51377566954)
gave the same orders. The phase orders were 3.993 and 3.997, and the potential orders
were 3.939 and 3.972. At 32 steps the maximum relative wave energy drift
was 3.89 × 10⁻¹⁰. A further check starts at exact uniformity and imposes
a subnormal absolute field tolerance with zero relative tolerance. The
first displaced stage excites a mode whose inverse symbol cannot be
represented exactly. The residual gate must reject it before publication.

## Independent slab refinements

The [refinement driver](../benchmark/slab_gyrokinetic_refinement.jl)
initializes a unit-density full-f population modulated by `cos(ky)/8`,
where `k = π/4`. It projects the charge and the potential multiplied by
`1 + k²` separately. Both amplitudes are normalized by the input modulation.
The comparisons isolate the initial field and each quadrature error.
The nonlinear wave above measures time integration.

| Variable | Levels | Reference | Expected order | Finest absolute error limit |
| --- | --- | --- | ---: | ---: |
| y cells | 8, 16, 32 | `J₀(1)` at fixed physical radius `1/k` | 2 | `(2π/32)²/8` |
| Marker midpoints per y cell | 2, 4, 8 | Integrated TSC response `sinc(1/8)³` at zero radius | 4 | 10⁻⁶ |
| Velocity midpoints | 2, 4, 8 | Mean TSC response over the velocity distribution | 2 | 1.3 × 10⁻⁵ |
| Ring angles | 16, 32, 64 | Exact angular integral at radius `1/√2` cells | 4 | 2 × 10⁻⁸ |

Each halving must give order within 0.5 of the stated value. TSC has
second central moment 1/4 cell², giving the quadratic mesh term. Its
Fourier transform is a cubed sinc. For uniform midpoint samples the
opposite aliases cancel the leading inverse-cubic term, leaving order four.

For the fixed eight-cell mesh let `c = cos(π/4)` and `s` be the y shift
in cells. Up to one cell the TSC coefficient is

```
(3+c)/4 + (c-1)s² + (1-c)² max(|s|-1/2, 0)².
```

For velocity sampling, `vpar` is uniform on [−1, 1] and the radius in cells
is `1/4 + vpar/8`. The last term vanishes and the angular mean of `s²` is
half the squared radius. The midpoint bias in the parallel kinetic energy
per volume is −1/(6N²). For the angular study, `s = sin(θ)/√2` and the
mean of the squared excess above 1/2 is `(π-3)/(4π)`. The angular mesh
meets every knot at odd multiples of π/4. The first derivative matches
there, so the first nonzero trapezoidal error is fourth order.

The [Julia 1.13.5 campaign on `cf1c1068`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51371998034/job/158719046899)
passed all four studies. Charge and field orders agree to the precision
shown.

| Refinement | First order estimate | Second order estimate | Larger final error |
| --- | ---: | ---: | ---: |
| Mesh | 1.943 | 1.983 | 3.70 × 10⁻³ |
| Markers | 4.015 | 4.004 | 3.14 × 10⁻⁷ |
| Velocity | 2.000 | 2.000 | 1.19 × 10⁻⁵ |
| Ring | 4.020 | 4.005 | 1.06 × 10⁻⁸ |

## Growing temperature-gradient mode

Case [43](../validation/43_slab_temperature_gradient/README.md) starts the
model with an unstable drift wave in a slab whose ion temperature varies
along x. The wave grows by a factor of about 20 and carries heat down the
gradient. Frequency, growth rate, shape and heat flux are compared with a
separate solution of the linear equations for the same mesh. In seven runs
with different resolutions the largest differences are 1.4%, 2.3%, 3.0% and
2.8%. The energy changes by at most 3.2% of the energy of the wave.

## Tests and open work

Tests, all below `test/models`:

- `gyrokinetics.jl`: the drifts, the push and the gyroaverage of one guiding centre
  against exact rational arithmetic.
- `slab_gyrokinetic_pic.jl`: one step with each guide field, polarization and
  electron model against an independent dense reference. The reference holds the
  ring deposit, the field equation, the drifts, the energies and, for the
  electromagnetic model, the canonical momentum with either gyroaverage. The
  file also covers extreme units, the exact sum of the ring samples and the
  polarization of a Maxwellian.
- `slab_gyrokinetic_pic_state.jl`: rejected inputs and states, refused and empty
  steps, restarts of the field models, and archives.
- `slab_gyrokinetic_pairs.jl`: the invariants of each pair law in a step at rest,
  the two half steps around the motion, the decay rates of the Lorentz operator,
  the microcanonical laws, and the random numbers after a restart.
- `slab_gyrokinetic_em.jl`: momentum and energy of each pair exchange, the
  relative entropy and the free-energy budget, and the random partners and
  order of the pairs.
- `slab_gyrokinetic_em_state.jl`: rejected options and vector potentials,
  restarts, and damaged checkpoints of the electromagnetic models.
- `slab_gyrokinetic_weights.jl`: the weight bath against its exact law, the work
  on the field, tiny exponentials, and the restart of the bath.

The coupled ring law still needs acceptance rates measured over realistic
loadings. Its channel table still needs a same-population scope in the same
sweep as the cross channels.
Open physics work includes kinetic dispersion and finite-Larmor Alfvén
references, saturated turbulent transport, comparison with another
gyrokinetic code (e.g. GX), nonlinear polarization, toroidal
geometry and MPI/device execution for this model. Status is tracked in
[OPENCODE_PACKAGE_STATUS.md](OPENCODE_PACKAGE_STATUS.md) (P21, P22).

## Package gates

Record of P21 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers the electrostatic full-f slab in a uniform guide field with adiabatic
electrons on one CPU process. Kinetic electrons, other guide fields, collisions
and the electromagnetic slab belong to P22, and the CUDA slab to P14.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | Equations, units, time levels, ring rule, precision and limits are in this guide. |
| G2 architecture | pass | One deposit, one field solve and one Runge–Kutta stage serve all slab models. |
| G3 discriminators | pass | [Seeded faults](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51371986407/job/158719013222) change one operation at a time, and the tests noticed 50 of 60. The three gaps found this way have tests. The other faults changed an error bound, a scale that cancels or the constant of the gauge. |
| G4 independent result | pass | One step agrees with an independent dense reference, and the [refinements](#independent-slab-refinements) reach the derived orders in mesh, markers, velocity and ring. The [nonlinear wave](#nonlinear-slab-wave) reaches fourth order in time. The [growing temperature-gradient mode](#growing-temperature-gradient-mode) has the frequency, growth rate, shape and heat flux of a separate linear theory. |
| G5 failure | pass | The tests named "refuse" or "refused" check invalid input, lost stages and failed field solves. The state stays unchanged. |
| G6 persistence | pass | Raw and archive files continue with the same bits, and damaged files are refused. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51498032466) passed at `ebe701de`. |
| G8 backends | not applicable | This model is serial. The CUDA slab belongs to P14. |
| G9 resources and review | pass | SLAB-COST-001 in the [cost record](DEEP_DEBUG_TRACKER.md) gives paired times with equal bits. The runs of case 43 took 48 µs for a marker in each step on four threads, at 5.3 GB for all seven. |
| G10 documentation | pass | This guide, case 43, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
