# Three-dimensional Hall hybrid on ToroidalGrid

[`ToroidalHybridPIC`](../src/models/toroidal_hybrid_pic.jl) advances
nonrelativistic ions and magnetic flux on the full circular solid torus.
It uses one positive species and cold massless electrons. The fields may
depend on all three coordinates. This serial CPU model accepts Float32 and
Float64 with nearest rounding and gradual underflow.

```julia
using HybridPlasmaPIC

g = ToroidalGrid(3.5, 1.25, 4, 7, 9)
p = ParticleSet{3,Float64}(1; q=1.7, m=0.94)
p.x[1][1], p.x[2][1], p.x[3][1] = to_cartesian(g, 0.3, 0.7, 1.1)
p.v[3][1] = 0.1
st = ToroidalHybridPIC(g, p; toroidal_field=0.8, background_charge_density=1.0)
step!(st, 1e-4)
report = toroidal_hybrid_diagnostics(st)
fields = toroidal_hybrid_snapshot(st)
save_checkpoint("torus.bin", st)
load_checkpoint!(st, "torus.bin")
archive_run("torus-run.bin", st)
load_archive!(st, "torus-run.bin")
```

The solver copies the input grid and ordinary host particle arrays. Use
the snapshot to read the evolving ions, electric and magnetic fields, total
and ion current densities, mobile charge density, face fluxes and potential.
These arrays are detached. A production load with one ion per cell and no
fixed charge is in [the study](../benchmark/toroidal_grid_hybrid.jl).

## Physical and logical coordinates

Write R = R₀ + r cos θ. The Cartesian map is
(R cos φ, R sin φ, r sin θ). Positions and velocities are Cartesian.
The particle shape uses u = R − R₀, r = hypot(u,z), θ = atan(z,u)
and φ = atan(y,x). Rounding R before the subtraction can put an ion
on the axis even several cells away. For nonzero x and y the shape
evaluates u as (x² + y² − R₀²)/(hypot(x,y) + R₀), retaining the
rounding residuals of the squares through the subtraction.
Both angles wrap. The magnetic axis is the whole
circle r = 0. A particle can pass through it with finite Cartesian velocity.

The cell centres are the samples of [`ToroidalGrid`](../src/meshes/curvilinear_mesh.jl).
Angular faces sit half a spacing below the centre, radial faces at multiples
of Δr, and the outer radius is the represented product n Δr. The scale
factors are 1, r, R.
For example, the covariant angular components of a vector with physical
components (vᵣ,vθ,vφ) are r vθ and R vφ. Since eᵣ × eθ = −eφ,
the signed map determinant is −rR. Positive volume uses rR.

[`toroidal_metrics(g)`](../src/fields/toroidal_grid_operators.jl)
returns two-dimensional arrays because the measures are independent of φ.
For radial centre r and faces b, put I = 2 sin(Δθ/2) cos θ. The exact
geometric measures before floating-point evaluation are

```text
V  = Δr Δφ [r R₀ Δθ + (r² + Δr²/12) I]
Sᵣ = b Δφ (R₀ Δθ + b I)
Sθ = Δr Δφ [R₀ + r cos(θ − Δθ/2)]
Sφ = r Δr Δθ
```

The magnetic Hodge weights H are dual lengths divided by these areas.
The lengths are Δr in the interior, Δr/2 at the outer radial face,
r Δθ for a θ face and R Δφ for a φ face. The collapsed radial face
has zero area, flux and weight. Every other measure must be positive
and finite. The original pointwise gradient and divergence remain
separate finite-difference utilities.

## Field and particle equations

Use coherent units with B, E, charge, mass and permeability μ consistent
with the Lorentz equation below. The default μ is one. A marker of weight
w represents w ions. A fixed positive charge density ρ₀ may be specified
for a stationary background. It contributes no current. No density floor
is applied. An empty cell with zero background rejects the stage.

For n × m × l cells the three components of the optional vector potential
are line integrals along increasing coordinates, with dimensions
(n,m,l), (n+1,m,l), (n+1,m,l). Use zero arrays for no perturbation.
At the axis every θ edge vanishes and all copies of each φ edge agree.
Both tangential components vanish at the stationary perfectly conducting
wall. These conditions are checked for the seed and preserved at each stage.

Let C be [`toroidal_curl`](../src/fields/toroidal_grid_operators.jl).
Its radial component is Δφ Aθ − Δθ Aφ, with forward differences of
integrals, and the others follow cyclically. Flux through the positive
physical normals has dimensions (n+1,m,l), (n,m,l), (n,m,l).
The net flux out of every cell of C A is zero in exact arithmetic by
commutation of oriented differences. With the PEC trace the perturbation
also has zero net toroidal flux. The harmonic seed Bφ = B₀ R₀/R has
Hφ Φφ = B₀ R₀ Δφ, so its discrete current vanishes to roundoff.
At rest this gives a cold equilibrium at any admitted ion density.

K maps a Cartesian cell field to edge integrals using the chord between
edge endpoints. It averages neighbouring cells on each angular coordinate.
The base θ transfer uses equal radial shares. For φ edges at b Δr the inner share
of the dual meridional annulus is
[b² − (b−1/2)²]/(2b), and the outer share is its complement.
Both tangential transfers include the [PEC correction](#tangential-current-at-the-conductor).
The single axial φ edge takes the mean over the first ring. Wall tangential
integrals vanish. The same entries implement Kᵀ, with one summed
contribution at the axis. The physical B used for forces comes
from averaging the opposing face values Φ/S in each coordinate and
rotating to Cartesian components at the cell centre. The first ring uses
only its outer radial face for Bᵣ.

The [particle weights](../src/coupling/toroidal_grid_particles.jl) S_cp
are linear in φ and [corrected for physical volume](#particle-weights-and-physical-volume)
in r and θ. The two radial centres share a particle between them. Beyond
the last centre its radial index stays fixed. A particle exactly on the
axis couples uniformly to the first poloidal ring.
The same weights gather both Cartesian fields. The synchronous equations
used at every RK4 stage are

```text
ρᵢ,c = Σₚ q wₚ S_cp / V_c           Jᵢ,c = Σₚ q wₚ vₚ S_cp / V_c
Φ = Φ₀ + C A                       J = V⁻¹ Kᵀ Cᵀ H Φ / μ
E = (J − Jᵢ) × B / (ρᵢ + ρ₀)        dA/dt = −K E
dxₚ/dt = vₚ                         m dvₚ/dt = q Σ_c S_cp (E_c + vₚ × B_c)
```

The partition of unity gives Σ_c V_c ρᵢ,c = Σₚ q wₚ. For any virtual
field F, exchanging the sums gives Σ_c V_c Jᵢ,c · F_c =
Σₚ q wₚ vₚ · Σ_c S_cp F_c. The magnetic force does no particle work.
Differentiating ΦᵀHΦ/(2μ) gives −JᵀVE. The ion kinetic power JᵢᵀVE
cancels it because (J − Jᵢ) · E = 0 cell by cell. These are spatial
identities in exact arithmetic. Time integration introduces energy error,
and floating-point rounding affects both identities. The solver does not
enforce a separate discrete charge-continuity equation or exact angular momentum.

### Particle weights and physical volume

A spatially uniform population should give every cell the same density.
This requires the integral of S_cp against physical volume to equal V_c.
Linear interpolation alone misses that condition. For example, in units
of Δr, the radial integral of the first ring's original shape is

```text
∫₀^{1/2} x dx + ∫_{1/2}^{3/2} x (3/2 − x) dx = 13/24 .
```

The geometric integral is 1/2. The extra 1/12 of the physical charge
persists at every resolution, even though global charge is correct.
The following integrations give nonnegative weights whose sum is one,
with the required cell integrals in exact arithmetic.

**Poloidal angle.** At fixed r let t run from zero to one between two
θ centres. Write δ = Δθ, h = δ/2, M for the angle at the intervening
face and f(t) = R₀ + r cos(M + δ(t − 1/2)). Use a right weight
t + 2 min(t,1 − t) D and give the remainder to the left centre. Choose

```text
D = ∫ (1_{t>1/2} − t) f(t) dt / ∫ 2 min(t,1 − t) f(t) dt
  = −r sin M (1 − sinc h) / [h (R₀ + r cos M sinc²(h/2))] ,
```

with integrals over [0,1] and sinc y = sin(y)/y. The numerator integrand
in absolute value is half the denominator integrand. Thus |D| ≤ 1/2.
The integral assigned to each centre equals the mass on its side of the
face. The net angular measure for centre j at x = r/Δr is therefore
R₀ Δθ (1 + x ηⱼ), where ηⱼ = (Δr/R₀) sinc h cos θⱼ. Inside x < 1/2
blend these weights with the ring fractions (1 + x ηⱼ)/m, giving the
ring a share 1 − 2x. The integral stays the same and the axis value
is independent of the direction of approach.

**Radius.** Let u run from zero to one between the radial centres
x = b − 1/2 and b + 1/2. The remaining measure is proportional to
gⱼ(u) = x (1 + x ηⱼ). With d = b + 1/(20b) use the outer share

```text
v = u + Cⱼ u(1 − u)
Cⱼ = ∫ (1_{u>1/2} − u) gⱼ du / ∫ u(1 − u) gⱼ du
   = (1 + 2b ηⱼ) / [4b (1 + d ηⱼ)] .
```

This matches the radial half-cell integrals. There is one more adjustment.
For a straight cylinder Cⱼ = 1/(4b), so the outward shift gives an O(Δr)
error in the first Cartesian moment near the axis. Split a fraction
Aⱼ u(1 − u) of the **original particle's angular share** evenly between
the two outer-ring neighbours at offsets ±k, removing it from v at j.
The offset and coefficient are

```text
k = ceil(m/(4b)),   γ = k Δθ,   η = (Δr/R₀) sinc h
Aⱼ = (1 − d η) / [4b (1 + d ηⱼ) (b + 1/2) (1 − cos γ)] .
```

The integral ∫ u(1 − u) gⱼ du is b (1 + d ηⱼ)/6. Each angle therefore
sends and receives the same integrated mass. In the cylindrical limit,
the projection onto the original ray loses exactly the extra first
moment because the two neighbours project with cos γ. For finite R₀
the residual radial shift on a ray is O(Δr²/(R₀ − a)). The angle γ
is at least π/(2b) and at most π, so 1 − cos γ ≥ 1/b². Hence
0 < Aⱼ ≤ 1/4. Also |ηⱼ| < 1/(b+1) implies −1/4 < Cⱼ < 1/2.
These bounds make both 1 − v and v − Aⱼ u(1 − u) nonnegative.
The physical angular displacement is of order Δr + r Δθ. The
additional neighbours stay local under joint mesh refinement.

The [sampling and tracer study](../benchmark/measurements/toroidal_grid_weights_2026_12_29/README.md)
separates the old first-ring bias from sampling fluctuations and checks
the Cartesian correction against an independent gyroangle integral.
The interpolation has slope changes at faces and centres. Smooth RK4
time orders do not automatically extend across those changes.

### Tangential current at the conductor

Setting both wall integrals to zero removes one edge from each tangential
component of Kᵀ at the last cell. With the base transfer alone, its current
approaches half the physical value for a smooth, nonzero wall current.
The correction acts on the interior edges only. It preserves the PEC
condition on the wall and changes both the induction and the force.

For one angular stencil let f be the Cartesian field projected on the
unit chord direction at successive radial centres. Index interior edges
by b = 1,…,n−1 and centres by i = 1,…,n. Write xᵢ = i − 1/2 for the
centre radius in cell widths. Add the following term to the radial
interpolation before multiplying by the chord length.

```text
ΔK f = −(λ/4) Pᵀ W D f
sᵢ = (xᵢ/xₙ)²                  Wᵢᵢ = 1 − (1 − sᵢ)³
```

The weight is cubic in normalized enclosed volume. It vanishes as r²
at the axis, reaches one at the last centre and has zero first and
second derivatives there. Applying D before W keeps a varying taper
out of the field difference. In a [rejected version](../benchmark/measurements/toroidal_grid_pec_2026_12_27/linear.txt)
differencing their product gave a 16.5% induction error for a field
that vanishes linearly at the wall.

D takes a radial second difference at centres 2 through n. The first
row is zero. The two tangential components already have different
measures. For θ the chord contains r and the base weights split
equally. A difference in r² then preserves fields affine in enclosed
area. For φ the base transfer already splits by area. Here we take a
difference in r, which preserves radially affine fields. Continue each
tangential component linearly through its zero wall value in the
corresponding coordinate.

```text
(D f)ᵢ = (1 + αᵢ) fᵢ₋₁ − 2fᵢ + (1 − αᵢ) fᵢ₊₁       fₙ₊₁ = −γ fₙ
θ     αᵢ = 1/(2i−1)              γ = (n+1/4)/(n−1/4)
φ     αᵢ = 0                      γ = 1
```

P maps edge loads q to centre loads. Here q includes the chord
length. Divide qᵦ by b to remove the leading radial measure, reconstruct
linearly in squared radius at xᵢ² and multiply by xᵢ. For θ, where the
axis edge collapses, use the bracketing interior edges i−1 and i.
At n extrapolate from the two interior neighbours n−2
and n−1. For φ use the two inner annuli i−2 and i−1 throughout,
continuing the same stencil used at the wall. At i = 2 only the first
annulus is available, so extend its load per radial measure as a
constant. Neither construction changes the single axial φ degree of
freedom. These are numerical choices. PEC alone specifies the trace.

To normalize the correction, set A = 1 − αₙ₋₁, B = 2 + γ(1 − αₙ).
For y = W P q, the added load at the last centre is
λ(B yₙ − A yₙ₋₁)/4. The base θ transfer provides half the last
edge load. The base φ transfer provides 1/2 + δ with δ = 1/[8(n−1)].
Choose λ to supply the missing share of a smooth wall load.

```text
λθ = 2/(B − A)                 λφ = 1 − 2δ
```

After factoring out the common mesh measure, y at the two centres
approximates the smooth load there to second order. Since B − 3A
is O(Δr) and Wₙ₋₁ = 1 + O(Δr³), the added load extrapolates the
missing share to the wall with an O(Δr²) error. Together with the
base share at a − Δr this gives the value at a − Δr/2 to second
order. Omitting δ from the φ normalization would leave a first-order
term. This argument concerns smooth fields with a resolved geometry.

The code forms the radial coefficients once per edge radius in each
transfer. The same entries appear in both directions. In particular,
the virtual work added by one angular stencil is

```text
qᵀ ΔK f = −(λ/4) (Pq)ᵀ W D f = [−(λ/4) Dᵀ W P q]ᵀ f .
```

This equality is independent of Ohm's law. Summing the stencils preserves
the magnetic and particle power identity above. The induction error still
depends on the field profile. A second-order line interpolation error
can give a first-order local error after differencing to the wall.

### Range of moments and energy

If a charge or current product approaches underflow or a partial sum
overflows, the solver recomputes the affected cells from every contributing
marker. It sums the represented products w S and w S v exactly, then applies
q/V before rounding. Positive cell charge that would give zero stored
density is rejected, even with background charge. The shape coefficients
use grid precision after evaluating the geometric factors in Float64.

The volume integrals of mobile charge, power and magnetic energy have
a corresponding recovery path for products and sums outside the safe
range. Kinetic energy has its own check. For instance, it sums w v²
before applying m/2 when v² would underflow. This protects the weighted
reductions. General field operations, interpolation and RK stages still
use grid precision.

## Rejection and restart

The caller chooses the step to resolve ion motion and the shortest Hall
waves. A positive step must advance the clock and have a normal half step.
The solver checks all four stages and the endpoint, and requires the
opening radius plus dt times the largest stage speed to stay below the
wall for each ion. This conservative test can refuse a grazing trajectory.
It bounds the RK position increments, without solving a continuous wall
event. The point and travel tests use outward-rounded bounds on Cartesian
norms. If they overlap the wall, the solver compares the original binary
inputs exactly. With S = x² + y², a = n Δr and W = dt² max |v|², first
require W < a², then test

```text
S + R₀² + z² − a² − W + 2a √W < 2R₀ √S .
```

Moving the signed constant to the side that makes it positive allows
two square comparisons without rounding a square root. A stationary
point uses W = 0. Repeated contacts, material return, thermal electrons, multiple
species, adaptive timesteps and distributed or device stepping are outside
this model. The [annulus](TOROIDAL_ANNULUS_HYBRID.md) and
[axisymmetric solid mesh](TOROIDAL_SOLID_POISSON.md) have separate laws.

One operation at a time owns the solver. All candidate arrays and endpoint
diagnostics are built before publication. [Schema 4](../src/io/toroidal_hybrid_checkpoint.jl)
stores the mesh parameters, fixed ion inventory and physical parameters,
the Cartesian and potential states at the opening and closing of the last
step, and its clock. Operations compare the live time, step count, last
interval and opening time with the values published alongside the state.
Restore requires compatible configuration and replays
the last step before installing a private copy. The unadvanced record
has no opening. Raw files use Julia serialization and archives add metadata
and a checksum. Use trusted files and the same floating-point environment.
Saving verifies the opening by replay. A new step uses the accepted
endpoint and replaces the previous opening after success.

Schema 1 used the base field transfer, schema 2 the PEC correction.
Both used the original linear particle weights. Schema 3 introduced
physical-volume weights and still rounded R before subtracting R₀.
Schema 4 retains the radial offset in the particle shape. Each historical step
replays with its own field and particle maps. Its endpoint must also
admit the current diagnostics. Saving before another accepted step
retains the old schema for that opening. Diagnostics and new steps
use the PEC correction and physical-volume particle weights. Once
the next step succeeds, both formats write schema 4. An unadvanced
record has no step to replay and can be saved immediately as schema 4.
The trajectory can differ from continuation in the old executable.

## Checks after the PEC correction

The [comparison](../benchmark/measurements/toroidal_grid_pec_2026_12_27/README.md)
keeps the [parent](../benchmark/measurements/toroidal_grid_pec_2026_12_27/parent.txt),
[revised measurements](../benchmark/measurements/toroidal_grid_pec_2026_12_27/final.txt)
and unsuccessful trials. On the same n × 4n × 4n meshes, the original
manufactured current now converges at orders 1.75 and 1.87 including
the wall. The interior orders were 1.71 and 1.85. These are absolute
volume-weighted L² errors. The last column is relative error in the
coupled axial-flow induction test.

| n | J all cells, old → new | J interior, old → new | Peak J error on first ring, old → new | Live induction, old → new |
|---:|---:|---:|---:|---:|
| 4 | 8.496 → 1.369 | 1.407 → 1.294 | 0.256 → 0.502 | 20.47% → 30.05% |
| 8 | 6.480 → 0.406 | 0.414 → 0.395 | 0.0776 → 0.160 | 6.466% → 7.689% |
| 16 | 4.681 → 0.111 | 0.111 → 0.109 | 0.0248 → 0.0471 | 1.786% → 1.834% |

At fixed resolution the first-ring peak error and the induction error
increased. Both continued to meet their refinement gates. Two additional
potential modes on unequal angular grids gave outer-ring RMS orders from
1.72 to 1.89. These tests divide the wall integral by the shell volume
before taking its square root. A smaller shell alone cannot improve the
result. In an [independent mixed mode](../benchmark/measurements/toroidal_grid_pec_2026_12_27/mixed.jl)
at R₀ = 2.75, a = 1 and μ = 1.3 the wall RMS errors were 0.164, 0.0479
and 0.0130 at n = 8, 16 and 32.

The [four flow profiles](../benchmark/measurements/toroidal_grid_pec_2026_12_27/modes.jl)
include a linear zero at the wall. Its n = 16 induction error rose from
0.606% to 0.693%. For harmonic 2 the quadratic zero gave 5.66% error
at n = 16, up from 2.15%, with order 1.41 on the last doubling. The
quartic zero improved from 2.28% to 1.74%, with order 1.88. These
[face-centred comparisons](../benchmark/measurements/toroidal_grid_pec_2026_12_27/faces.txt)
do not establish second-order induction for all flows.
On the original n = 8 study, the five-sample median step
increased from 14.83 to 16.66 ms, and allocation increased by 6,736 bytes.
Long-time stability, matched-error costs, further closure and boundary
models and distributed or device qualification remain open.

## December 27 CPU measurements before the PEC correction

The [source fingerprints](../benchmark/measurements/toroidal_grid_2026_12_27/sources.txt)
identify the working tree after `3086ee84`. Julia 1.13.5 ran with one thread
on the [Windows workstation](NVIDIA_HANDOFF.md). These measurements are
local qualification of this solver. Full P20, M035 and M036 acceptance
requires independent review, exact-revision CI and further scientific and
cost evidence.

```sh
julia --startup-file=no -t1 --project=. -O0 --check-bounds=yes test/runtests.jl meshes/curvilinear models/toroidal_hybrid_pic
julia --startup-file=no -t1 --project=. -O0 --check-bounds=yes test/runtests.jl meshes/curvilinear meshes/toroidal fields/toroidal models/toroidal models/sheared initial_conditions/toroidal io/toroidal
julia --startup-file=no -t1 --project=. --check-bounds=yes benchmark/measurements/toroidal_grid_2026_12_27/public.jl
julia --startup-file=no -t1 --project=. benchmark/toroidal_grid_hybrid.jl
julia --startup-file=no -t1 --project=. benchmark/toroidal_grid_hybrid.jl fresh-directory save
julia --startup-file=no -t1 --project=. benchmark/toroidal_grid_hybrid.jl fresh-directory load
```

The [focused run](../benchmark/measurements/toroidal_grid_2026_12_27/tests.txt)
passed 578 assertions, including the uniform vertical field sign, metric
measures, two independent virtual work identities, Hall and Lorentz signs,
axis transit, step rejection and damaged records. On a smooth segment the
2, 4 and 8 step solution differences decreased by factors 15.2 for ions
and 16.0 for magnetic flux. Both [fresh-process restores](../benchmark/measurements/toroidal_grid_2026_12_27/replay.txt)
matched all saved values after an unequal next step.
The [wider selection](../benchmark/measurements/toroidal_grid_2026_12_27/neighbors.txt)
passed 9,443 assertions including the focused tests. A separate
[public API check](../benchmark/measurements/toroidal_grid_2026_12_27/public.txt)
passed 30 assertions and checked concrete inference, unadvanced replay,
failed publication and reuse in both precisions.

For R₀ = 3.5 and a = 1.25 the [study](../benchmark/measurements/toroidal_grid_2026_12_27/study.txt)
uses n × 4n × 4n cells. The manufactured vector potential has only
Aφ = r²(1 − r²/a²) cos φ / R. The first three columns are volume-weighted
absolute L² errors against the analytic curl and double curl. The interior
excludes just the wall ring. The axis column is the largest current error
in the first ring. The live case loads one marker per cell, unit charge
density, B₀ = 0.8 and axial speed U = 0.25(1 − r²/a²)³. It compares the
actual flux change divided by area and dt with −∂z(U Bφ), using
dt = 0.001/n². The final column is a relative volume-weighted L² error.

| n | B | J all cells | J interior | J axis | Live induction |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.1100 | 8.496 | 1.407 | 0.2558 | 20.47% |
| 8 | 0.02777 | 6.480 | 0.4137 | 0.07760 | 6.466% |
| 16 | 0.006960 | 4.681 | 0.1109 | 0.02480 | 1.786% |

The wall is a significant limitation. PEC removes tangential edge values
from K and hence from its transpose. The current error including that ring
converges at only 0.39 and 0.47 order. A [trial wall correction](../benchmark/measurements/toroidal_grid_2026_12_27/rejected-wall-trial-and-small-radius-witness.txt)
reduced that error but lost the interior order and was discarded.
[Equal radial shares](../benchmark/measurements/toroidal_grid_2026_12_27/rejected-axis-weights.txt)
also failed at the axis. A constant toroidal current then receives 5/4
of the intended weight on the first ring. The area split above corrects it.
The study screens were established during development. Separate independent
tests of long-time stability, wall accuracy, timestep, mesh and marker
refinement remain open.

Five warm samples at n = 8, with 8,192 mobile markers, gave the following
medians. Peak process memory was 630,091,776 bytes during timing and
672,071,680 bytes after refinement. Setup includes loading. Each save and
restore includes validation and latest-step replay. These measurements
establish a baseline, with no paired speed claim.

| Operation | ms | Allocated bytes |
|---|---:|---:|
| Setup | 4.375 | 4,693,995 |
| Step | 12.469 | 17,137,241 |
| Diagnostics | 2.053 | 2,361,062 |
| Raw save | 32.140 | 17,989,208 |
| Raw restore | 15.946 | 19,744,769 |
| Archive save | 108.905 | 22,070,424 |
| Archive restore | 19.280 | 21,126,824 |

## Cartesian wall, clock and weighted-range checks

At `086fbe2e`, [both precisions](../benchmark/measurements/toroidal_grid_2026_12_27/admission/parent-probes.txt)
admitted an exterior ion whose rounded minor radius was just below one.
An axis marker of minimum positive charge lost its entire deposit.
Squaring before applying the mass or permeability also returned zero for
normal energies. Editing both the time and the last interval from 0.01
to 0.02 after one step let a subsequent 0.015 step save and restore at the
wrong time.

The [revised source](../benchmark/measurements/toroidal_grid_2026_12_27/admission/sources.txt)
passed all [650 focused checks](../benchmark/measurements/toroidal_grid_2026_12_27/admission/focused.txt)
and [9,515 checks in the wider selection](../benchmark/measurements/toroidal_grid_2026_12_27/admission/neighbors.txt).
These include equality in the flight bound, an immediately shorter flight,
overflowing opposite currents, rejected clock edits and unchanged files. The
[public checks and fresh-process replay](../benchmark/measurements/toroidal_grid_2026_12_27/admission/replay.txt)
also passed. The raw and archived n = 8 states written by `086fbe2e` and
by the revised solver continued to identical saved values. The raw files
matched byte for byte both before and after continuation. An older state
that relied on an incorrect wall or range decision can fail replay.

Run the same commands above and the [independent shell study](../benchmark/measurements/toroidal_grid_2026_12_27/admission/check.jl)
from the repository root.

```sh
julia --startup-file=no -t1 --project=. --check-bounds=yes benchmark/measurements/toroidal_grid_2026_12_27/admission/check.jl
julia --startup-file=no -t1 --project=. benchmark/measurements/toroidal_grid_2026_12_27/admission/check.jl
```

With [bounds enabled](../benchmark/measurements/toroidal_grid_2026_12_27/admission/bounds.txt)
and at [ordinary optimization](../benchmark/measurements/toroidal_grid_2026_12_27/admission/recovery.txt)
each run passed 4,122 checks. Of those, 4,096 compared stationary and
moving decisions against 256-bit Cartesian norms. The study also replaced
one of 8,192 weights by the smallest positive Float64. A preliminary
[whole-mesh rational replay](../benchmark/measurements/toroidal_grid_2026_12_27/admission/rejected-range.txt)
allocated 1.20 GB per step. Recovering only the affected cells with
exact product sums took a median 15.17 MB and 17.62 ms against 14.78 MB
and 14.22 ms for ordinary weights on this background-supported load.

On the original mobile-ion study, the [parent](../benchmark/measurements/toroidal_grid_2026_12_27/admission/parent.txt)
and [revised solver](../benchmark/measurements/toroidal_grid_2026_12_27/admission/candidate.txt)
reported the same refinement errors. The table gives five-sample medians
on one Julia 1.13.5 CPU thread. The two processes peaked at 663.1 and
689.1 MB including refinement. Other jobs shared the workstation, so the
timings alone cannot establish a speed gain.

| Operation | Parent ms | Revised ms | Parent bytes | Revised bytes |
|---|---:|---:|---:|---:|
| Setup | 3.045 | 3.183 | 4,694,011 | 4,695,163 |
| Step | 11.748 | 11.109 | 17,137,113 | 14,783,689 |
| Diagnostics | 2.045 | 2.077 | 2,361,110 | 2,362,246 |
| Raw save | 34.524 | 24.949 | 17,988,968 | 15,635,560 |
| Raw restore | 15.275 | 14.016 | 19,744,481 | 17,391,201 |
| Archive save | 91.219 | 76.183 | 22,070,168 | 19,716,808 |
| Archive restore | 17.584 | 15.858 | 21,126,776 | 18,773,432 |

### Why the schema 1 PEC current error approaches half order

The earlier particle containment fix left the PEC field approximation
unchanged. At the outermost cell the tangential part of Kᵀ receives only
the adjacent interior edge. Its radial share tends to 1/2. For the smooth
manufactured field above the resulting toroidal current error therefore
approaches half the wall current in magnitude. The radial component uses
the full stencil and the poloidal current vanishes in the reference.
The affected shell has thickness a/n. With R = R₀ + a cos θ, the expected
leading error is

```text
Jφ(a,θ,φ) = (12/R − 2a cos θ/R²) cos φ
√n ‖J − Jref‖₂,wall → (1/2) √(a ∫wall Jφ² dS) = 18.8992 .
```

The [independent wall check](../benchmark/measurements/toroidal_grid_2026_12_27/admission/wall_limit.jl)
integrates the squared reference current over the surface and projects
the computed Cartesian current onto all three physical directions.
For n = 4, 8, 16 and 32, the [scaled errors](../benchmark/measurements/toroidal_grid_2026_12_27/admission/wall-limit.txt)
were 16.757, 18.292, 18.719 and 18.841. The finer n = 32 case was within
0.31% of the limit. This identifies a persistent local wall bias.

```sh
# Use the historical source at 5cd17e8a to reproduce the half-order limit.
julia --startup-file=no -t1 --project=. benchmark/measurements/toroidal_grid_2026_12_27/admission/wall_limit.jl
```

Five [additional trials](../benchmark/measurements/toroidal_grid_2026_12_27/admission/rejected-transfer.txt)
added a radial second difference to the tangential transfer and its
transpose. They lowered the all-cell current error but missed the
existing 1.6 interior order gate from n = 4 to n = 8. None was adopted.
