# Guiding centres in a circular tokamak equilibrium

`ToroidalGuidingCentre` advances nonrelativistic gyrocentres in a
prescribed, static axisymmetric field. It admits both signs of particle
charge and carries the physical magnetic moment supplied by
`GyrocentreSet`. Choose a magnetized regime where the Larmor radius is
small compared with the equilibrium scales. Particles supply no charge
or current to an evolving field. Collisions, electric fields, general
flux-surface shapes and nonaxisymmetric perturbations are outside this
model.

```julia
using HybridPlasmaPIC

ions = GyrocentreSet{Float64}(1; q=1, m=1)
ions.X[1][1] = 0.4
ions.vpar[1] = 0.07
ions.mu[1] = 0.01

model = ToroidalGuidingCentre(ions; R0=3.0, a=1.0,
    toroidal_field=3.0, poloidal_strength=0.25)
step!(model, 0.01)
state = toroidal_guiding_centre_snapshot(model)
report = toroidal_guiding_centre_diagnostics(model)
save_checkpoint("tokamak-orbit.bin", model)
```

The three position arrays store `(x,z,turn)=(R-R0,Z-Z0,φ/(2π))`, with
`turn` in `[0,1)`. `Z0` locates the magnetic axis in physical
cylindrical coordinates. The simulation owns its initial populations and
the snapshot returns detached copies. The radius, charge, mass,
velocities, magnetic moment and fields use coherent units.

## Equilibrium and motion

`toroidal_field` sets the signed toroidal field at the axis, while
`poloidal_strength` is the signed coefficient `κ` in

```text
ψ = κ (x²+z²)/2
I = R0 Bφ(axis)
B = (-κ z, I, κ x)/R
```

The field is written in orthonormal `(R,φ,Z)` components. The magnitude
varies with major radius along each circular flux surface. That variation
produces the parallel mirror force and can trap particles. The field
accessor returns the analytic gradient of the magnitude and the
cylindrical curl of the unit direction `b`. The curl includes the
rotation of the cylindrical basis.

The orbit advances the first-order guiding-centre characteristics

```text
B* = B + (m v∥/q) curl b
dX/dt = [v∥ B* + (μ/q) b × grad |B|] / (b · B*)
m dv∥/dt = -μ B* · grad |B| / (b · B*)
```

The `b × grad |B|` term is the grad-B drift. The perpendicular part
of `curl b` is `b × (b · grad)b` and produces curvature drift through
`v∥ B*`. The second row is recovered by carrying axisymmetric
canonical momentum and evaluating the parallel velocity at every
stage using

```text
Pφ = q ψ + m R bφ v∥
v∥ = (Pφ-q ψ)/(m R bφ).
```

The position equations use RK4. The third rate is the physical
toroidal velocity divided by `2π R`. Velocities are reconstructed from
carried `Pφ` at the accepted endpoint. The diagnostic measures the
residual when recomputing canonical momentum from those stored
velocities, as well as weighted energy `m v∥²/2 + μ |B|` and the maximum
marker energy change from initialization. `energy_rtol`, when supplied,
rejects a candidate outside the configured relative marker energy budget.
Choose the timestep by orbit and invariant refinement, particularly near
passing and trapped boundaries. Time at each step is displayed in the
state precision and exact elapsed time is retained separately.

The wall is the strict disk `x²+z²<a²` with `R0>a`. The solver checks
all RK4 stages and confines the convex hull of the accepted cubic
interpolant to the disk. Each marker also needs an analytic
whole-domain lower bound on `b·B*`. For this field, the relative
correction to `|B|` is

```text
-κ (Pφ/q − ψ) (1 + R0/R) / [I² + κ²(x²+z²)].
```

The model requires its absolute bound over the disk to be below one
half. This conservatively keeps the guiding-centre denominator positive
throughout the supported domain.

## Turns and restart

A turn is a crossing of `Pφ-q ψ=0` on the accepted numerical
trajectory. The solver uses a cubic meridian path from the RK4 endpoints
and their velocities, with exact Bernstein subdivision to bracket the
crossings. A simple crossing exactly at the closing endpoint counts
once, and an initial turning point is excluded from the first interval.
Numbers with an error bound first show whether the parallel velocity keeps
its sign on the whole path. Only the other paths need the subdivision.
The bracket describes the numerical trajectory. Orbit refinement is
needed to infer the physical turning time. An unresolved multiple
crossing or a zero-moment marker reversal rejects the candidate.

Diagnostics contain the last step's marker turn brackets and outgoing
parallel signs, plus the cumulative counts and the latest period
interval between two turns of the same sign. A marker with no observed
turns has no measured bounce period. A large enough run to observe the
orbit is needed to distinguish trapped and passing trajectories.

The model keeps a separate copy of the accepted positions, population
data, quantities carried along the orbit, latest opening, events and
clock. Steps, snapshots, diagnostics and saves reject changes to those
values. This costs storage proportional to the marker count. Use
`init!(model)` to start a new orbit from the current populations and
discard the previous clock and history.

Raw checkpoints and checksummed archives contain the equilibrium,
particle inventory, exact elapsed clock, canonical momentum, initial
energies, and bounce histories. Restore requires the same fixed
population data and equilibrium. It reconstructs the saved latest
opening, repeats the RK4 and turn calculations, and checks the accepted
positions, velocities, invariant receipts and bracketed events. Earlier
turns must agree with the sign of the parallel speed. For a recorded
period, the implied previous turn of the same sign must precede the
intervening turn and have a bracket of the permitted width. These tests
constrain older history without reconstructing every step. Rejected
steps and failed restores leave the published particle state and clock
intact.

## Independent mirror and transit reference

Run [the orbit campaign](../benchmark/toroidal_bounce.jl) with
`julia --startup-file=no --threads=1 --project=. benchmark/toroidal_bounce.jl`.
It follows a trapped positive charge and a passing negative charge for
two poloidal periods each. Both launches start at the outer midplane
with unit mass, `μ = 1/64`, `R0 = 3`, `I = 9`, `κ = 3` and `x = 1/2`.
Their respective `(q,v∥)` are `(8,1/8)` and `(-8,1/4)`.

The reference uses parallel speed `v` as the integration variable. Energy
`H` and canonical momentum `Pφ` determine the orbit independently of the
RK4 implementation.

```text
B = (H - v²/2)/μ
u = x²+z² = 2(Pφ - I v/B)/(q κ)
s = sqrt(I² + κ² u)
R = s/B
z² = u - (R - R0)²
```

Here `curl b · grad B = 0` and `B_vector · grad B = κ s z/R³`.
On the upper arc, `v` decreases between consecutive midplane roots of
`z² = 0`. Time and toroidal angle follow by quadrature.

```text
dt = -R² [1 - κ I v (R + R0)/(q s³)] dv/(μ κ z)
I R dφ = s v dt - κ (x dz - z dx)
```

A cosine substitution regularizes the two endpoints. The 192-bit
four-point Gauss–Legendre sums on 32 and 64 panels must agree to
`1e-12 * max(1, abs(reference))` for period, turns and first mirror time.
The lower arc contributes the same elapsed time and toroidal angle.

The [first sweep](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49452689605/job/152229832110)
measured trapped-orbit errors of 0.00697, 0.000920 and 0.0000611 at
64, 128 and 256 steps per period. The first order was 2.92, below 3.5,
and even the last error exceeded the target. The refined Float64 campaign
uses 256, 512 and 1024 steps per period with the same gates. The combined
endpoint error in scaled position, parallel velocity and unwrapped
toroidal turns must converge at order 3.5–4.5. Maximum relative energy
drift and normalized mirror timing error must each fall by more than
64 between the first and last levels. All three final errors must be
below `1e-6`. Each step checks canonical momentum and each event checks
the outgoing sign and numerical bracket. The campaign also requires
rollback and retry after a rejected energy budget, and exact continuation
from both checkpoint formats at the first mirror step. These cases
leave near-separatrix motion and long-time transport open.

[The refined run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49453262336/job/152231789810)
passed both orbits. The trapped period was 257.60333, with four mirrors
over two periods and a maximum normalized timing error of 1.97 × 10⁻⁸
at the finest level. The passing orbit completed a poloidal circuit in
88.45128 with 1.00509 toroidal turns and no mirrors.

| Orbit | Order at 512 steps | Order at 1024 steps | Final orbit error | Maximum relative energy drift at 1024 steps |
| --- | ---: | ---: | ---: | ---: |
| Trapped | 4.001 | 4.007 | 2.37 × 10⁻⁷ | 9.20 × 10⁻⁹ |
| Passing | 3.903 | 3.954 | 4.15 × 10⁻⁸ | 6.99 × 10⁻¹⁰ |

## Launches close to the separatrix

The extended campaign locates the critical outer-midplane launch speed
for `q = 8` by solving for a double root of `F(v) = z²` on the inner
midplane. The derivative follows from the two invariant equations above.
The minimum occurs at a nonzero parallel speed. For a launch just below
threshold the minimum is positive and the orbit reaches both signs of
parallel velocity. Just above threshold, a root before the minimum
returns the orbit to the midplane with positive parallel velocity.

The two launch speeds differ from the critical speed by ±1/1024 of
its value. The 192-bit reference uses 2048 and 4096 quadrature panels.
The same tolerance of 10⁻¹² applies to their difference. The numerical
orbit uses 4096, 8192 and 16384 steps per period and the same order,
energy, timing and endpoint bounds as the first campaign.

For all four orbits, the additional observables are the time average
and root mean square of `(ψ − ψ₀)/ψ₀` over two periods. The reference
integrates both moments against `dt` on the invariant curve. The measured
moments use the trapezoidal rule on the computed trajectory. The larger
absolute error must decrease by more than 64 between the first and last
levels and finish below 10⁻⁶. These observables measure the radial
extent of a collisionless orbit. Turbulent transport remains open.

At the coarsest level a fresh Julia process resumes both checkpoint
formats at the first mirror of a trapped orbit or halfway through the
first passing orbit. All saved and final particle values, invariants,
clocks and bounce records must agree exactly with the uninterrupted run.

[The four-orbit run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51881243929/job/160400844789)
at `f59265e9` on Julia 1.13.5 passed the quadrature, refinement,
rollback, retry and restart checks. The critical launch speed was
0.187871497974 with parallel speed 0.004977208595 at the double root.
The trapped launch had four mirrors in two periods and a maximum
normalized timing error of 3.08 × 10⁻⁹ at 16384 steps per period.
The passing launch had no mirrors. Both error columns below use the
finest level.

| Launch speed | Period | Order at 8192 steps | Order at 16384 steps | Orbit error | Flux moment error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.187688029714, trapped | 526.02368 | 3.968 | 3.984 | 1.28 × 10⁻⁷ | 4.02 × 10⁻¹⁰ |
| 0.188054966234, passing | 262.14961 | 4.021 | 4.016 | 4.12 × 10⁻⁹ | 2.58 × 10⁻¹¹ |

## Cost of checking accepted orbits

The [paired measurement](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51880769138/job/160399347882)
ran `benchmark/model_steps.jl guiding_centre` for 1000 markers on an
AMD EPYC 9V74 with Julia 1.13.5. Both revisions produced the same
population digest and 231066-byte raw file size. The step columns give
the median elapsed time and minimum allocation of three warmed steps.
Start, save and restore are single warmed observations.

| Revision | Step (ms) | Step allocation (MB) | Start (ms) | Save (ms) | Restore (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `5643c17f` | 45.63 | 34.99 | 37.23 | 42.04 | 41.49 |
| `4fd2c23e` with accepted-state checks | 51.05 | 35.24 | 36.53 | 32.33 | 34.28 |

The checked step took about 12% longer in this pair. The run does not
establish how that cost scales with the number of markers.

The profile for `4fd2c23e` recorded 128 samples on the weighted energy
sum and 334 on the weighted change, out of 1085 in the orbit advance.
Each magnetic energy term contains a division by `R0 + x`. Different
markers can introduce different factors into the denominator of an
exact sum.

The solver now combines exact sums for equally sized groups of markers.
It keeps at most one partial report for each power of two and merges
the remaining groups from smallest to largest. The final fractions can
still grow with the marker count. The energy budget and both maxima
apply to each marker before weighting, including markers of zero weight.
Initialization reuses the same field magnitude for the canonical
momentum, reconstructed speed and initial energy.

The [next paired measurement](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51887131394/job/160419814883)
used the same 1000-marker workload and matched the population digest
`ecd0699e9ae8851` on both revisions.

| Revision | Step (ms) | Step allocation (MB) | Start (ms) | Save (ms) | Restore (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `4fd2c23e` | 52.27 | 35.24 | 58.11 | 40.23 | 39.55 |
| `d4d44898` | 37.09 | 16.63 | 23.93 | 60.40 | 30.55 |

The step used 29% less time and 53% fewer allocated bytes. The one
save took 50% longer, even though its allocation fell from 42.63 MB
to 28.41 MB. Repeated saves are needed to estimate that cost. The
[orbit comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51887131394/job/160419814700)
also passed at `d4d44898`, including both sides of the trapping boundary.

A [repeat with seven starts per revision](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51897212167/job/160452069707)
used one runner. Every run retained the same digest. The measured save
times ranged from 31.85 to 36.75 ms on `4fd2c23e` and from 22.99 to
30.93 ms on `61cd6e5b`. The slower single save did not recur.

| Revision | Median step (ms) | Median start (ms) | Median save (ms) | Median restore (ms) | Median save allocation (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `4fd2c23e` | 46.17 | 40.73 | 33.82 | 33.36 | 42.62 |
| `61cd6e5b` | 31.82 | 15.34 | 24.95 | 23.19 | 28.39 |
