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
The particle shape uses r = hypot(hypot(x,y) − R₀,z), θ = atan(z,R − R₀)
and φ = atan(y,x). Both angles wrap. The magnetic axis is the whole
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
The θ edges use equal radial shares. For φ edges at b Δr the inner share
of the dual meridional annulus is
[b² − (b−1/2)²]/(2b), and the outer share is its complement.
The single axial φ edge takes the mean over the first ring. Wall
tangential integrals vanish. The same entries implement Kᵀ, with one
summed contribution at the axis. The physical B used for forces comes
from averaging the opposing face values Φ/S in each coordinate and
rotating to Cartesian components at the cell centre. The first ring uses
only its outer radial face for Bᵣ.

The [particle weights](../src/coupling/toroidal_grid_particles.jl) S_cp
are trilinear between cell centres, constant in r in the outer half cell.
Inside the first half cell the angular stencil is mixed with a uniform
poloidal ring of weight 1 − 2r/Δr, so the limit at the axis is unique.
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

### Range of moments and energy

If a charge or current product approaches underflow or a partial sum
overflows, the solver recomputes the affected cells from every contributing
marker. It sums the represented products w S and w S v exactly, then applies
q/V before rounding. Positive cell charge that would give zero stored
density is rejected, even with background charge. The shape coefficients
themselves use grid precision.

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
diagnostics are built before publication. [Schema 1](../src/io/toroidal_hybrid_checkpoint.jl)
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

## December 27 CPU measurements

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

### Why the PEC current error approaches half order

The particle containment fix leaves the PEC field approximation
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
julia --startup-file=no -t1 --project=. benchmark/measurements/toroidal_grid_2026_12_27/admission/wall_limit.jl
```

Five [additional trials](../benchmark/measurements/toroidal_grid_2026_12_27/admission/rejected-transfer.txt)
added a radial second difference to the tangential transfer and its
transpose. They lowered the all-cell current error but missed the
existing 1.6 interior order gate from n = 4 to n = 8. None was adopted.
