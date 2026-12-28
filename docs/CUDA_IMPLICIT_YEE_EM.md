# CUDA implicit Yee electromagnetic PIC

For a uniform line with conducting end plates see the [specular cavity](CUDA_YEE_PEC_PARTICLES.md#implicit-midpoint). Its two methods use physical velocity slots.

Use `cuda_implicit_yee_em_stepper` for a periodic line with mobile
classical or relativistic species and a uniform or nodal fixed charge density. The particles,
fields, charge, current, iteration and Fourier workspaces live on one
NVIDIA device. This example excites a transverse current.

```julia
using HybridPlasmaPIC
import CUDA

n, L = 32, 16.0
p = ParticleSet{1,Float64}(64; q=-1, m=1)
load_lattice!(p, (0.0,), (L,), (64,))
fill!(p.weight, L / 64)
p.v[2] .= 0.01 .* sinpi.(2 .* p.x[1] ./ L)
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
electrons = ParticleSet{1,Float64}(map(dev, p.x), map(dev, p.v),
    dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
st = cuda_implicit_yee_em_stepper((n,), (L,), electrons;
    c=3.0, dt=0.2, background_charge=1.0)
init!(st)
step!(st)
latest = cuda_implicit_yee_em_host_diagnostics(st).latest
```

Pass one particle set or a nonempty vector in fixed species order.
Populations may be empty. The grid requires at least six cells with
`n * dx` equal to the represented `L` in exact arithmetic. The optional
`E` and `B` seeds use three distinct device vectors each, in x, y, z order.
Longitudinal B must be spatially constant. Initialization keeps the
transverse seeds and B. It reconstructs longitudinal E from charge by the
staggered Gauss inverse with prescribed `mean_electric_x`. The mean charge
and full Gauss residual must pass before publication. Initialization and
first-step replay also sum the stored longitudinal field in signed
integer bins. The stored mean must retain the sign of a nonzero bias
and agree with the prescribed value within
`atol + rtol * max(1, abs(mean_electric_x))`. A large alternating field
can otherwise erase a uniform bias while passing Gauss. Normal or zero
Float64 is required for physical storage and checked products.

## Fixed nodal charge

Pass a scalar `background_charge` for a uniform density or supply a
Float64 vector in CUDA DeviceMemory with one density per periodic
node. The constructor takes a private copy. For example, on a
neutralized electron lattice of unit density, use
`background_charge=device([1 + cospi(2j/n)/4 for j in 0:n-1])` with
a helper that places the vector in device memory. The profile has
zero current. It contributes to the initial Gauss solve and both
charge endpoints, and cancels out of the continuity equation.

With mobile particles the first occupied species starts its local
sum from the profile. With no mobile particles the solver copies
the profile directly into the device charge buffer. A host snapshot
contains a separate `fixed_charge` vector. The reader checks it
against the destination profile before replaying the latest step.
Nodal charge adds eight to the scalar schema number. The [independent
comparison](../benchmark/measurements/cuda_implicit_fixed_charge_2026_12_27/README.md)
checks the mean from unwrapped displacement, temporal order with
a self-consistent electron, mesh order with a passive marker and
restart across CUDA.jl versions.

A large pair of opposite marker deposits can erase the entire
background in an ordered floating-point sum. The solver carries an
extra word and directed bounds on the remainder across species.
It keeps the ordered sum if the error in `dx * rho` is bounded by
both the configured constraint tolerance and
`16eps(Float64) * max(1, abs(dx * rho))`. Otherwise it tests a
compensated value against the same limits. This check covers the
represented shape contributions. It uses the three midpoint electric
buffers, which are free during the two deposits. If the bounds remain
too wide, the solver revisits those nodes on the GPU using the same
sorted markers. Signed base-2²⁴ bins sum the represented terms exactly
before a single rounding. The retry uses at most 8,192 nodes at a time
(5.625 MiB of temporary digits) and admits fewer than 2³⁸ markers in
total. Out-of-range terms, unrepresentable sums and values that still
fail the tolerance check reject before publication. The [cancellation examples](../benchmark/measurements/cuda_implicit_response_2026_12_27/README.md#charge-across-species)
include a nonneutral periodic background.

## Proper velocity

With `kinematics=:relativistic`, the three stored components are **proper
velocity** p/m, as for the compatible CPU implicit Yee model. In
particular the stored norm can exceed c. Convert physical velocities
before construction. A single choice applies to every species.
The default `kinematics=:nonrelativistic` retains the original arrays,
arithmetic and restart tags. Selecting proper velocity adds four to the
schema number for each duration and path policy, giving schemas 5–8.

Write a and b for the opening and trial proper velocities. The relativistic
orbit, current and force all use

```text
γ(a) = sqrt(1 + |a|²/c²)
u = (a + b)/(γ(a) + γ(b))
b − a = dt (q/m) (Ē_orbit + u × B̄_orbit).
```

Then (b − a)⋅u = c²(γ(b) − γ(a)). The kinetic work uses the dot product
to avoid subtracting two nearby rest energies. The report key
`velocity_residual` now tests the proper velocity equation in this mode.
The term in the position equation remains the physical u. The device
scales the squared norm before computing γ and checks the represented
velocity against the subluminal bound used by the explicit CUDA mover.
An out-of-range sum, unresolved division or a velocity too close to c
rejects the entire trial. In particular an arbitrarily large proper
velocity need not yield a representable subluminal trajectory.

The [independent reference and resource study](../benchmark/measurements/cuda_implicit_proper_2026_12_27/README.md)
checks a relativistic uniform plasma mode, convergence on both path
policies, and fresh continuation for all eight schemas.

## Equations and solve

All positions, velocities and fields share integer time. For classical trial
velocities `v1`, use `u = (v0 + v1)/2`, drift by `dt * u_x`, and split a
path at each cell interface before wrapping its stencil. For each
piece, Simpson integration of the cubic nodal basis S and quadratic
face basis F gives the orbit means. A stationary path keeps its point
weights. The same means enter the electric gather and current.

For marker charge `Q = q * weight`, let `s` be the signed distance between
represented, lifted endpoint coordinates in cells. The time-integrated
current density contributed by that marker is

```text
Ix = Q s F        Iy = Q dt u_y S / dx        Iz = Q dt u_z S / dx
```

The derivative of S is the difference of neighboring faces. Thus
`dx (ρ1 - ρ0) + D⁻ Ix = 0` in exact arithmetic for those endpoints, where
D⁻ is the backward difference without division by dx. A device sort by
cell and row gives each output index a fixed summation order. Charge
uses endpoint bins, current uses opening bins. The longitudinal current
uses the represented sweep, which can differ by rounding from the
velocity-based displacement used by the CPU model.

Opposing streams can cancel after a small current has dropped out of
the ordered sum. Each current component now carries the same rounding
bounds as charge, applied to the impulse itself. The calculation uses
the free midpoint and trial electric buffers and the midpoint magnetic
buffers. A signed-bin retry handles unresolved components on at most
8,192 nodes at a time. This retry allows up to 2³⁷ markers because
an orbit through one period can reach the same index twice. The
solver repeats the transverse right-hand sides after a retry. The
[opposing-stream tests](../test/device/support/cuda_implicit_defects.jl)
compare the impulse and fields with a beam whose cancelling pairs
have been removed.

For each velocity trial, solve the entire sourced midpoint Maxwell
system with this impulse. Bars denote endpoint means, D⁺ the forward
difference, `a = dt c²/dx` and `b = dt/dx`.

```text
Ex1 = Ex0 - Ix                Bx1 = Bx0
Ey1 = Ey0 - a D⁻ Bz̄ - Iy     By1 = By0 + b D⁺ Ēz
Ez1 = Ez0 + a D⁻ Bȳ - Iz     Bz1 = Bz0 - b D⁺ Ēy
```

Eliminating transverse B gives the same positive operator on each
transverse electric midpoint. Two cuFFT transform pairs apply its inverse
`1/(1 + (dt c/dx)² sin²(π k/n))`, including DC and Nyquist. The device
then recovers the endpoints with the explicit solver's staggered curls,
forms fresh midpoint fields from those endpoints, and evaluates

```text
v1 - v0 = dt (q/m) (Ē_orbit + u × B̄_orbit).
```

Gather Ex, By and Bz on faces, Ey and Ez on nodes. Bx is constant.
The gather bounds errors from both the weighted products and their
sum before evaluating the Lorentz force. It accounts for amplification
by the kick coefficient and, for magnetic fields, the orbit speed.
An unresolved sum is corrected if its bounds permit, otherwise the
trial fails. These checks apply to the represented midpoint fields
and orbit weights. Even if two separate fields pass their relative
checks, cancellation in the magnetic products can expose the remaining
error. The solver also [propagates the field bounds through the force](../benchmark/measurements/cuda_implicit_current_2026_12_28/README.md#product-cancellation-and-conducting-intervals)
and requires the original and bounded residuals to pass. It also
[forms the midpoint directly from both endpoints](../benchmark/measurements/cuda_implicit_current_2026_12_28/README.md#force-from-endpoint-means)
with directed rounding before gathering the fields. A one-spacing
change can otherwise vanish in a rounded midpoint.

For Gauss and continuity, a trial must satisfy both the local device
test and the normalized limit used on restart. Rounding a scaled
tolerance can otherwise admit a receipt one ulp above that limit.
The solver checks both before publication, including at initialization.
It also retains the discarded parts of the field and charge differences,
the spacing products and the impulse difference. The [enclosed local
balance](../benchmark/measurements/cuda_implicit_current_2026_12_28/README.md#gauss-and-continuity-from-stored-values)
uses the lower bound on each scale to evaluate the tolerance.

By default iterate velocities by bounded Picard substitution starting at v0.
Accept the current trial only if its actual Lorentz, Ampère and Faraday
defects divided by `max(1, abs(opening component))` are each at most
`atol + rtol` (defaults `1e-13` and `1e-11`). The final unprojected Gauss
and continuity checks use `atol + rtol * scale`, with the larger of one
and the magnitudes of the two terms in each local balance as scale.
The step does not require the explicit vacuum CFL. By default every trial
must travel strictly less than half a cell. See [longer paths](#multi-cell-periodic-paths)
for the optional crossing bound. Strong magnetic fields or a
large plasma frequency can prevent Picard convergence. A failed
admission or exhausted `max_iterations` (default 48) leaves the prior
boundary intact. A zero step validates without advancing. The default
requires positive intervals to match the configured timestep.

The reported residuals use the same rounded equations as the restart
receipt. A second check on the GPU bounds both sides of each defect
with directed rounding. It retains the low parts of sums, products
and endpoint means. The inputs to this check are the represented
coefficients, gathered fields, deposited impulse and, when applicable,
the proper-velocity discrete gradient. It rounds the tolerance downward
so that a rounded-up sum of the two tolerances cannot admit a larger
defect. This catches loss of a small field between a large
curl and an opposing impulse as well as cancellation between rounded
magnetic force products. See the [tests and timings](../benchmark/measurements/cuda_implicit_response_2026_12_27/README.md#endpoint-cancellation).

### Local response preconditioner

Set `response_frequency=0` to treat magnetic rotation implicitly
inside each velocity prediction. A positive value Ω also approximates
the feedback of the current on the electric field. In a cold uniform
plasma choose the angular frequency with Ω² = Σ nₛ qₛ²/mₛ in these
normalized units. The default `nothing` retains plain Picard.

Write u for the stored velocity or proper velocity. Let g = 2 in
the classical model and γ₀ + γ₁ in the relativistic model. Freeze g,
the current orbit weights and its gathered magnetic field B. With
κ = h q/m, a = 1 + 2(hΩ/2)²/g and t = κ B/g, solve for the change δ
to the trial endpoint using the original signed Lorentz defect R.

```text
a δ − δ × t = −R
δ = −[a R + R × t + t (t ⋅ R)/a] / (a² + |t|²)
```

The force kernel rescales the three-component system before squaring.
It divides out large rotation factors before forming t. Each new trial
traces new particle paths and solves the entire Maxwell problem again.
The correction changes the predictor only. Acceptance still requires
the original Lorentz, Maxwell, Gauss and continuity gates. Large Ω can
stall the prediction and a local response cannot guarantee convergence
for nonuniform waves.

The policy adds 32 to each corresponding schema. Both Ω and its
reference coefficient belong to the fixed configuration. A different
duration recalculates the squared response, which must be positive
and normal when Ω is positive. A second step must also have a valid
first duration. The original schemas do not acquire new fields.

In the [charged circular-mode test](../benchmark/measurements/cuda_implicit_response_2026_12_27/README.md)
with 1,024 cells and 16 steps, the number of complete trials fell
from 96 to 32 at b = 0.25 and from 288 to 32 at b = 8. Both field
and particle time orders lay between 1.9579 and 2.0000. The test
includes a separate tolerance sweep, proper-velocity rotation,
restart and failed-iteration controls.

### Variable intervals

Construct with `variable_dt=true` to prescribe a different duration on
each call. For example, replace the constructor in the example above
and advance with two distinct widths.

```julia
st = cuda_implicit_yee_em_stepper((n,), (L,), electrons;
    c=3.0, dt=0.2, background_charge=1.0, variable_dt=true)
init!(st)
step!(st; dt=0.1)
step!(st)                   # uses the configured 0.2
```

Each positive call derives the kick, both Maxwell coefficients and the
Courant number from that interval before iterating. The device holds the
Fourier sine table and evaluates the Helmholtz inverse while multiplying
the modes. There is no per-step table upload. The force, current,
stopping test, signed work and replay all use this same interval. The
caller chooses each width. A failed solve leaves the preceding interval
available for a retry.

## Work and restart

The diagnostic reports normalized residuals and signed work for the
latest interval. Kinetic and field changes pair each increment with its
midpoint, including the magnetic factor c². Particle work uses the
velocity drift, path work uses the represented longitudinal sweep, and
grid work is `dx * sum(I ⋅ Ē)`. Their differences separate particle,
coordinate, assembly and field defects. The four defects telescope to
the total energy change of the accepted reductions. New runs sum all five
channels as signed base-2²⁴ integers on the device. Each report
carries `work_reduction = :signed_binary64_rows_v1`. Its five
rational values are exact sums of the represented rows and may
exceed Float64 range. The device uses 3,600 bytes of persistent
storage and supports up to 2³⁸ markers.
The Gauss and continuity kernel reports the first and last occupied
bins across the five work channels. The host receives that entire
range, including intermediate zeros. An empty range gives five zero
totals without a work array download. This check shares the
constraint status transfer.
The rationals do not recover rounding within individual rows.

An earlier completed interval has no reduction tag. Replay and
continuation of such a run preserve the historical rule. Keep the
floating reduction only when its sign matches the exact row sum and
the difference is at most `min(16eps(Float64), atol + rtol) * max(1, abs(sum))`.
A nonfinite partial sum or a failure of either test selects the exact
sum in that channel. Untagged histories may require the writer's CUDA.jl
release for bitwise replay. A damaged record or one that lost work
outside these bounds still fails. Seed records have no work and begin
with the new policy. [Two-way continuation](../benchmark/measurements/implicit_work_2026_12_28/README.md#exact-work-across-cuda-releases)
checks the new tag on CUDA.jl 6.4.1 and 6.6.0.

The state owns the bound arrays and rotates their storage after a
successful step. Do not mutate those leaves or retain them for later
steps. Ordinary advances exchange scalar reductions, occupied work
digits and seven-word Int64 status records with the host. Three
words describe the first failure, two carry residual maxima and
the other two locate active work bins or unresolved current cells. `cuda_implicit_yee_em_host_snapshot`,
`save_checkpoint` and `archive_run` explicitly download the state.
Fixed schema 1 records the configuration, phase, particles, fields, impulse,
opening endpoint and last solve receipt. Saving and loading reconstruct
the initial Gauss solve or solve the latest interval again on the device.
The first completed interval retains its initial state, so the reader
[reconstructs the opening longitudinal field](../benchmark/measurements/cuda_implicit_origin_2026_12_27/README.md)
with the configured mean before repeating that solve. In the second
variable interval the opening time equals the first duration. The reader
uses that duration to check that all first-step coefficients were
representable. At later steps it bounds the opening time by repeated
rounded additions of earlier admissible intervals, including the
field coefficients, particle kicks and optional local response.
The live check can [bound the opening directly](../benchmark/measurements/cuda_implicit_current_2026_12_28/README.md#variable-duration-check)
when half and twice the reference duration both leave the coefficients
safely inside their representable ranges.
Restore accepts different destination counts under the same configuration
and publishes only after the closing bits and receipt match. This requires
reproducible device arithmetic, cuFFT and reductions. The witness covers
one interval. Clock bounds cannot reconstruct the earlier trajectories
or the full schedule. Schemas are unchanged. If an earlier solver
lost current or a gathered field and the latest interval no longer
replays, restart from an earlier valid state.

Variable schema 2 also records the opening time, prior count and accepted
duration in `interval`. They are zero at initialization. A positive step
must advance the represented opening time to the stored closing time by
one addition. The count must advance by one and the opening time must be
reachable from zero with normal positive intervals. A plausible sum
alone cannot validate the duration. Restore replays the fields, particles,
impulse and report using that width. A schema-1 solver still reads old
schema-1 files. Each policy rejects files from the other.

## Scope and reference checks

For P18 / M034, compare the single-device periodic F14 / F31 path with
the [CPU midpoint model](IMPLICIT_YEE_EM.md) at cloud half-width `dx`.
Use normalized units `ε₀=1`, `μ₀=1/c²`, Float64 and nonrelativistic
velocities. Use the [periodic CUDA Yee](CUDA_YEE_ELECTROMAGNETIC.md)
PCS orbit polynomials, signed seam crossings and default half-cell trial limit.
Solve both polarizations with the full midpoint curl pair. Admit a solution
only after checking the actual endpoint Lorentz, Faraday and Ampère rows,
unprojected charge, Gauss and continuity. Keep the old state until all
device work and reductions succeed.

The reference cases use a uniform plasma oscillator, a Nyquist vacuum wave
above the explicit CFL, and signed particles crossing the periodic seam in
nonuniform fields. Compare the first two with their exact discrete midpoint
rotations within `1e-10` in unit-scaled rows. For the oscillator, halving the
step at fixed final time must give an error ratio between 3.8 and 4.2,
as the phase per step is `2atan(ω dt/2)`. Compare the spatially varying
particle and field endpoints with an independently solved CPU trajectory
within `1e-9` for unit-scale data and residual targets of order `1e-11`
or smaller. Check bitwise same-device latest-interval replay in raw and
archive schemas 1 through 4, rollback after rejected trials and changed-count restore.
The stepping path must use linear resident storage in particles and cells
and transfer only reductions and bounded status records to the host.

## NVIDIA measurements on December 26

The [device suite](../test/device/cuda_implicit_yee_em.jl) passed 209
assertions on Julia 1.13.5 with CUDA.jl 6.4.1 and 6.6.0. Hardware was an
NVIDIA RTX PRO 4000 Blackwell with driver 596.36 on Windows. The signed
case used nine cells of width 0.5, four negative and two positive markers,
`c=3` and `dt=0.25`. All three steps matched the CPU reference. The
vacuum Nyquist case ran at Courant number 2.625.

A separate run on CUDA.jl 6.4.1 used 256 cells of width 0.5 and 4096
electrons at uniform subcell centers with weight 1/32, unit mass, unit
background charge and initial velocity (1/16, −1/8, 1/4). The initial
fields were zero. With `dt=0.2`, `c=3`, `rtol=1e-12` and default absolute
tolerance, the maximum discrepancies from the midpoint rotation after ten
steps were 3.88e-13 in velocity and 2.60e-13 in electric field. The last
step took seven trials. Its normalized Gauss and continuity residuals were
2.05e-16 and 2.38e-16. A fresh Julia process restored each format into a
256-marker destination and reproduced the complete step-11 snapshot
bitwise. The data were deterministic with archive seed zero.

These synchronized `CUDA.@timed` samples in milliseconds used a shared
machine. All operations ran once before timing. The final two columns
give median allocated bytes per call, excluding library and driver
storage outside the tracked allocators.

| Operation | Warm samples (ms) | Host bytes | CUDA bytes |
| --- | --- | ---: | ---: |
| Setup and initialize | 5.989, 6.013, 5.419 | 350047 | 1353832 |
| Steps 2–10 | 21.672, 19.795, 18.664, 17.017, 17.448, 16.582, 17.759, 19.631, 19.724 | 369528 | 784 |
| Diagnostics | 3.095, 3.198, 2.699 | 69432 | 48 |
| Raw save | 44.764, 42.185, 40.201 | 973928 | 1520480 |
| Raw load | 21.199, 20.543, 19.162 | 836769 | 1520432 |
| Archive save | 101.270, 157.437, 92.977 | 2077176 | 1520480 |
| Archive load | 20.980, 20.729, 22.503 | 1223560 | 1520432 |

## Charged transverse waves

Run [the independent wave experiment](../benchmark/cuda_implicit_wave.jl)
using the same Julia project as the physical tests. It uses unit plasma
frequency, one stationary node load per cell, unit background, L = 8,
c = 2 and A = 1/8. For each sign σ = ±1 the transverse electric field
starts at A times (cos(kx), σ sin(kx)), with k = 2π/L. All velocities
and the magnetic field start at zero. The face field at x + dx/2 has
the same spatial form at its own location. Gathering it back to a node
preserves its direction, parallel to the particle velocity. Hence
the longitudinal Lorentz force vanishes throughout the exact solution.

Let K = 2 sin(k dx/2)/dx and S = (2 + cos(k dx))/3. Each of the cubic
gather and scatter introduces one factor S. The squared frequency is
ω² = c² K² + S². The electric, magnetic and velocity amplitudes after
m steps are A cos(θ), σ K a and −S a, with a = A sin(θ)/ω and
θ = 2m atan(ω dt/2). The time reference uses θ = ωt. The continuum
reference also replaces K by k and S by one.

At t = 1 on both CUDA.jl versions, the [measured component errors](../benchmark/measurements/cuda_implicit_2026_12_26/wave.txt)
against the fully discrete amplitudes were at most 7.00 × 10⁻¹³.
Both signs passed 70 assertions each, including the final deposited
impulse, Gauss and continuity constraints, energy, and absence of
longitudinal displacement. Orders were required to lie between 1.9 and 2.1.

| Refinement | Electric | Magnetic | Particle velocity |
| --- | ---: | ---: | ---: |
| 32 cells, 8 → 16 → 32 steps | 1.993, 1.998 | 1.976, 1.994 | 1.976, 1.994 |
| 16 → 32 → 64 cells and steps together | 1.989, 1.997 | 1.943, 1.986 | 2.074, 2.020 |

## Cost at a common physical error target

On the [periodic transverse wave](../benchmark/measurements/cuda_implicit_equal_error_2026_12_27/README.md),
both solvers had to reach time 1 within 0.002 in phase and normalized
amplitude against the continuum and against the time-continuous grid
solution. This test selects powers of two for the step count. At 64
cells explicit Boris with the per-particle certificate took 32 steps
and finished 2.87–3.16 times faster than implicit midpoint with the
same step count. At 1,024 cells the Courant limit required 512 explicit
steps. The implicit solver took 32 steps at Courant number 8, with 128
field trials in all, and finished 4.92–5.16 times faster. The explicit
run had smaller continuum error on both grids. The comparison covers
CUDA.jl 6.4.1 and 6.6.0 on a single RTX PRO 4000 and excludes setup and
final output. Other loadings can change the iteration count and cost.

## Implicit step cost

Pass `--cost` to the same driver. It repeats the negative-sign wave
every 16 cells at dx = 1/2 with 16 equal-weight markers per node and
dt = 1/8. Each run warms three times, times the next 15 synchronized
steps and traces step 19 with CUPTI. The final fields and velocities
must agree with the discrete solution to 10⁻¹⁰. Six iterations were
needed at both sizes. The solver now swaps the private velocity buffers
between trials. The mesh-only field solve keeps its first error through
both transforms and the endpoint curls. It checks that status before
the particle gather. An underflowing curl masked by a normal electric
field tests failure and rollback. The expanded device suite passed
213 assertions on CUDA.jl 6.4.1 and 6.6.0.

The table compares [9fd2d8aa](../benchmark/measurements/cuda_implicit_2026_12_26/before.txt)
with the [changed solver](../benchmark/measurements/cuda_implicit_2026_12_26/after.txt)
on CUDA.jl 6.4.1. The machine ran concurrent tests. Times are descriptive
and include the host portion of the solve. All wave error and order
records matched the baseline exactly on both versions.

| Cells × markers | Median ms | Median host bytes | Device copy bytes | CUDA pool high water, bytes |
| --- | ---: | ---: | ---: | ---: |
| 256 × 4,096 | 14.267 → 12.086 | 342,632 → 319,304 | 589,824 → 98,304 | 1,364,440 both |
| 4,096 × 65,536 | 31.635 → 14.220 | 464,120 → 440,104 | 9,437,184 → 1,572,864 | 21,775,480 both |

Each device-to-host trace fell from 131 to 71 transfers (2,584 to
1,144 bytes). Only 35 eight-byte values and 36 three-word status
records returned. Each step sent one eight-byte value to the device.
In that revision three internal copies seeded the first trial velocity.
CUDA allocations stayed at 712 and 7,720 bytes per step respectively.
The memory pool reserved 32 MiB in all four traces. Its high water
covers the timed steps and excludes driver and external library storage.
Process peak including compilation increased from 1.618 to 1.645 GB.

These results cover one GPU. Additional tests below cover longer
paths and proper velocity. The [PEC solver](CUDA_YEE_PEC_PARTICLES.md#implicit-midpoint)
also supports subcycled reflected orbits and
[prescribed macro intervals](CUDA_YEE_PEC_PARTICLES.md#prescribed-intervals). Wider clouds, higher
dimensions, Metal and distributed ownership of this discretization
require separate work. P18 and M034 remain open.

### Reducing residuals with the status check

The [December 27 comparison](../benchmark/measurements/cuda_implicit_norms_2026_12_27/README.md)
repeated this wave from `ee576580`. The two extra Int64 words in the
status buffer hold maxima. Absolute finite Float64 values have the same
ordering as their nonnegative bit patterns, including subnormal values.
The reduction checks finiteness and keeps the original error words.
Each species contributes to the same velocity norm. Separate pairs
cover the right-hand sides, Maxwell residuals and charge constraints.
A rejected orbit writes a zero scratch row so the ordered deposit can
finish safely. The trial fails before either transform. The first
velocity trial reads the opening state. Only a first-trial acceptance
copies it to the separate endpoint.

The six-trial wave needed 35 downloads totaling 1,048 bytes and no
internal copies. At 4,096 cells CUDA allocations fell from 7,720 to
2,536 bytes per step. The two final process medians were 15.229
and 14.497 ms with a 21.428 ms baseline between them. The fastest
earlier baseline was 13.406 ms. The transfer savings reproduced under
shared load. The timing ranges overlap.

The [fixed-clock mesh comparison](../benchmark/measurements/implicit_wave_2026_12_28/README.md#charged-periodic-waves)
measures the same charged mode in both polarizations at 16, 32 and
64 cells. Holding 16 steps fixed gave electric, magnetic and velocity
orders of 1.9475–2.0557 on both CUDA releases.

## Separating particle loading from time and mesh errors

[The loading driver](../benchmark/cuda_implicit_loading.jl) fixes the
eight-cell mesh at dx = 1 and advances the charged helical wave by
one midpoint step h = 1/4. Every layer of eight electrons is translated
by zero or half a cell. The transverse magnetic gather has the same phase
as the velocity at either offset. Axial forces vanish and density stays
uniform. This isolates transverse particle quadrature while retaining
both Maxwell curls and the current in the nonlinear solve.

Write θ = 2π/8. Summing the four cubic weights gives S₀ = (2 + cos θ)/3
and S½ = (23 cos(θ/2) + cos(3θ/2))/24. For a fraction f of displaced
layers the squared frequency is c²k² + R, with k = 2 sin(θ/2) and
R = (1 − f) S₀² + f S½². The two shape factors arise from the electric
gather and the adjoint current. Eliminating the midpoint rotation gives
an independent estimate from a single electric sample at the origin,

```text
R_measured = (4/h²) (E₀ − E₁) / (E₀ + E₁) − c²k².
```

The driver checks both polarizations, every transverse field, the current
impulses and marker endpoints within 10⁻¹⁰. It also checks the work defect,
Gauss and continuity within 10⁻¹¹. Against the equal-mixture target, the
excess of one half-cell layer in P = 3, 9, 27, 81 gives an absolute error
σ/P where σ = |S₀² − S½²|/2. Each measured order differed from one by
less than 1.5 × 10⁻⁷. Next, sample a fair coin for each of P layers,
with 64 fixed seeds. The variance is σ²/P. The binomial fourth moment
gives the standard error of the sample mean square as
(σ²/P) √((2 − 2/P)/64).

| P layers | Predicted RMS | Observed RMS |
|---:|---:|---:|
| 4 | 4.6862 × 10⁻⁴ | 4.2240 × 10⁻⁴ |
| 16 | 2.3431 × 10⁻⁴ | 2.0502 × 10⁻⁴ |
| 64 | 1.1715 × 10⁻⁴ | 1.0458 × 10⁻⁴ |
| 256 | 5.8577 × 10⁻⁵ | 5.3062 × 10⁻⁵ |

The endpoint exponent was 0.4988 on each branch. All mean and mean-square
estimates were within four standard errors. The 512 seeded responses
differed from the result for their actual f by at most 2.82 × 10⁻¹².
Each physical run passed 6,296 assertions. The warm branch, including
setup, diagnostics and snapshots for 261 solutions, took 6.43 s and
192.77 MB of cumulative host allocations on [CUDA.jl 6.4.1](../benchmark/measurements/cuda_implicit_2026_12_26/loading641.txt)
and 5.74 s and 133.13 MB on [6.6.0](../benchmark/measurements/cuda_implicit_2026_12_26/loading660.txt).
These shared-machine runs used Julia 1.13.5 and one RTX PRO 4000.
The samples describe independent layer offsets. They say nothing about
density noise from fully independent positions or long-time heating.

## Historical continuation in another process

Run [the restart driver](../benchmark/cuda_implicit_restart.jl)
with `write DIRECTORY` using `76ca8a14` and CUDA.jl 6.4.1, then
`read DIRECTORY` in a new process using `08fab647` and CUDA.jl 6.6.0.
Both used Julia 1.13.5 and the same RTX PRO 4000. The signed seam case
has four electrons, one with zero weight, and two doubly charged ions.
At steps 0, 1 and 2 the writer saved schema 1 raw and run-archive
records. Each reader began with two empty populations. All six restored
states and their next steps matched the writer bit for bit, apart from
reader runtime provenance. This includes impulse, opening particles,
both fields, work and iteration history. The 30 checks passed. Maximum
Gauss and continuity defects on continuation were below 4.86 × 10⁻¹⁷
and 4.52 × 10⁻¹⁷, respectively. This comparison covers two CUDA
runtimes on one card. A different GPU or decomposition remains untested.

## Variable interval verification

The [CUDA.jl 6.4.1](../benchmark/measurements/cuda_implicit_intervals_2026_12_27/ivy1-641.txt)
and [6.6.0](../benchmark/measurements/cuda_implicit_intervals_2026_12_27/ivy1-6.txt) tests each passed
555 assertions on the workstation. The charged oscillator used m pairs
of intervals 1/(4m) and 3/(4m) with m = 2, 4, 8, 16. The phase at unit
time is the sum of the midpoint angles `2 atan(h/2)`. Orders against
the continuous oscillator were 1.986, 1.996 and 1.999. A separate
two-species seam crossing agreed with the CPU triangular-cloud model
on all five intervals, including h = 1/12. Exhausting the velocity
iteration budget after a smaller accepted step preserved the complete
snapshot and the following small step succeeded.

The [writer](../benchmark/measurements/cuda_implicit_intervals_2026_12_27/ivyvar1-write.txt)
on CUDA.jl 6.4.1 saved the initialized state, the first step at 1/4 and
the next step at 1/12. A separate [reader](../benchmark/measurements/cuda_implicit_intervals_2026_12_27/ivyvar1-read.txt)
on CUDA.jl 6.6.0 restored each file and continued, ending at 11/24 after
the final step of 1/8. All 30 raw and archive checks passed, including
exact endpoint and receipt equality apart from runtime provenance.
The [earlier fixed files](../benchmark/measurements/cuda_implicit_intervals_2026_12_27/ivyfix1-read.txt)
passed all 30 checks as well. Repeat with
`HPIC_CUDA_IMPLICIT_VARIABLE=1` and `benchmark/cuda_implicit_restart.jl`
in write and read mode, with a new directory.

### Measured cost of changing intervals

The [driver](../benchmark/cuda_implicit_wave.jl) uses 16 markers per cell
and the negative-sign transverse plasma wave. Both fields and particle
velocities must agree with the independently accumulated phase within
10⁻¹⁰. It also checks the complete restored endpoints. The
[fixed-only parent at `c1767ce2`](../benchmark/measurements/cuda_implicit_intervals_2026_12_27/ivcost1-iv-before641.txt)
passed 100 checks with `--fixed-cost`. The
[three policies](../benchmark/measurements/cuda_implicit_intervals_2026_12_27/ivcost1-cuda641.txt)
passed 300 with `--interval-cost`. Both used one Julia thread and
CUDA.jl 6.4.1. After a warmup, the candidate reversed policy order on
alternate repeats. Times in ms are the medians of four run medians,
each from 15 synchronized steps and three calls per other operation.

| Cells | Policy | Setup | Step | Diagnostics | Raw save / load | Archive / resume | Host bytes per step |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | Parent | 3.039 | 10.798 | 2.103 | 28.599 / 12.928 | 76.874 / 13.408 | 319,128 |
| 256 | Fixed | 2.993 | 10.851 | 1.873 | 27.910 / 13.176 | 80.422 / 14.430 | 319,528 |
| 256 | Variable, h = 1/8 | 3.262 | 11.178 | 1.988 | 27.908 / 12.541 | 80.681 / 14.054 | 324,584 |
| 256 | Alternating 1/16, 3/16 | 2.900 | 10.312 | 2.157 | 29.369 / 14.229 | 79.238 / 14.504 | 324,584 |
| 4,096 | Parent | 4.841 | 14.449 | 2.472 | 36.721 / 19.790 | 103.037 / 32.543 | 440,120 |
| 4,096 | Fixed | 4.628 | 13.989 | 2.296 | 35.850 / 18.843 | 108.246 / 32.316 | 440,520 |
| 4,096 | Variable, h = 1/8 | 5.104 | 13.757 | 2.480 | 35.965 / 19.428 | 107.041 / 33.301 | 445,576 |
| 4,096 | Alternating 1/16, 3/16 | 4.717 | 13.879 | 2.637 | 37.935 / 21.025 | 109.298 / 34.859 | 445,576 |

The fixed solver allocated 400 more host bytes per step than its parent.
Changing the width added a further 5,056 bytes. Process peaks, including
compilation, were 1.820 and 1.848 GB. CUPTI saw identical transfers for
fixed and variable modes at h = 1/8. At h = 1/16 in the alternating run
the shorter solve downloaded 1,024 bytes and uploaded eight. The two
schedules advance through different intermediate states.

A [later coefficient comparison](../benchmark/measurements/cuda_implicit_coefficients_2026_12_27/README.md)
reuses the reference interval and safely scales coefficients for changes
by a power of two. Other changes retain exact rational evaluation.
At h = 1/8 this reduced median host allocation by 4,288 bytes per
variable step at both sizes. The fixed policy and checkpoint layouts
are unchanged. Full step times varied under concurrent load.

## Multiple periodic turns

Set `max_periods=P` with integer P greater than one and leave
`max_crossings` at zero. The bound is P complete periods per trial
in either direction. The product nP must fit the device cell index
limit. A failed trial rejects the step. This option does not divide
the interval into separate field advances.

For a flight longer than L, reduce the signed longitudinal distance
by the nearest integer number of periods with a fused multiply-add.
Then add the remaining distance to the starting coordinate. A whole
number of turns returns to the exact starting point. The impulse and
particle work still include the complete lifted distance. The sign of
the remainder at the limit distinguishes an overrun even when the
quotient rounds to P.

For a trajectory crossing C > n interfaces, the two end cuts enclose
C − 1 whole cells. Every n consecutive whole cells add one integrated
basis weight to every periodic node and face before normalization.
Sum these groups analytically, then evaluate the two cuts and the
remaining cells. At most two of the remaining contributions reach
any one node. Both current deposition and Lorentz interpolation use
the same folded weights. The ordered deposition scans at most 2n + 4
opening bins per output cell, independently of P. Storage remains
linear in particles and cells.

Schemas 19 and 20 cover classical fixed and variable intervals, 23 and
24 store proper momenta, and 27, 28, 31 and 32 add fixed nodal charge
in the same order. The reader checks the saved budget and repeats
the closing solve. The [physical study](../benchmark/measurements/cuda_implicit_turns_2026_12_27/README.md)
covers 65,536 whole turns in both directions, an independent
piecewise Gauss quadrature and a cold beam with temporal orders
1.994–2.000. Fresh readers continued all eight schemas across CUDA.jl
versions. The smaller `max_crossings` policy below retains its
one-period bound and original record format.

## Multi-cell periodic paths

Select `max_crossings = K` with an integer 1 ≤ K ≤ n. A trial may
cross at most K cell interfaces and travel at most L in either direction.
The default zero keeps the strict half-cell admission and original
kernels. Each nonlinear iterate must satisfy the active policy. Raising
the bound permits longer trajectories but does not ensure convergence
of the coupled Picard solve.

Lift the periodic endpoint with its winding number, then integrate in
order of increasing coordinate. Reversing the path changes the sign of
the longitudinal sweep. Store the two partial cell integrals and count
the whole intervening cells. Simpson integration gives the averages on
the two cuts. The whole-cell integrals of the ordered PCS nodes are
(1,11,11,1)/24, and those of the faces are (1,4,1)/6. At a given offset,
only the whole cells whose stencils reach that offset contribute.
The same weights are used in the Lorentz gather and the integrated
current. A whole turn has a nonzero longitudinal impulse even though
the endpoint charge equals the opening charge.

Each output cell visits the opening bins at offsets −K−1 through K+2
in order. Distinct offsets can map to the same cell. Keep each of
these periodic images. Sorting retains the marker order per bin. The
workspace grows linearly with cells and particles and does not depend
on K. The current visits O((n + particles) × (K + 1)) entries per
iteration. Choosing K = n can therefore be expensive.

Fixed and variable multi-cell checkpoints use schemas 3 and 4. Both
bind K and replay the accepted interval. A different bound or a
short-path solver rejects the file. The tests also corrupt the impulse,
exercise both seam directions, and require rejection without any
change to the published state when the drift or count exceeds its bound.
For fresh-process checks set `HPIC_CUDA_IMPLICIT_MULTICELL=1` with the
[restart driver](../benchmark/cuda_implicit_restart.jl). Use
`HPIC_CUDA_IMPLICIT_VARIABLE=1` for the variable run in a separate
directory.

### Verification on the RTX PRO 4000

The [physical suite](../test/device/cuda_implicit_yee_em.jl) passed 770
checks per CUDA version. The new 215 include a two-sign charged CPU
comparison using both transverse polarizations and the full work
balance. Another 60 checks read the two policies with CUDA.jl 6.6.0
after writing with 6.4.1. Both checkpoint and archive restores with
different counts matched the saved state and the next step exactly
apart from reader provenance.

The [independent driver](../benchmark/cuda_implicit_multicell.jl) passed
52 checks per runtime. It integrates the cardinal polynomials directly
using two-point Gauss quadrature between consecutive integer knots.
All three current components agreed within 8.33 × 10⁻¹⁷ on six and
nine cells, including trajectories that cross as many interfaces as
there are cells, overlapping periodic images and a two-species plasma.

For a neutralized cold beam with speed ±8, c = 16 and dx = 1/8,
the continuum solution has E = v₀ sin(t) and v = v₀ cos(t). At t = 1
the electric field error decreased at orders 1.994–2.000 over 4, 8,
16 and 32 steps. The largest discrepancy from the analytic midpoint
phase was below 4.01 × 10⁻¹² in position, speed and field. The first
run with the default nonlinear tolerances missed the energy check
per unit length at h = 1/4, giving 1.15 × 10⁻¹⁰ against 10⁻¹⁰.
Tightening the solve to `atol=5e-14, rtol=1e-13` brought the maximum
below 3.48 × 10⁻¹² with the original check unchanged. The solver
defaults are unchanged. The [cost samples](../benchmark/measurements/cuda_implicit_multicell_2026_12_27/README.md)
use the tighter solve as well.
