# Cartesian implicit electromagnetic PIC on one NVIDIA GPU

Use `cuda_implicit_empic` for a periodic, collocated spectral mesh in
one to three dimensions with three velocity components. Every axis
must have an odd number of nodes, at least three. The [staggered
line solver](CUDA_IMPLICIT_YEE_EM.md) uses separate fields, particle
clocks and files. The [distributed spectral solver](DISTRIBUTED_IMPLICIT_EM.md)
runs on CPU pencils.

## A uniform transverse oscillation

The positive background cancels the negative charge. With one unit
marker at each node and a uniform velocity of 1/8 in the second
direction, the mean electric field and the velocity rotate into one
another at unit plasma frequency.

```julia
using HybridPlasmaPIC
import CUDA
CUDA.allowscalar(false)
n = (5, 3)
p = ParticleSet{2,Float32}(prod(n); q = -1, m = 1)
for (i, I) in enumerate(CartesianIndices(n))
    p.x[1][i], p.x[2][i] = I[1] - 1, I[2] - 1
    p.weight[i] = 1
    p.v[2][i] = 1/8
end
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
electrons = ParticleSet{2,Float32}(map(dev, p.x), map(dev, p.v),
    dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
st = cuda_implicit_empic(n, Float32.(n), electrons;
    dt = 1/8, c = 2, background_charge = 1)
init!(st)
step!(st)
d = cuda_implicit_em_host_diagnostics(st)
s = cuda_implicit_em_host_snapshot(st)
```

Supply a single resident particle set or a vector. All leaves must
use CUDA device memory, the same context and the precision of the
domain lengths. Use a Boolean sequence for `mobile`. A stationary
population contributes charge only. Mobile neutral markers drift
without a force or a contribution to either work sum at the markers.
The predictor preserves the earlier arithmetic for negative zero
velocities so their signs replay exactly. A charged tracer with zero
weight still responds to the fields. Optional `E` and `B` seeds each
contain three device arrays of the grid shape. Initialization projects
the fields onto the charge and divergence constraints, preserving the
mean modes. A nonzero mean charge beyond the absolute Gauss tolerance
fails this check. CIC, TSC and PCS are available.

If every mobile population is empty or neutral, substeps reuse the
verified charge density. The boundary rejects any nonzero raw or
corrected current, change of charge, or nonzero marker or current
work. Neutral particles still drift. See the [stationary charge
and free drift checks](../benchmark/measurements/cuda_implicit_precision_2026_12_30/README.md#stationary-charge-and-free-drift).

## Prescribing the interval

The default stepper accepts its configured duration or zero. To
prescribe a different duration on each call, construct the stepper
with `variable_dt=true`. The original `dt` remains the default.

```julia
rows = ParticleSet{2,Float32}(map(dev, p.x), map(dev, p.v),
    dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
variable = cuda_implicit_empic(n, Float32.(n), rows;
    dt = 1/8, variable_dt = true, c = 2, background_charge = 1)
init!(variable)
step!(variable; dt = 1//10)
step!(variable; dt = 3//16)
history = cuda_implicit_em_host_diagnostics(variable).interval
```

Use a separate particle set for concurrent solvers. The interval
records `start`, `prior` and `dt`. They are the opening time, opening
step number and represented duration. Each positive interval must
advance the clock and respect both the duration and half-kick bounds.
The solver recalculates the response using the new half kicks and
unchanged inventory. Zero checks the live state and leaves its last
interval intact. The caller selects the sequence. The solver does
not estimate a local time error.

## Common particle and field substeps

Set `n_sub` to a positive integer to solve the full coupled midpoint
system several times in each call. For example, `dt = 1/8, n_sub = 3`
runs three solves of duration `T(1/8) / 3`. With `variable_dt=true`
the same count applies to each prescribed interval. The duration and
half-kick bounds apply to the represented substep, and the full interval
must also lie in the admitted duration range. Each solve has its own
iteration budget, deposits the charge and both currents, checks the
residuals and computes the signed work. Every solve uses the same GPU.
The default `n_sub=1` keeps the original schedule and file formats.

The clock adds each substep in grid precision. The counter increases
once per completed positive call. A failed solve, including the final
one, preserves the last published state and its replay data. The
diagnostics for `n_sub > 1` include the full `interval`, `n_sub` and
`substep_dt`. The currents, `latest`, work defects and snapshot
`opening` describe only the final substep. Its midpoint is half a
substep before the closing time. To obtain work for every substep,
advance one solve per call.

## Equations and stopping tests

The [nonlinear cold-sheet study](../benchmark/measurements/implicit_clouds_2026_12_29/sheets/README.md)
checks both currents, the mean field, charge and work against a dense
midpoint solve. On one NVIDIA device, the Float64 time orders were
1.950–2.090. The mesh orders including held-out density were 1.897–2.013.
Both CUDA.jl releases passed all 5,103 checks including raw continuation.
These are periodic, nonrelativistic results for CIC, TSC and PCS.

The accepted state holds synchronized positions, velocities and
fields. For each positive interval h the velocity trial gives a mean
velocity and thus both the midpoint and the final positions. Each
position starts from the opening coordinate. Both precisions carry
a Float64 remainder through the periodic seam. The Float32 path
uses the [same drift and validation](../benchmark/measurements/cuda_cartesian_turns_2026_12_27/midpoints/README.md)
as Cartesian electrostatic PIC at both drift points. In Float64 the
drift includes the rounding error of the velocity product. The current uses the
midpoint cloud and velocity. The new charge uses the endpoint cloud.
Signed integer bins sum the represented contributions before rounding
to the grid precision. For exact replay, all schemas round the compensated
cell coordinate to Float64 before subtracting the shape origin. A
displacement below that spacing can remain in the position remainder
without affecting the cloud. A positive [cubic tail](CUDA_CARTESIAN_HYBRID.md#tensor-weights-close-to-underflow)
outside the normal Float64 range rejects a charged row. Neutral
tracers can still drift at these positions.

For each nonzero wave vector k the longitudinal current is
`i k (ρ₁ − ρ₀) / (h |k|²)`. The transverse raw current and the raw
mean current remain. The solver takes the density difference before
the forward transform and carries the subtraction remainder through
a separate transform. The two parts have independent masks for
directions of constant charge change. This preserves an orthogonal
signal when the larger difference rounds to a constant along its
axis. The nine electric, magnetic and raw current components use
signed integer bins for the mean mode. New runs divide the bin sum
by the node count before rounding.
This avoids losing a small mean between large opposite terms.
The solver advances those means in physical units and adds them
back after the inverse transform. This avoids a multiply and divide
by the grid size that could erase a one-spacing difference.
Faraday and Ampère use the arithmetic means of
the two magnetic and electric fields. Eliminating the magnetic field
on each transverse mode gives the denominator
`1 + h² c² |k|² / 4`. The endpoint longitudinal electric field follows
from Gauss's law. The solver uses batched ComplexF64 cuFFT transforms
in both precisions. If a field is constant along every line parallel
to one axis, its spectrum on all nonzero frequencies of that axis
vanishes exactly. The solver verifies equality on the device before
enforcing this identity.

A Boris kick at the gathered midpoint fields predicts the next
velocity. For motion parallel to a coordinate-aligned magnetic
field, the solver rounds the full electric impulse once along that
axis. For a uniform electric oscillation the frequency satisfies
ω² = Σ nₛ qₛ² / mₛ over mobile species. The solver sums each population's
weights in signed bins at initialization and restore to obtain its
mean number density nₛ. It scales the proposed velocity change by
`1 / (1 + min((hω/2)², 1))`, using the represented half-kicks.

The stepper keeps the trial that supplied the accepted current.
It checks both the difference from the full prediction and the
integrated Lorentz equation on that trial. Once the predictor
passes, an independent gather forms a directed rounding enclosure
from the two stored endpoints and the individual axis weights.
A [sub-spacing field change](../benchmark/measurements/cuda_implicit_em_2026_12_28/README.md#a-half-spacing-in-the-lorentz-equation)
can otherwise disappear from the rounded midpoint and give a large
impulse error. This additional acceptance check preserves the
existing velocity receipt for the predictor. A fresh transform of the
stored field endpoints and current checks the Maxwell equations. The
curl calculation subtracts the first node's midpoint before rounding
each input. Differencing compensated sums retains small changes on a
strong uniform field without changing its derivative.

A transverse level can vary from one grid line to the next. A global
shift can then erase a small difference on another line, and the
transform can mix the scales even when that difference survives.
If a midpoint component varies along multiple axes, or the shifted
samples coincide despite a change in either transverse endpoint,
the solver checks both curls again. Each of the twelve partial
derivatives uses its own input, relative to the first midpoint on
that line. The extra transform pair reuses the existing device
buffers. These residuals must meet the same Maxwell tolerance.
When both evaluations pass, the original report survives for replay.
An older file with an excessive line-centered residual can fail to load.

A nearly uniform endpoint can hide a longitudinal perturbation in the
transform. [Direct divergence checks](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/README.md)
cover this case. Each component contributes to the divergence only
through its own axis. A [different offset on each parallel line](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/README.md)
therefore has zero derivative. At zero duration the solver reuses
the six curl inputs to subtract the first sample of each eligible line.
Every sample on that line must be within √ε in relative terms of its
first value, or both values must be that close to the global first
value. This ensures exact subtraction. In two or three dimensions
the solver uses the idle deposition bins to record a [separate decision](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/divergence/README.md)
for each line. A pulse on a weak line can then retain its original
samples while the transform discards a large offset on another line.

At positive duration, a component of E, B or J varying along its
own axis triggers a second divergence check if any line may qualify.
[Strong uniform currents](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/current/README.md)
can mask local charge errors in the transform. The second check
subtracts each eligible line offset before transforming the samples.
It retains the original opening charge, closing charge and duration
in the continuity equation. The device copies the eight-byte variation
mask into the unused mean buffer. The extra transform pair and
72-byte status read cover all three divergences together.

The centered Gauss, magnetic divergence and continuity results
must pass the same absolute threshold. Removing the offsets
can recover a valid endpoint whose uncentered transform exceeded
that threshold. [Independent differentiation](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/current/interval/README.md)
recovered 446 valid steps out of 2,880 trials on each CUDA version.
When both checks agree on admission,
the original report survives for replay. Earlier files that violate
a centered constraint can fail to load.

Directed rounding bounds residual arithmetic on the represented
data. For Ampère's law, a fused multiply-add recovers the part lost
when squaring the light speed. The check includes this term whenever
the square is inexact. The report retains the earlier value if both
bounds pass. An earlier file can fail replay if the full product
violates the tolerance.
Transform error and uncertainty in the input data lie outside
these bounds. The absolute maxima of the velocity and the two
integrated Maxwell residuals must each be at
most `nonlinear_atol` (default 64ε). Gauss error, magnetic divergence
and integrated continuity must each be at most `constraint_atol`
(default 256ε). These tolerances are in the supplied units. The
fixed-point iteration has a default limit of 40. A step that fails
keeps the preceding accepted state. A zero-duration step checks
the opening without advancing the clock.

The iteration requires a contractive interval. This implementation
does not guarantee convergence at arbitrarily large h. The configured
interval, light speed, nonzero wave numbers and nonzero half-kicks
must lie between 2⁻⁸⁰ and 2⁸⁰ in magnitude. Extreme dynamic ranges
can exhaust the FFT or deposition bounds. The solver rejects
unsupported storage values. A small absolute residual alone gives
no relative accuracy guarantee for a weak impulse.

At initialization the magnetic projection preserves the original
samples of component d when every component m is constant along
m or along d. The corresponding longitudinal term kᵈ kᵐ Bᵐ
vanishes in every mode. A [weak magnetic seed](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/curl/magnetic/projection/README.md)
can then survive even if its amplitude lies below a spacing of
the field mean. This copy applies only at zero duration.

### Vacuum pulses on unequal axes

The [pulse sweep](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/curl/magnetic/README.md)
identified the samples behind 84 Float32 storage refusals. They
were small electric fields in the endpoint or midpoint. The
[host solution](../benchmark/measurements/implicit_dc_2026_12_28/beams/reach/paired/README.md#transverse-storage-on-the-device)
also has a magnetic component smaller than Float32 can store.
The independent tests bound the absolute error in all components
and check that the representable transverse impulse survives.

With zero background charge and no charged markers, the first
midpoint iterate uses the opening fields to form both curls. It gives
`E₁ = E₀ + h c² curl B₀` and `B₁ = B₀ − h curl E₀`.
Line offsets are removed separately for each derivative. The
device can use this estimate when `(h c kmax / 2)² ≤ √ε`, where
`kmax` bounds the magnitude of every wave vector. It tries
the estimate first if the smallest fundamental wave number
is at most `eps(Float64) kmax`. In this regime a single transform
can lose an entire weak line.

Before using that first estimate, the solver checks rounding
and bounds the omitted feedback using `h kmax √(3N) / 2` times
the largest component of ΔE or c²ΔB on N cells. If either
estimate exceeds half the nonlinear tolerance, the coupled
inverse supplies the first trial. In less extreme boxes the
inverse always comes first. A [neutral tracer](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/curl/magnetic/rounding/constraints/README.md#neutral-tracers)
follows the same field policy as an empty box. Its particle
path and velocity checks still apply. A refused first trial
can use the other proposal only within the configured
iteration limit.
A storage retry applies only to field underflow. Every accepted
trial must still satisfy all endpoint, current, constraint and
work checks. There is no retry on a nonfinite certificate.

With exactly three points on each axis, every nonconstant
mode on each line belongs to one conjugate pair. The derivative
is the right neighbor minus the left neighbor, multiplied by
k/√3. The GPU uses this formula for the line proposal and
[independently checks the endpoints](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/curl/magnetic/rounding/constraints/README.md)
at every aspect ratio, including charged populations. Both
Maxwell equations, Gauss’s law, magnetic divergence and
continuity must meet the original limits with directed rounding.
Initialization also checks the two field divergences. A stored
state that fails a direct check cannot be restored. The
[isolated pulse study](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/curl/magnetic/README.md#isolated-pulses-with-one-conjugate-pair)
compares all three-dimensional curl components after projection.
In the two-dimensional sweep, 96 of 180 cases passed at each
iteration budget and all 84 refusals exceeded the limit even
at the nearest magnetic value with E fixed.

## Ownership, work and restart

The stepper owns the supplied particle sets. It exchanges their
position and velocity buffers after successful steps. Access the
current leaves through the sets, without retaining earlier buffer
references across steps. Keep the device state private to the solver.
Wait for external device writes to finish before construction.
Initialization and restore bind independent copies of marker weights,
IDs and tags on the device. A step checks them and the wave numbers
before using the operators. It deposits charge again and checks the
opening constraints. From step one onward it also reconstructs the
midpoint and compares the represented Maxwell residuals against the
last report. This check requires an extra pair of batched transforms.
A restart additionally replays the particle solve.

The diagnostics return the iteration count, six residual maxima and
five work sums in `latest`. In order these are kinetic energy change,
electric work at the markers, raw grid work, corrected grid work and
field energy change. The four differences returned as `defects`
telescope to the change in kinetic plus field energy. Integer bins
sum rounded binary64 terms, including factored differences of squares.
This identity accounts for defects in the discrete work balance.
It does not guarantee energy conservation. Control words and work
bins cross to the host during a step. Drift, deposition and the
velocity prediction share one status read per nonlinear trial. A
bad midpoint rejects the transaction even when its endpoint is
representable. The [uniform oscillation traces](../benchmark/measurements/cuda_implicit_em_2026_12_28/README.md#one-status-read-per-nonlinear-trial)
recorded 4,040 bytes per two-trial step on three grid sizes.
The [single-step CUPTI comparison](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/transfers/README.md)
includes the extra divergence checks. The opening shares the particle
validation status with the field check. Work kernels on the same
stream skip unresolved velocity trials and report errors through
the final certificate. The revised driver measurements were 3,896
bytes in Float32 and 4,040 in Float64, saving two 72-byte reads.
For multiple substeps the device checks all five work sums on
every solve. Only [the closing bins](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/transfers/README.md)
return to the host. Four substeps took 4,544 bytes in Float32 and
4,904 bytes in Float64 on both measured meshes, saving 10,800 bytes.
A 45-bit mask now marks occupied pairs of digits across all five sums.
It shares the trial status download. Only the span from the lowest
to highest occupied pair crosses to the host. If all digits vanish,
there is no work download. In [matched oscillator runs](../benchmark/measurements/cuda_implicit_precision_2026_12_30/README.md#closing-work-transfers),
the total transfer fell to 456 and 600 bytes at one substep, or
1,104 and 1,544 bytes at four, in Float32 and Float64 respectively.
A host snapshot additionally copies the particle and field state.

Use `save_checkpoint(path, st)` or `archive_run(path, st; rng_seed=17)`.
Restore with `load_checkpoint!(st, path)` or `load_archive!(st, path)`.
[Schema 3](../benchmark/measurements/cuda_implicit_em_2026_12_28/intervals/README.md)
stores variable intervals. It binds the opening time, prior count and
last duration to the closing clock. Earlier intervals are bounded
by the earliest and latest possible opening clocks. Their full history
is unavailable. Schema 4 stores the fixed policy with
`spectral_mean = :single_round`. Both include the settings, live state,
inventory response and preceding opening for the last replay.
Restore recomputes the response from the marker inventory. Save and
restore rebuild the opening on independent device storage and require
an exact replay, including the solve report and both currents. A
destination may begin with different particle counts. A failed
restore preserves its earlier state. Files from other solvers are
incompatible. A different device or transform implementation may
produce different last bits and fail replay.

For `n_sub > 1`, schema 5 covers fixed intervals and schema 6 covers
prescribed intervals. Both store the count, the full interval clock
and an additional `interval_opening` with the particle and field
state at its start. Save and restore repeat all substeps and compare
the final substep's opening and closing states, currents, work and
residuals exactly. The destination must match both the count and
the interval policy. Two additional particle and field banks retain
the interval opening and alternate trial outputs. This storage stays
constant as the substep count increases above one.

Schema 7 records `vacuum_solver = :line_curls` when the interval
used the new proposal policy, including a preliminary estimate
that selected the coupled inverse. The interval policy and
substep count remain in the configuration. Prescribed intervals
and split steps keep their clocks and split steps keep their
interval opening. Earlier readers cannot load schema 7.
Schemas 3–6 replay the stored interval with the original inverse.
A later live step can select the new policy. The schema describes
the last accepted interval. Zero-duration checks preserve it.

Schema 2 retains the earlier fixed-step mean calculation, which
rounded the sum before dividing. Both earlier formats must still
meet the current integrated mean-current bound.
[Schema 1](../benchmark/measurements/cuda_implicit_em_2026_12_28/response/README.md)
keeps the original proposal, mean transform, midpoint curl report
and numerical continuation on restore. The endpoint force and curl
checks also apply. Files that violate either bound fail before
publication. Reinitializing starts a new run with the current method.

See the [coupled checks and wave study](../benchmark/measurements/cuda_implicit_em_2026_12_28/README.md#coupled-spectral-midpoint-pic-on-one-nvidia-device).
The [common substep study](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/README.md)
covers independent curl checks, signed work, wave phase, restart
and device transfers.
