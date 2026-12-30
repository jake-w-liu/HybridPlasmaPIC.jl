# Raycon heating in the toroidal annulus

`raycon_annulus_heating` applies fixed or opening-profile-dependent
[Raycon](RAY_TRACING.md#raycon-tokamak-mode-conversion) electron heating to
[ToroidalAnnulusHybridPIC](TOROIDAL_ANNULUS_HYBRID.md). Build the Raycon
problem and the hybrid mesh from the same `PlasmaUnits`; the annulus uses ion
inertial lengths and inverse ion gyrofrequency.

```julia
rays = Raycon.trace_rays(units, problem; s, theta, kr, kz, amplitude=true)
rf = raycon_annulus_heating(mesh, problem, rays;
    electron_species=1, electron_power=0.01)
simulation = ToroidalAnnulusHybridPIC(mesh, ions; beta0, pe0, rf_heating=rf)
init!(simulation, ions)
step!(simulation, ions, dt)
budget = toroidal_annulus_diagnostics(simulation, ions).rf_heating
```

The second method, `raycon_annulus_heating(mesh, units, problem;
electron_species, electron_power, s, theta, kr, kz, ...)`, runs the trace
with `amplitude=true` itself. Precomputed histories must use the normalized
(`d_i`) positions returned by the `PlasmaUnits` Raycon methods.

## Fixed power profile

- `electron_species` must select a negative-charge Raycon species.
- Each ray must end with status `:end_of_span` or `:left_domain`, in both the
  ray and the amplitude result, with finite samples. The geometric and
  amplitude trajectories have independent sample grids. Only the log
  amplitude and log power admit `-Inf` for a zero wave. Once a ray has
  zero tube power (`lnP = -Inf`), its power must stay zero and its cumulative
  absorption must stay constant. The amplitude may also end
  as `:absorbed`, and a ray born after that point (`:parent_absorbed`) carries
  no power. Its amplitude history must be empty. If a parent index
  is present it must name an earlier absorbed ray or one of its unpowered
  descendants. The launch ray cannot have that status. A powered child
  must start within the parent’s trajectory, before or at loss of power.
  The [parent span tests](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/ramp/history.md) also cover
  amplitude histories that end before the geometric ray.
  The amplitude launch gives that time even when the geometric samples
  are absent. For an unpowered child, the geometric launch time, when
  available, must fall within its parent's trajectory and cannot
  precede the ancestor's absorption. These checks also apply without
  a conversion list. The [linked-history tests](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/spans/README.md)
  exercise both deposition policies. For a complete
  `trace_rays` result, each conversion must match its incident sample and
  one transmitted ray in queue order. The converted wave restarts at
  the incident phase-space point with the same cumulative absorption.
  The saddle lies between the incident and transmitted samples in every
  coordinate, allowing ties from rounding. Exact historical replay can
  still use the former transmission policy. When a parent
  supplies log power, the converted sample must match the split even
  if the [child supplies only deposition](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/README.md).
  An extinguished branch cannot supply absorption or power to its
  descendants, including those without recorded tube powers. This also
  applies to parent indices supplied without a conversion list. At a
  repeated parameter the first sample is the incident power. Without
  coefficients this incident power still bounds the transmitted power.
  If both supply power, the transmitted sample must also match.
  If a conversion list fixes a branch's launch power but its log
  history is missing, the total deposit across all species still
  cannot exceed that launch. At each later split subtract the dose
  since the last split before applying both outgoing fractions. The
  resulting upper bounds also apply to descendants that omit their
  log powers. Without a logged ancestor the absolute scale is unknown.
  The conversion must have finite nonnegative coupling `eta2`,
  transmission `exp(−π eta2)` and converted power fraction
  `−expm1(−2π eta2)` within floating-point rounding. The two adaptive
  histories share a launch point. The [split controls](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/extinction/README.md)
  include missing power histories and transmission underflow.
  Amplitude transport marked
  `:end_of_span` must reach the geometric endpoint within the ray
  integrator's final step floor. Every geometric branch marked
  `:end_of_span` must reach the common span within the uncertainty of
  those final steps. Parent indices still identify branches of a shared
  launch when the conversion list is absent. If a geometric sampling
  grid is missing, the amplitude samples still bound the span within
  the amplitude solver's final step floor. Independent launches can
  have different spans. With recorded tube powers, each segment between
  conversions must have nonincreasing power. An `:absorbed` stop must
  follow an advance in the final segment, even if tube powers are
  omitted. Recorded powers must show that at most `eps()` of the
  segment's initial power remains. These checks also apply to paired
  standalone histories without parent indices or a conversion list.
  A repeated σ starts a new segment in those histories. Independent
  integrations can reach the plasma edge on different sampling grids.
  A supplied geometric trajectory must still have completed.
  With a conversion list, including an empty one, recorded log powers
  also bound the [total deposit across species](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/README.md)
  at each sample. Both the increase since the latest split and the
  increase on [each individual chord](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/chords/README.md) must fit the tube power lost over
  the corresponding span. An unobserved loss on one chord cannot supply
  a deposit on a later chord. A segment whose launch power rounds to
  zero cannot supply a positive deposit. For a subnormal launch the
  checks use units of the smallest positive Float64. Each species'
  fractional dose can round by half a unit when scaled to that launch.
  Adding previously deposited energy can round again only on a coarser
  grid. The checks account for rounding
  of absolute logs and each species' own cumulative dose. Raycon also
  computes each new deposit by subtracting previous doses from the
  rounded cumulative loss. If the dominant absorbing species changes,
  the new species can carry that subtraction error. The check allows
  this rounding only when the previously recorded absorption accounts
  for the previous loss, using the current segment's power scale.
  When the launch power approaches or exceeds the largest finite
  Float64, the validator [compares fractions](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/splits/range/README.md)
  before summing over channels.
  A prescribed standalone profile without the list has its own scale.
  The check rejects a decreasing
  absorption history in any species or a nonpositive major radius on an
  absorbing segment. When provided, the wave representation needs one
  Boolean flag per sample, starting in position space. The switch count
  must agree with the changes in representation on positive-length steps.
  Restarting in position space at a repeated conversion time counts as
  zero switches. After a completed advance to a split, the incoming
  amplitude endpoint uses the recorded conversion time. An unpowered
  child also has zero switches.
- By default, each positive increment of cumulative absorption between accepted
  samples is placed at the segment midpoint `(R, Z)`. The annulus inverse uses the
  meridional components `Yz = (Z − Z0 − vertical_shift*r)/kappa` and
  `R − R0 − radial_shift*r − triangularity*Yz²/r` at logical minor radius `r`.
- Midpoints inside the annulus are deposited by radial and poloidal CIC
  weights (exact partition of unity). Midpoints outside count toward
  `outside_power`.
- All increments are scaled by `electron_power / (total recorded absorption)`.
  `electron_power` is the strictly positive calibrated power in that channel,
  in normalized energy per unit time.
- Power is spread evenly over toroidal sectors and divided by the shaped
  cell volume.

The profile satisfies

```text
electron_power = annulus_power + outside_power
annulus_power  = sum(node_volume * deposited_power_density)
```

The deposition profile is fixed, one-way and axisymmetric. Each step reuses
that profile and deposits thermal energy in the selected electron channel.
The midpoint approximation depends on ray resolution, especially near the
radial walls.

The [radial moment test](../test/raycon/annulus_heating.jl) separates
ray sampling from mesh interpolation. A prescribed straight ray spans the
outboard midplane of an elongated annulus. Let `x` run from 0 to 1 across
the radial width. For uniform electron absorption, the volume-weighted
mean of `x²` is `1/3 + 1/(6 M²)` on `M` equal radial cells. Aligned ray
segments integrate the linear interpolant exactly. For ion absorption
proportional to `x`, the mean of `x` is `2/3 − 1/(6 N²)` with `N` equal
ray segments. CIC preserves this linear moment. These two errors test
the map with prescribed histories. They do not measure the accuracy of
the damping model or the response of a coupled plasma.

## Resolved chord deposition

Pass `deposition=:resolved` to either heating constructor for a fixed
or live launch on an unshifted circular or elongated annulus. For example,

```julia
rf = raycon_annulus_heating(mesh, problem, rays;
    electron_species=1, electron_power=0.01, deposition=:resolved)
```

This option requires `Z0`, `vertical_shift`, `radial_shift` and
`triangularity` all zero. The default `deposition=:midpoint` still covers
the full set of admitted shapes. Each launch has its own deposition
policy. Joint ion receivers share the geometry and policy.

* Connect successive accepted points by straight chords in
  `(R − R0, Z/kappa)`. Split each chord at its intersections with the
  represented radial rings, including both walls, and with the poloidal
  grid directions, including the seam. The two wall crossings on a ray
  through the central hole can share a single chord. Root counts use
  exact signs. Crossing fractions use at least 96 significant binary
  digits, increased for chords long compared with the spacing of
  representable radii. Unresolved endpoint or double crossings reject.
* For each species, reconstruct cumulative absorption as a monotone
  cubic in the local coordinate `t` running from 0 to 1 along the chord.
  A repeated σ separates conversion branches and must carry zero gain.
  For a positive gain `D` on an interval of length `h`, the derivative
  with respect to `t` at an endpoint with neighboring span `g` and gain
  `E` is estimated as `(g D + h² E/g)/(g+h)`. This differentiates the
  quadratic through the three samples. A missing endpoint uses the
  nonnegative part of `2D` minus the other estimate. A lone chord uses
  `D` at both ends.
* Scale both endpoint estimates down together if their sum exceeds
  `3D`, then round each down to 96 significant binary digits. With
  endpoint values `a,b`, the resulting rate
  `a(1−t)² + 2(3D−a−b)t(1−t) + bt²` stays nonnegative and integrates
  to `D`. On each piece evaluate it and the CIC weights at fractions
  `(1,3,5,7)/8`, with weights `(13,11,11,13)/48`. This rule integrates
  cubic polynomials exactly. The spatial weights still use the mesh
  precision for radius and angle. A stationary chord has a single
  stencil. Power outside the annulus keeps its separate ledger entry.

Resolved diagnostics and saved source configurations identify the rule
as `:resolved_chord_cic_v1`. Restore requires matching policies and
replays live sources with that rule. Midpoint configurations and records
keep their existing layout. The older Stix replay compatibility path
applies only to midpoint records.
Both policies also replay earlier traces that integrated absolute
log power. Resolved replay also recognizes the earlier interpolation
across a rounding gap at a conversion. Restore requires an exact match of the entire saved map
and launch partition to one solver version. New intervals always
integrate the power fraction from the start of each ray segment.

On the [60 MHz comparison](../benchmark/measurements/raycon_resolved_2026_12_27/README.md)
at ray tolerance `1e-9` and 32 radial cells, the sum of absolute nodal
errors as a fraction of launch dropped from 0.04947 to 0.0001954 for
electrons and from 0.0006311 to 0.000004428 for ions. Resolving chords
costs more per map. The comparison includes whole steps and restarts.
Refine the ray and mesh separately. Straight chords approximate curved
paths and the deposited sheet still has zero physical width.

## Evolution, work and restart

At every annular RK stage the pressure equation gains
`(gamma-1)*deposited_power_density` before the rate is rounded. The changed
pressure feeds the later-stage Ohm solve and the final field refresh. No
charge or particle momentum is injected.

`toroidal_annulus_diagnostics(...).rf_heating` reports `annulus_power`,
`outside_power`, `last_work`, `cumulative_work`, `cumulative_outside_energy`
and the stage defects with RF work removed (`last_stage_defect`,
`cumulative_stage_defect`). The base annular report keeps its raw stage
defect, which includes the source.

Checkpoints and archives store the fixed power profile and the exact elapsed
exposure `rf_elapsed`. Restore requires the same mesh, profile and model. Only accepted steps add
work.

## Time-dependent launch power

`power_envelope=(times=..., gains=...)` sets a nonnegative piecewise-linear
gain `g(t)` of the simulation clock. Knots round to the mesh precision, must
be nonnegative and strictly increasing, and are then held as exact rationals.
The gain is zero outside the knots (closed at both ends). `electron_power` is
the power at `g = 1`, so the applied annulus power is `g(t)*annulus_power`.

```text
I(t) = ∫₀ᵗ g(s) ds              exact trapezoid prefix
G    = (I(t1) − I(t0)) / h       one gain for every RK stage of a step
```

For an unbounded launch, the RK weights make the prescribed step work exactly
`annulus_power*(I(t1) − I(t0))` and cumulative work is
`annulus_power*I(time)`. The fluid coupling is second order on smooth gain
ramps, with a local averaging error of `O(h³)` times the gain slope. At a
jump onto or off a nonzero endpoint the averaging error is `O(h²)` for
that step. A smooth RK4 step with constant gain has no gain-averaging error.
Both half-steps of a material step use the same `G`. Endpoint observations
use the instantaneous `g(time)`.

Extra diagnostics: `envelope` (the knots), `power_gain = g(time)`,
`cumulative_exposure = I(time)` and `last_exposure = I(time) − I(rf_opening)`.
`rf_opening` is the start of the last accepted interval (zero before the first
step). Restore checks that `rf_opening + h` rounds to the saved clock
and that the exact preceding exposure lies on the timestep lattice.
For one or two previous intervals it checks representability and the
rounded sum. For a longer history it bounds the cumulative roundoff
by half the final spacing per addition after the first. That bound
cannot identify every past duration. Cumulative scheduled values
depend only on the published time. Unit gain over an exactly represented clock reproduces
the unscheduled source bitwise, and zero gain reproduces unheated evolution.

Different exact sums of timesteps can round to the same published clock.
For an unscheduled source the last opening is absent from the record.
Restore bounds the spacing of all previous additions using the latest
possible opening, allowing one final spacing for rounding the last
addition and the subtraction of the last duration. This can tighten
the bound when the last step crosses a power of two. The model keeps
a private copy of the accepted electron RF elapsed and opening times.
Editing either public value prevents diagnostics, advancement and writes
until restore or reinitialization. The checkpoint layout stays unchanged.

A scheduled electron source binds its knots in the configuration and stores
`rf_opening`. Both the electron and ion sources cache the integrated gain
at each knot. The model verifies these values against the knots when it
binds the sources and retains a separate copy. Changing any cached value,
even at an interior knot, causes a step, diagnostic, save or restore to
fail before it can change the plasma or replace a checkpoint. The
[schedule checks](../benchmark/measurements/raycon_schedule_2026_12_27/README.md)
exercise both deposition policies and both checkpoint formats. The saved
configuration continues to use the knots alone for the gain schedule.

## Finite launch reservoir

Pass `launch_energy=E0` to either constructor to bound the total energy
supplied by the selected Raycon electron channel. The capacity has units of
normalized energy and must be finite and nonnegative. It rounds to the mesh
precision. A nonzero value that vanishes on conversion is rejected.

With no schedule the requested exposure `I` is the exact sum of completed
step durations. With a schedule it is the integral above. The delivered
exposure is capped in both cases.

```text
D           = min(I, E0 / electron_power)
debit       = electron_power * D
annulus     = annulus_power * D
outside     = outside_power * D
remaining   = E0 − debit
```

The annulus and outside shares keep their calibrated proportions, including
when all absorption is outside the mesh. A step that crosses depletion uses
the delivered increment of `D` divided by the step size as its mean gain.
Pressure heating uses that gain in every RK stage, including both halves of
a material step. Instantaneous gain is zero at and after depletion. A zero
capacity gives unheated evolution. Depletion at nonzero gain has the same
local averaging error as a jump at a nonzero schedule endpoint.

`rf_heating.launch_reservoir` reports `initial_energy`, `remaining_energy`,
`last_debit` and `cumulative_debit`. Both the last and cumulative debits
equal the corresponding annulus work plus outside energy.
`last_outside_energy`, `last_exposure`, `cumulative_exposure` and
`power_gain` are available with a finite reservoir, even without a schedule.

The launch capacity is bound in raw and archive checkpoint configuration.
Remaining energy is derived from the accepted source phase. A rejected
step leaves that phase and the reported launch balance unchanged.

## Feedback from the accepted electron profiles

```julia
rf = raycon_annulus_heating(mesh, units, problem;
    electron_species=1, electron_power=launch_power,
    feedback=(flux_surfaces=covered_surfaces, blend_span=(s_lo, s_hi),
              poloidal_samples=64, deposition_scale=calibrated_scale),
    launch_energy=capacity, s, theta, kr, kz)
```

Supply increasing Raycon Solovev flux labels strictly inside
`blend_span`, which must lie in `(0,1]`. At each label the sampler maps the
actual Solovev surface into the annulus, using the bound inertial length to
convert the cylindrical coordinates. Every poloidal quadrature point must lie
in the annulus. The weights are proportional to `R*rho/(ds/dρ)`, the
axisymmetric volume measure per unit flux and poloidal angle. The samples
combine these weights with annular CIC interpolation and the toroidal
average. When the simulation binds the source it reconstructs each
projection from the Solovev geometry. Reassigning a positive weight to
a different node can preserve the sum while sampling a different plasma.
The annular charge-normalized number `n_e` supplies density and
the ratio of surface-integrated `p_e` to surface-integrated `n_e` supplies
the density-weighted temperature. Both samples must be positive.

The selected species is the single singly charged negative species in the
Raycon problem. Its sample values set multiplicative corrections to the
prescribed profiles. Quintic interpolation of the logarithmic corrections
joins the prescribed exterior with continuous first and second derivatives.
The dispersion uses the corrected logarithmic density derivatives. The
Solovev magnetic field, ion profiles and all antenna settings remain
prescribed.

`electron_power` in feedback mode is the managed launch power at unit gain.
`deposition_scale` converts the Raycon deposition ledger to a fraction of that
power. The ledger records the power each ray tube loses to damping, in units
where the launch carries `exp(lnE20)`. Focusing and caustics change the local
amplitude but not this ledger. With `lnE20 = 0` the scale is 1 when the traced
ray represents the whole launch. A completed trace
whose calibrated electron absorption exceeds the launch budget rejects.
Every accepted debit is exactly the sum of heat absorbed in the mesh,
absorption outside it, and the unabsorbed launch residual. The residual
accounts for unallocated power in the ledger. It carries no trajectory or
physical exit location. An optional finite reservoir keeps
`initial_energy = remaining_energy + cumulative_debit`.

A step with positive delivered exposure traces once from its accepted opening
profiles. That map supplies every RK stage and both halves of a material
step. The endpoint refresh excludes this split source. The next trace sees
the newly accepted profiles. A step with zero delivered exposure skips the
trace. A rejected trace or a rejected physical step leaves the accepted
particles, fields and source ledger in place.

For live feedback without material walls, a fully supplied schedule also
determines the pressure used by the two midpoint evaluations. Let A be
the gain-one pressure source from the opening map and J(s) the delivered
exposure from the opening to fraction s of the interval. The integrator
uses the transformed pressure z(s) = p(s) − A [J(s) − s J(1)]. At both
ends z equals p. All four rates and the work balance retain the gain
J(1)/h. At the midpoint, using the physical pressure in the force and
transport terms requires A J(1/2) as the heating increment. The code
constructs it with the first-half mean and the preceding stage's other
pressure terms, rounding the combined rate once.

On a linear ramp with gain change Δg the old mean-pressure approximation
made the time integral of pressure too large by A Δg h²/12 for a fixed
opening map. The adjusted midpoint integrates this contribution exactly.
Opening-profile feedback still introduces a time discretization error.
A constant gain yields the previous midpoint. Prescribed sources and
the two material-wall kicks retain their previous mean-gain coupling.
If the reservoir cannot supply the full request, the existing mean-gain
rule for the depletion step also remains in effect.
Restored live histories retain the recorded opening map and work.
New fully supplied steps with unequal half exposures can produce
different velocities. The [multi-ion refinement](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/ramp/README.md)
measured full marker velocity orders of 0.949 for helium and 0.936
for deuterium over a smooth part of both schedules.

### Step at changes in launch power

Use `raycon_annulus_timestep(simulation, dt)` before each step when
an electron or ion power schedule can turn within the proposed
interval. A finite launch can also run out between knots.

```julia
while simulation.time < stop
    proposed = min(dt, stop - simulation.time)
    h = raycon_annulus_timestep(simulation, proposed)
    step!(simulation, ions, h)
end
```

The proposal must be positive and advance the clock in the model
precision. The function checks the accepted state without advancing
the plasma. It considers both sources and returns a duration no
larger than the represented proposal. Scheduled sources use the
published time. Constant finite sources use the exact elapsed sum.
The limiter locates exhaustion using the integrated power, including
on a linear ramp. If no advancing duration fits before an event,
the next admissible clock advance crosses it and the usual dose limit
applies. With material boundaries both halves must be representable.
The limiter respects this even at subnormal durations and rejects a
proposal too short for such an advance. The exact elapsed sum at
restart must also lie on the grid of two half steps.
Recompute after every accepted interval, including after restart.

Each call to `step!` still commits one interval and resamples any
active live profiles. No new checkpoint fields are required. The
[impulse comparison](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/ramp/knots/README.md)
shows the cost of the extra step. A constant launch exhausted in the
first quarter gave 1.75 times the steady impulse at equal energy.
A late rising pulse gave 1/24. Both agree with the time integral of
the pressure source. The limiter does not estimate plasma stability
or resolve smooth ramps by itself. For material kicks, refine the
step inside each linear piece as well.

[One inner-wall strike](../benchmark/measurements/raycon_admission_2026_12_30/contact/README.md)
tested this split with a moving ion during a rising electron pulse.
The wall returned half the incident normal speed. With 4, 8 and 16
steps, the error in the pressure-driven change in normal velocity
fell from 14.43% to 7.78% to 3.70% of the leading short-time response.
The resulting order was 0.98245. The four-step run continued exactly
from both raw and archive saves before and after the strike. The
comparison covers one impact time and a passive restitution law.

Diagnostics report `opening_density_and_temperature` in m⁻³ and keV,
`gain_one_power_density`, and the recent and cumulative work, outside
absorption and unabsorbed residual. A raw or archive checkpoint retains
the opening samples, latest map and exact ledger. Restore uses the same
bound geometry, profile settings, units, calibration and launch context to
replay that trace before publication. The annular checkpoint uses schema
86017 and binds the source policy in its configuration. Earlier launches
could select an outward wave, a jump between eigenvalues or a numerical
zero at large refractive index. Restore can replay the previous launch
checks with their original conversion coefficients, damping steps and
three-component dispersion derivatives.
A later solver used the current launch and damping methods but could
return to the incident root when locating a transmitted ray. The reader
tries that combination separately.
It requires the entire saved map and power partition to match.
Every new trace uses the [current launch and resonance checks](RAY_TRACING.md#raycon-tokamak-mode-conversion).
Earlier records of this schema can have different adaptive steps near
cyclotron resonance.
When the current replay disagrees, leaves its admitted domain or exceeds
the calibrated launch, the reader retries with the former inverse Maslov
phase. The phase contributes to the adaptive error norm and can change
the sampled trajectory. For midpoint records the reader can also retry
with the earlier determinant derivatives. A single replay must reproduce
the entire map and partition exactly. This check also applies to the ion
receivers below. Subsequent steps use the current phase and dispersion
derivatives and retain the original launch limit. The simulation keeps a
private copy of the accepted trace. A change to its public samples,
deposited density or launch shares prevents further steps, even of
length zero, diagnostics and writes. A new accepted step or a successful
restore replaces both copies together. This check needs no extra trace
or checkpoint field.

### Refining electron feedback

The [feedback benchmark](../benchmark/raycon_feedback.jl) varies the mesh,
the ray tolerance and the plasma step separately. It uses a deuterium plasma,
a 60 MHz launch at flux label 0.4 and the C-Mod equilibrium. The inner and
outer radii are 0.04 and 0.14 m. The toroidal direction has three sectors.
Run with one Julia thread.

```sh
julia --startup-file=no --threads=1 --project=. benchmark/raycon_feedback.jl
```

**Mesh.** The reference changes variables to
`X = (R² − R₀²)/2` and `Y = RZ/κ`. A Solovev surface is a circle of radius
`s·iaspr·R₀²` in this plane. The Jacobian gives
`R dR dZ = κ dX dY / R`, so angular samples of the circle carry weights
proportional to `1/R`. The benchmark integrates this expression independently
at 128 and 256 angles. The solver uses 512 points in its own poloidal angle.

The normalized density is `1 + (r/a)²/2 + cos(φ)/8` and the pressure is
`1 + 0.4(R − R₀)/a + sin(φ)/4`, with outer radius `a` and toroidal angle
`φ`. The two toroidal perturbations average to zero. Each interpolated
density and temperature must meet the linear interpolation bound applied
to these fields, with 64 rounding units for floating arithmetic.
At five flux labels from 0.30 to 0.50 the benchmark measures the joint
Euclidean error in density and temperature after converting back from m⁻³
and keV. With `M` radial cells and `4M+1` poloidal nodes the order from
`M=4` to `M=32` must lie between 1.6 and 2.4.

**Ray.** At the prescribed and doubled electron temperatures the full
ray interval `σ = 0.008` uses the two independent absorption values
from the [feedback tests](../test/raycon/annulus_feedback.jl). The relative
tolerance ranges from 10⁻⁶ to 10⁻⁹ and the absolute tolerance is one tenth
of it. The absolute error in absorbed launch fraction must stay below
10⁻⁵ at each setting and below 2 × 10⁻⁷ at the finest. The references
have seven decimal places, which limits order estimates.

**Coupled steps.** Thirty cold deuterium markers fill a 3 × 5 × 3 grid.
At unit gain the launch power is 512, and the final time is 1/256.
Each accepted interval uses its opening plasma for one trace at relative
tolerance 10⁻⁹. The held source suggests first order in the plasma
step. With 2, 4, 8 and 16 steps, successive differences in the pressure
array and in absorbed energy including the outside share must decrease.
The order computed from the first and last difference must fall between
0.7 and 1.3 for both observables.

The default coupled interval is `σ = 0.008`. On the earlier solver the
first ray reached the end but its amplitude exhausted 200,000 attempts
at `σ = 0.0045905152`. The step refused that incomplete history. Near the
deuterium cyclotron pole cancellation in the dispersion Hessian forced
smaller and smaller steps. The [circular-basis evaluation](RAY_TRACING.md#the-finite-branch-near-a-cyclotron-pole)
allows the amplitude to reach the same endpoint with the original budget.

The [full trial](../benchmark/measurements/raycon_2026_12_27/README.md)
passed all 174 checks on Windows with Julia 1.13.5 and one thread.
Pressure and absorbed energy converged with orders 0.99981 and 0.99955.
All four histories accounted for the two units of launch energy. The
16-step history took 2.157 s and allocated 1,376.33 MB during stepping.
Setup took 12.5 ms and 6.57 MB, diagnostics 5.88 ms and 4.86 MB, and
process peak memory including compilation was 1,236,164,608 bytes.

| Steps | In-mesh work | Absorbed including outside | Time stepping (s) | Allocated while stepping (MB) |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1.269656 | 1.361638 | 0.299 | 168.43 |
| 4 | 1.270037 | 1.361967 | 0.565 | 341.63 |
| 8 | 1.270227 | 1.362131 | 1.029 | 687.42 |
| 16 | 1.270322 | 1.362214 | 2.157 | 1,376.33 |

Adding `--short-span` changes only the coupled interval to `σ = 0.004`.
The two independent absorption comparisons still use the full span.

The short trial passed all 174 checks at `963b324c` on Windows with
Julia 1.13.5 and one thread. In Float32 the joint mesh error fell from
0.007128 to 0.00012391, giving order 1.9487. In Float64 it fell from
0.007128 to 0.00012390, giving order 1.9488. The largest error in the
eight absorption comparisons was 4.60 × 10⁻⁸. The measured orders in
the coupled Float64 steps were 0.9998 for pressure and 0.9995 for
absorbed energy. Every run accounted for all two units of launch energy.

| Steps | In-mesh work | Absorbed including outside | Time stepping (s) | Allocated while stepping (MB) |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1.267162 | 1.361636 | 0.180 | 117.34 |
| 4 | 1.267542 | 1.361965 | 0.407 | 241.45 |
| 8 | 1.267733 | 1.362129 | 0.775 | 489.17 |
| 16 | 1.267828 | 1.362211 | 1.524 | 981.23 |

These are single samples after a one-step warmup. The 16-step run also
spent 7.8 ms and 6.57 MB on initialization and 31.5 ms and 4.85 MB on
diagnostics. Peak process memory through the last diagnostic was
1,128,562,688 bytes, including compilation. The result covers one
electron launch.

### Independent absorption and coupled refinement

Run the [coupled test](../benchmark/raycon_coupled.jl) with the same
Julia options. The [separate SI solver](../benchmark/raycon_absorption_reference.jl)
uses a fixed grid in σ, the determinant of the transverse dispersion
matrix and the optical depth of a ray tube. It evaluates the specified
damping law independently. The study uses no measured absorption data.

At 60 MHz, with no conversion and the prescribed deuterium profiles,
the reference electron and ion shares were 0.666184603 and 0.333815397.
Doubling the electron temperature at the sampled surface gave an electron
share of 0.922823759. Doubling only the ion temperature gave an ion share
of 0.348689707. All four compare the absorption over the whole trace,
including the part outside the annulus.

With one cold ion per cell, the error in the first interval's electron
share fell from 0.0004855 to 0.0000377 as the radial cell count grew
from 4 to 16. The order was 1.843. Varying the number of radial loading
points separately gave order 2.000. These are deterministic midpoint
loads. A [separate experiment](../benchmark/raycon_noise.jl) held
each cell's charge fixed and jittered the radii by up to 1/8 of a
cell. With 24 seeds at each of 1, 4 and 16 markers per cell, RMS
fluctuations in opening surface density and electron absorption fell
with orders 0.482 and 0.477. The linear CIC prediction is 1/2.
At fixed mesh, with two warm beams, the single ion receiver
gave orders 0.930 in total absorbed energy and 0.997 in marker velocities
over 2 to 16 steps. The [measurements](../benchmark/measurements/raycon_m063_2026_12_27/README.md)
also report pressure response and 128-step continuation costs.

Tightening the ray tolerance reduced the error in total absorption.
It did not decrease the error in the in-mesh share at every refinement.
Two adaptive segments cross the inner wall. The default map assigns
the whole increment of each segment by its midpoint. Bisection at the
wall in the SI reference gave a difference of +0.00135 of the launch
at the finest tolerance, despite a difference below 7 × 10⁻¹¹ in total
absorption for that opening state. The two crossing segments carried
0.00494 of the launch. A required accuracy in mapped work therefore
needs a separate check of resolution near the wall. The spatial
limit of a heated sheet of vanishing width remains open. The
[helium and deuterium time study](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/ramp/README.md)
covers a smooth interval before contact. Multi-ion convergence
through a wall strike or reservoir depletion remains unmeasured.

## Prescribed ion heating

```julia
ion_rf = raycon_annulus_ion_heating(mesh, units, problem, rays;
    ion_species=2, population=1, ion_power=launch_power,
    deposition_scale=calibrated_scale, launch_energy=capacity)
simulation = ToroidalAnnulusHybridPIC(mesh, ions; beta0, pe0, ion_rf_heating=ion_rf)
init!(simulation, ions)
step!(simulation, ions, dt)
budget = toroidal_annulus_diagnostics(simulation, ions).ion_rf_heating
```

Select a positive-charge Raycon species and a single one-based hybrid ion
population with matching charge and mass. The comparison uses
`prob.acharge[ion_species]*prob.cnst.e/units.e` and
`prob.amass[ion_species]*prob.cnst.mp/units.mi`, rounded once to the mesh
precision. A rounded SI mass number cannot always recover the original
normalized mass exactly. Use the mass from this comparison for the
receiving population. Supply a complete normalized trace with amplitude histories, or
omit `rays` and pass the launch keywords to run Raycon once at construction.
This source uses fixed deposition and can coexist with either electron source.
Each configured channel has its own launch budget.

`ion_power` is the managed launch at unit gain. Supply `deposition_scale`
to convert the selected Raycon absorption history into fractions of that
launch. Over-budget calibrated absorption rejects. Both deposition policies
use the same radial and poloidal CIC map as the fixed electron source. Mapped power
is divided evenly among toroidal sectors as energy per unit time per node.
The optional envelope and launch capacity use the same exposure rules as
for electron heating and apply to the ion channel independently.

```text
launched = mapped_absorption + outside_absorption + unabsorbed_residual
mapped_absorption = pending_energy + cumulative_ideal_kinetic_work
stored_kinetic_work = ideal_kinetic_work + signed_storage_residual
```

The unabsorbed residual is the balance of the calibrated launch ledger.
The budget reports last and cumulative launch shares, the pending grid,
kinetic work and its signed storage residual, Cartesian momentum rounding
and remaining launch capacity.

The simulation keeps a private copy of every accepted ion receipt,
including its pending energy at each node and the velocities before
release. Moving energy between nodes may preserve every total while
changing the next kick. An edited receipt invalidates a step, a
diagnostic or a write until the state is restored or reinitialized.
This applies to prescribed and live ion sources and all receivers
of a shared launch.

After smooth RK4 or the second material source half, each positive-weight
interior marker is assigned to its nearest logical node along each axis.
Assignment uses the larger complementary CIC weight, with ties going to the
first support node. Positions, wall contacts and preceding stage currents
are preserved. The endpoint refresh uses the new velocities to compute the
accepted moments and fields.

At each site with at least two eligible markers, let `U` be the mass-weighted
Cartesian velocity, `Kth` the bulk-frame kinetic energy and `W` the site's
available energy. When `Kth > 0`, velocity deviations from `U` are multiplied
by `sqrt(1 + W/Kth)`. For a cold group, markers are assigned from heaviest to
lightest to whichever of two groups currently has less mass. Marker order
breaks equal-weight ties. Groups of mass `M1, M2` acquire a relative axial speed
of `sqrt(2W/μ)`, where `μ = M1*M2/(M1+M2)`. Their opposite axial velocity
increments have zero mass-weighted sum. Both policies preserve ideal
Cartesian linear momentum and add exactly `W` before velocity rounding.
The cold direction is prescribed. A wave momentum or torque transfer law
would require independent physical input.

A sparse site retains its full energy. A site whose candidate rounded
velocities gain no kinetic energy also keeps its energy and the opening
velocities. Later accepted steps can release pending energy even after launch
depletion. Measured positive kinetic work enters the plasma work ledger
separately from the RK and wall terms.

Raw and archive checkpoints bind the selected species and population, shaped
geometry, calibration, power map, envelope and capacity. The source phase
stores the opening and closing pending fields, work, the exposure clock and
the latest pre-kick velocities when a site released energy. Restore checks
each site's opening balance against the cumulative prescribed dose and
replays the latest kick before publishing. Earlier stored work and
momentum must be possible on the marker velocity grid. With velocity
spacing δ at zero, particle mass m and common weight divisor g, impulse
components count units of mgδ and kinetic work counts units of mgδ²/2.
The kinetic count and the sum of the impulse counts have the same parity.

Let M be the total represented mass of the population, N the number
of earlier steps and W the cumulative ideal kinetic work in them.
The squared norm of the saved momentum change cannot exceed 2MNW.
Each exact kick preserves momentum. For a warm group with thermal
energy K and speed scale f ≥ 1, the mass-weighted squared change of
velocities is 2K(f−1)², at most twice its dose K(f²−1). For a cold
group the squared change equals twice its dose. Nearest rounding
errs by no more than the change from the old representable velocity
in each component. Cauchy–Schwarz gives the bound since each marker
can participate at most once per step.

These checks also apply to live receivers, which lack the earlier
maps. For each receiver, the largest balance across toroidal sectors
at each radial and poloidal node gives a lower bound on the common dose.
Their sum cannot exceed the cumulative mapped energy per sector.
Each site that released energy required two distinct positive-weight
markers in that interval. Restore counts sites below the prescribed
dose or, for a live map, below their ring's largest pending balance.
If the total mapped energy exceeds the lower bound from these maxima,
at least one whole ring must have released energy. These counts must
fit the available marker pairs across the earlier intervals.
For a prescribed source, equal delivered exposures identify simultaneous
releases unless the launch had already run out or its gain stayed at
zero. Each group of simultaneous releases must fit one step. Releases
at different exposures must fit distinct steps.
Since each kick takes either the full balance or zero, the remaining
energy at a node must be a sum of consecutive doses ending at the
latest delivery. With one previous step every positive balance on
the same ring must therefore be equal. With more steps, the number
of distinct positive balances on that ring cannot exceed the number
of previous steps. If they are equal, the peak already accounts for
the full dose on that ring. Any excess over the lower bound from all
the peaks must have gone to a ring with fewer distinct positive
balances than previous steps. Only such a ring can supply the extra
releases in the [marker count](../benchmark/measurements/raycon_feedback_2026_12_28/receivers/suffixes/README.md).
For a prescribed map, dividing a partial balance by the local power
also identifies how much exposure followed the
last release. For scheduled power the corresponding gain integral
must occur at a representable clock value. If a zero-gain plateau
gives the same integral at several times, any of those times can
qualify. At material walls each release time must lie on the grid
of two represented half steps. When the balances identify all prior
step boundaries, the duration bounds also respect this split, even
when both rounded clocks already lie on that grid.
With exactly two previous steps, a partial balance identifies
a release after step one. Both durations must then fit the mesh
precision and their exact sum must agree with the saved elapsed
time. If every interior step boundary is identified by a different
partial balance, restore checks the exact unscheduled durations and
replays their clock additions. For scheduled power it bounds each
duration using the rounding intervals of successive clock values and
checks the sum and its spacing against the saved elapsed time. These
checks cannot reconstruct the full earlier history.
The test file below checks one endpoint kick at warm, cold,
sparse, wall and unresolved sites against the formulas above. It also follows
energy that waits at a sparse site until after the launch is spent, with raw and
archive restart before and after the release. These checks
[passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50470611952). Coupled convergence remains open.

## Ion heating with opening-state feedback

```julia
ion_rf = raycon_annulus_ion_heating(mesh, units, problem;
    ion_species=2, population=1, ion_power=launch_power,
    deposition_scale=calibrated_scale, launch_energy=capacity,
    feedback=(flux_surfaces=covered_surfaces, blend_span=(s_lo, s_hi),
              poloidal_samples=64),
    s, theta, kr, kz)
```

Use one singly charged ion population and a Raycon problem with that ion
and a singly charged electron. The prescribed species share the same
`n0`, `na`, and `nb`; their prescribed temperatures can differ. Raycon uses
its own prescribed electron mass in the dispersion. Use reference units
representable in Float64 and set `units.e` to the Raycon problem's charge
reference `problem.cnst.e`. Either annular grid precision is supported.

This mode uses the existing Solovev surface projection. Each sampled
poloidal point must lie in the annulus. At the accepted beginning of the
step, the selected ion deposit supplies the represented CIC number
`S0`, Cartesian first moment `S1`, and trace second moment `S2`.
At each node with physical volume `V` these give

```text
n_i = S0/V
p_i = m_i*(S2 − dot(S1,S1)/S0)/(3V)    when S0 > 0
```

The trace removes local bulk motion before averaging. Zero-support nodes
contribute zero ion number and pressure. The sampled number and both
sampled pressures must be strictly positive. The pressure moments and
accepted electron pressure are averaged over the toroidal sectors and then
projected onto each flux surface. Raycon receives the same quasineutral
number density for ions and electrons. The two temperatures come from
their respective surface pressure divided by surface number density.
Density converts with `units.n0` to m⁻³, and temperature with
`B0²/(1000*mu0*n0*e)` to keV. The scalar ion temperature represents the
trace of the local velocity covariance in Raycon's thermal damping model.
Logarithmic corrections join the prescribed profiles with the same
piecewise quintic interpolation used by electron feedback.

Each interval with positive delivered exposure traces once from these
opening profiles. The latest node map supplies the ion receiver at the
accepted integer-time endpoint. A zero-exposure interval skips tracing;
the receiver can still release previously pending energy. The exact launch
ledger separates mapped ion absorption, outside ion absorption, and the
unallocated residual of the managed ion budget. The residual is a ledger
quantity and includes any launch share outside the selected ion channel.
The launch capacity, when enabled, caps the total debit before the receiver
can consume it. Trace failures, excessive calibrated absorption, and
physical step rejection leave the committed model and budget intact.

Diagnostics include `opening_density_and_temperatures` and the latest
gain-one power map. The opening samples and map are empty and `nothing`,
respectively, on a zero-exposure interval. Raw and archive checkpoints bind
the fixed geometry, species, reference units, calibration and complete launch
settings. Replay uses the retained exact opening surface moments to
reproduce the trace, verify its power map against the launch budget, and
replay the receiver's endpoint kick. [Julia 1.13.5 on `1e7ac3ef`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50460252151)
checked shifted and triangular surface averages against separate quadrature,
ion and electron shares against a port at two temperatures each, and depletion
with restart across restitution and thermal walls in both mesh precisions.

### Multiple live ion species

```julia
ion_rf = raycon_annulus_ion_heating(mesh, units, problem;
    ion_species=3, population=2, ion_power=launch_power,
    deposition_scale=calibrated_scale, launch_energy=capacity,
    feedback=(flux_surfaces=covered_surfaces, blend_span=(s_lo, s_hi),
              poloidal_samples=64, ion_populations=(2=>1, 3=>2)),
    s, theta, kr, kz)
```

`ion_populations` maps every positive Raycon species to exactly one annular
population. Every annular population must occur once. The example binds
Raycon channels 2 and 3 to the first and second populations and selects
channel 3 as the receiver. Raycon also needs one electron channel of charge
`−e`. Each ion's charge must be exactly represented in the shared charge
unit, and its normalized mass must match the bound annular population. The
prescribed density profiles have common `na` and `nb`, and the electron
`n0` equals the charge-weighted sum of ion `n0` rounded to Float64.

The opening-state sampler deposits each population separately and removes
its own local bulk velocity before measuring pressure. Every sampled surface
must have positive number and pressure for every ion and positive electron
pressure. Raycon blends the sampled ion density and temperature profiles in
log space. At any traced flux label it obtains electron density from
`n_e = Σ Z_i*n_i`, where `Z_i` is the charge number. The first logarithmic
derivative is the weighted sum of the ion log-density derivatives. The second
includes their weighted variance. Both use the local weights `Z_i*n_i/n_e`.
Electron temperature comes from the accepted electron pressure divided by
the exact sampled charge number, using the same keV conversion as the
single-ion mode.

Use one calibration for the full trace. Every species' absorption must start
at zero and remain finite and nondecreasing. Total calibrated absorption
across all species must fit the managed launch. The launcher closes the
following ledger exactly for the represented dose.

```text
debit = receiver_absorption_in_mesh + receiver_absorption_outside_mesh
      + other_species_absorption + unallocated_launch
```

Only the chosen receiver's in-mesh share enters the pending grid and kinetic
work. Other species affect the trace and their measured absorption appears
in `last_other_species_absorption` and `cumulative_other_species_absorption`.
The `last_unallocated_launch` and `cumulative_unallocated_launch` fields
record the remaining ledger balance. For this mode the legacy
`unabsorbed_residual` field contains the sum of those two shares.

Raw and archive restore validate the species bijection, replay the latest
full trace from the exact opening surface moments, verify the calibrated
partition and replay the selected receiver's endpoint kick before publishing.
When a separate live electron launch samples the same plasma, both
launches must use the same `PlasmaUnits`. Doubling the reference magnetic
field leaves the inertial length unchanged but multiplies the inferred
temperature by four. Both receivers must also agree on the pressure and
density at each common quadrature row. Restore
compares the ion phase's exact pressure with the interval allowed by
the rounded electron density and temperature. It compares the sum of
charge-weighted ion densities with the electron density, allowing for
rounding at each grid node and after conversion to SI units. One
[projected density](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/ramp/history.md#one-projected-electron-density)
must simultaneously fit the charge bound, round to the recorded
density and give the recorded temperature when dividing the scaled
pressure by that same density. A [short ray outside the
profile blend](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/common/README.md) can give identical
absorption for different opening pressures or densities. The
[coincident density checks](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/limits/README.md)
include reversed D and He order and corrupt records that preserve
the pressure product.

Each live source also checks its opening samples against the available
particles and energy. For a surface row with nonnegative weights w,
let C be the largest w divided by the corresponding ring volume
(one nodal volume times the number of toroidal sectors). A nonnegative
field of volume integral S has a surface average of at most C S.
The fixed particle weights bound each species' number and the total
charge. The opening electron thermal energy bounds the projected
pressure through its factor γ−1. Removing bulk velocity leaves a sum
of ion pressures bounded by two thirds of the opening kinetic energy
times C. These bounds allow for the represented CIC weights, rounding
of the grid density and the independent rounding of both electron
samples. They apply even when a ray misses the profile blend or only
one receiver traces.

Several surfaces can each satisfy the bound while the sum of their
samples would require more particles or energy than the plasma had.
Restore also adds the rows at each node before taking the largest
weight per ring volume. This bounds the sum of the sampled fields,
including overlapping surfaces. The check covers each launch and
the electron pressure and charge shared by launches with different
quadratures. [Neighboring surface differences](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/inventory/shared/contrast/README.md)
are checked in both directions. Each difference is bounded by the
available charge or energy times the largest positive difference
in the two quadrature weights per nodal volume. A [second check](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/inventory/shared/contrast/species/README.md)
bounds the ratio of samples on overlapping rows. Opposing changes
in individual ion pressures must draw on the same kinetic energy.
These checks cannot reconstruct the earlier nodal fields.

Splitting one species into two equal halves reproduced the single-species shares in the
same run. The tests also trace deuterium with helium-4 and compare the electron
density, its first two logarithmic derivatives inside both blends and the share of
each species with independent values. This mixture
[passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50470941122) on Julia 1.13.5.

### Several receivers from one launch

```julia
ion_rf = raycon_annulus_ion_heating(mesh, units, problem, (2=>1, 3=>2);
    ion_power=launch_power, deposition_scale=calibrated_scale,
    launch_energy=capacity, power_envelope=envelope,
    feedback=(flux_surfaces=covered_surfaces, blend_span=(s_lo, s_hi),
              poloidal_samples=64, ion_populations=(2=>1, 3=>2)),
    s, theta, kr, kz)
```

The positional tuple selects at least two receivers from the complete
`ion_populations` mapping. Raycon runs one trace from all accepted opening
species, and target order follows the Raycon species index. A species or
population can receive heat at most once. Both receivers in the example
use the same managed launch and the same `deposition_scale`. A simulation
with additional positive species can include them in the live profile
mapping while leaving them outside the receiver tuple.

Each selected channel deposits its own absorption history in the annulus.
The default uses a common segment midpoint for the CIC weights of all
channels. Resolved deposition uses the common cuts and a separate
absorption profile for each species. The exact debit is the sum of mapped and outside absorption of
every receiver, absorption by the other Raycon species, and the unallocated
launch balance. All channels share the schedule and capacity. A rejected
history or over-budget trace leaves every receiver and the reservoir at
their opening state.

Each receiver's pending grid can release heat only into its own population.
The kick uses the same warm and cold policies as the single receiver and
leaves material-wall release velocities intact. A step with zero delivered
exposure skips tracing and can release previously mapped heat. Diagnostics
list per-receiver power maps, pending energy, absorption and signed
kinetic and momentum rounding residuals, alongside the common launch debit.
Raw and archive restore replay one trace and every receiver's last endpoint
kick before publication. The same run depleted one launch shared by two
equal receivers and restarted it with material walls at both mesh precisions.
The mixture test rebuilds every site's kick for two receivers of different charge,
mass and temperature, with one of them missing from part of the annulus, and
checks that an over-budget trace leaves the plasma and the ledger unchanged.

Source: [`src/raycon/annulus_heating.jl`](../src/raycon/annulus_heating.jl),
[`src/raycon/annulus_resolved_deposition.jl`](../src/raycon/annulus_resolved_deposition.jl),
[`src/raycon/annulus_feedback.jl`](../src/raycon/annulus_feedback.jl),
[`src/raycon/annulus_ion_heating.jl`](../src/raycon/annulus_ion_heating.jl),
[`src/raycon/annulus_ion_feedback.jl`](../src/raycon/annulus_ion_feedback.jl),
[`src/raycon/annulus_multi_ion_feedback.jl`](../src/raycon/annulus_multi_ion_feedback.jl),
[`src/raycon/annulus_joint_ion_heating.jl`](../src/raycon/annulus_joint_ion_heating.jl),
[`src/models/toroidal_annulus_ion_rf.jl`](../src/models/toroidal_annulus_ion_rf.jl),
[`src/models/toroidal_annulus_joint_ion_rf.jl`](../src/models/toroidal_annulus_joint_ion_rf.jl),
[`src/electrons/annulus_rf_heating.jl`](../src/electrons/annulus_rf_heating.jl).
Tests: [`test/raycon/annulus_heating.jl`](../test/raycon/annulus_heating.jl) maps the power
of given rays, [`test/electrons/annulus_rf_heating.jl`](../test/electrons/annulus_rf_heating.jl)
checks schedules and launch limits, and
[`test/models/toroidal_annulus_ion_rf.jl`](../test/models/toroidal_annulus_ion_rf.jl) checks the
heat that ions take. The feedback checks in
[`test/raycon/annulus_feedback.jl`](../test/raycon/annulus_feedback.jl) use one flux surface and one launch in a deuterium plasma. They
compare the surface weights with a separate quadrature, samples equal to the
prescribed profiles with the prescribed sources, and the absorbed fractions with a
Python port of the tube equations to 1e-5, at the prescribed temperature and with it
doubled. Splitting the deuterium into two identical species must keep the absorbed
power, for one receiver and for two. Electron, single-ion and joint models also
deplete a finite launch and restart.
