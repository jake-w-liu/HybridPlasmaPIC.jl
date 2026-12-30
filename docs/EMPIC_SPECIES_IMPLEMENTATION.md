# Periodic electromagnetic species collections

`EMPIC` (1D–3D) and `EMPIC1D` (planar `Ex/Ey/Bz`) accept an ordered vector of
particle populations with arbitrary finite charges and positive masses. All
populations share one charge/current sum and one spectral Maxwell solve. This
page covers the collection API, the three kick schedules, diagnostics,
checkpoints, charge capture and the numerical range limits of the periodic
electromagnetic solver. Qualification status is tracked in
[P29 of the package status](OPENCODE_PACKAGE_STATUS.md).

Related pages: [collisional EMPIC](COLLISIONAL_EMPIC.md) (local Coulomb
collisions on synchronous, dividing or persistent collections) and
[coupled error control](EMPIC_COUPLED_ERROR_CONTROL.md) (the `error_control`
keyword).

## API and population rules

```julia
EMPIC(g, species; mobile = trues(length(species)), background_charge = 0,
      neutrality = :require, charge_rtol = 64eps(T), c = 5, shape = CIC(),
      n_sub = 1, relativistic = false,
      species_stride = nothing,                       # dividing schedule
      species_dt = nothing, event_budget = nothing,   # persistent schedule
      species_adaptive = nothing, species_dt_min = nothing,
      schedule_limits = nothing, error_control = nothing)
EMPIC1D(g, species; ...)          # same keywords, FourierGrid{1}
init_empic!(state, species)
step_empic!(state, species, dt)
electromagnetic_diagnostics(state, species)
charge_conservation_residual(state, dt_sub)
```

Source: `src/models/empic_collection.jl`. Requirements and behaviour:

- CPU `Float32`/`Float64` grids, shapes `NGP`, `CIC`, `TSC` or `PCS`.
  `error_control` rejects `NGP`. Cubic `PCS()` uses four nodes per axis and
  retains repeated terms on short axes.
- Mobile populations kick and drift; fixed populations (`mobile[s] == false`)
  need stored-zero velocity, deposit charge only and never change.
- The original `q` and `m` of each population reach the canonical Boris,
  priming and deposition owners, even when `q/m` is not representable.
- `background_charge` is a fixed uniform charge density. `neutrality=:require`
  checks exact physical neutrality with the electrostatic-collection tolerance;
  `:neutralize` supplies a uniform compensator that diagnostics report. Neither
  changes particle weights.
- `EMPIC1D` needs every stored `v_z` to be zero: `Ez/By` are not evolved. Use
  `EMPIC{1}` for both transverse polarizations.
- `relativistic=true` uses the canonical relativistic prime/kick and its
  supported stored-output velocity domain.
- `init_empic!` binds the ordered population identities and expects physical
  full-time velocities. Replacing or reordering populations requires
  reinitialization. Growth requires new velocities at the population's existing
  half level; persistent schedules require reinitialization after any source edit.
- Particles, physical fields and the clock publish only after the whole call
  succeeds. Scratch and shared FFT buffers may change on rejection. Concurrent
  calls need independent states, populations and grids.
- The integer-count electron/ion constructors keep their own contract and
  checkpoint layout.

## Ordinary-store admission

Every population and particle leaf, including fixed populations, must be
ordinary writable CPU storage that exposes aliases. Known read-only
`Base.Experimental.Const` and atomic-only storage reject through standard wrapper
parents. Particle leaves must also be injective: a strided view in which several
logical entries share one backing cell rejects before staging or restore.
Writable vectors, non-atomic `Memory` and writable views/reinterpretations are
supported. OS-level protection changes and custom setter side effects are outside
the publication guarantee. The same check serves electrostatic collections.

## Synchronous schedule (default)

With no schedule keyword, every mobile population gathers the same old fields,
kicks and drifts at every fast substep `h = dt/n_sub`. Velocities and `B` share
the fast half level. Variable `dt` and changes to `n_sub` keep the preceding fast
interval for centering. `EMPIC1D` always carries schedule metadata, with all-fast
strides by default.

## Dividing schedules

`species_stride` gives each mobile row a positive integer `r_s` dividing
`n_sub = M`; fixed rows are 0. With `h = dt/M` and `H_s = dt/(M ÷ r_s)`:

- species `s` kicks at zero-based fast indices `j` divisible by `r_s`;
- every mobile population drifts and deposits charge and current at **every**
  `h`, including intervals without a kick;
- first-step priming uses `H_s/2` for each velocity and `h/2` for `B`; later
  kicks join the old `H_s/2` and new `H_s/2`;
- diagnostic offsets are `-last_species_dt[s]/2` for velocity and
  `-last_sub_dt/2` for `B`. These are nominal: rounded `H_s` need not equal
  `r_s*h`.

`set_empic_schedule!(state; n_sub, species_stride)` (generic) and
`set_empic1d_schedule!` (planar) change future strides at a completed step
boundary; `nothing` keeps the current value. The proposal is validated before
any change, and previous species and magnetic histories are kept. A default
generic state (constructed without `species_stride`) cannot be switched to a
dividing schedule; construct a new state. An explicit all-ones stride is
bitwise identical to the unscheduled collection.

The recorded `n_sub` and strides can already describe **the next step**.
For a completed step the reader and live phase checks find an integer count
`m` with `last_dt / m == last_sub_dt` in the stored precision. Every mobile
history must equal `last_dt / k` for a divisor `k` of the **same** `m`.
The check allows adjacent counts with the same rounded division. There must
be a nonnegative opening clock from which `m` successive fast additions
each advance and end at the saved time. The opening itself is absent from
these schemas. The reader tries `time - last_dt` first, then searches the
ordered floating-point values. Replaying a long sequence skips runs of
equal increments. This accepts earlier variable intervals and nonzero
clock origins. Schema 1 uses the same field-count test without separate
kicks. These checks cannot recover the earlier clock history or identify
which of several admissible partitions was used. The
[clock controls](../benchmark/measurements/empic_planning_2026_12_27/README.md#reaching-a-saved-clock)
include impossible checkpoints and nonzero opening clocks.

### Choosing a dividing schedule

`plan_empic_schedule` chooses the lowest weighted work among a finite list
of `n_sub_candidates`. Give `species_dt_max` for every population and a zero
entry for each fixed population. `field_dt_max` bounds the fast field
interval. The planner checks the actual represented division, exact
spacing between scheduled kicks, and the opening kick across the carried
species or magnetic half levels. Both the exact sum of the two stored
half intervals and its rounded kick must fit the ceiling. The receipt
reports them in `exact_first_species_kick_dt` and `first_species_kick_dt`.
Equal costs favor fewer fast steps.

```julia
mobile = [true, true, false]
plan = plan_empic_schedule(g, populations, 0.24;
    mobile, species_dt_max=[0.08, 0.12, 0.0], field_dt_max=0.04,
    n_sub_candidates=4:24, event_budget=80)
model = EMPIC(g, populations, plan)
init_empic!(model, populations)
step_empic!(model, populations, plan.dt)

next = plan_empic_schedule(model, 0.20;
    species_dt_max=[0.08, 0.12, 0.0], field_dt_max=0.04,
    n_sub_candidates=4:24)
set_empic_schedule!(model, next)
step_empic!(model, populations, next.dt)
```

The planar equivalents use `EMPIC1D(g, populations, plan)` and
`set_empic1d_schedule!(model, plan)`. Planning from a grid uses the opening
phase at time zero. Planning from an initialized dividing collection uses
its current roster and accepted timestep history. An uninitialized state
accepts an explicit roster through `plan_empic_schedule(model, populations,
dt; ...)` and the setter's `species` keyword. The setter verifies the
precision, roster and completed boundary. A plan keeps weak references to
the populations in order. A new vector of the original objects works.
Replan after replacing or permuting populations or changing their charge,
mass or count. This keeps each ceiling attached to its species even when
two populations have equal counts. Use the recorded `plan.dt` for
the planned step, and replan when the requested duration or phase changes.

The receipt reports the represented field and species intervals, the
opening kicks, and the projected time from repeated fast clock additions.
Its exact cost uses `cost_weights=(field=1, charge=1, transport=1, kick=1)`.
The weights apply to field steps and magnetic priming, charge marker
visits, mobile drift/current marker visits, and marker kicks and primes.
With `M` field intervals, the collection deposits charge at the opening
and at each of the `M` endpoints. Later intervals reuse the preceding
endpoint, so the charge term counts `(M + 1) * N` visits for `N` markers,
including fixed populations. [The measured counts](../benchmark/measurements/empic_planning_2026_12_27/README.md)
show how this can affect both the selected strides and budget feasibility.
`event_budget` caps field intervals, magnetic priming, population kicks and
population priming. `cost_budget` caps the weighted total. `search_budget`
caps candidate and trial-divisor checks. A failed search or application
leaves the accepted phase intact.

The ceilings and weights are supplied by the caller. The result estimates
scheduled work and applies to the dividing leapfrog owner. Persistent kick
deadlines and the coupled error controller retain their own cost and
acceptance rules. Checkpoints retain the selected strides and carry history
in the existing dividing schema.

[The hosted schedule checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49449741312/job/152219955026)
passed 618 assertions, including 40 for weighted selection, carried
half-level ceilings and stale plans across both owners and precisions.

## Persistent nondividing schedules

`species_dt = H` (one finite positive cap per mobile row, zero for fixed rows)
with a positive `event_budget = K` selects a persistent calendar. It is mutually
exclusive with `species_stride`. `H` need not divide the macro step or be a
multiple of the field interval.

- An exact rational `source_time` orders base edges `tau_start + j*Q(dt)/M`,
  pending species deadlines and the macro endpoint. Equal deadlines coalesce;
  tiny distinct events reject rather than being merged.
- Each row carries `(H, a, b)` with `b - a = Q(H)` and `a <= source_time <= b`.
  Its nominal velocity time is `(a + b)/2`, so the reported offset can have
  either sign. `public_clock_defect = Q(time) - source_time`.
- All due rows gather the same old fields before a field update; every mobile
  row drifts and deposits at every field segment.
- `event_budget` bounds field segments plus kick decisions per call; exhaustion
  rejects the whole step. Zero `dt` consumes no event.
- The setters update `species_dt`, `species_adaptive`, `species_dt_min`,
  `schedule_limits`, `event_budget` and `n_sub` for future kicks without
  retiming pending intervals. They cannot switch between synchronous, dividing
  and persistent owners.

**Adaptive rows.** `species_adaptive` (Bool per row) needs a positive
`species_dt_min` and `schedule_limits = (rotation, electric, travel, growth)`,
all positive and finite with `growth >= 1`. At a due kick, `E1`, `B1` and `V1` are
the largest particle L1 magnitudes of gathered fields and stored velocity.
Starting from the cap (after bootstrap, at most `growth * previous H`), `H` is
halved until

```
H*abs(q)*B1 <= rotation*m
H*abs(q)*E1 <= electric*m*c
H*V1        <= travel*minimum(dx)
```

The step rejects if `H` falls below `species_dt_min` or the halving budget is
exhausted. This is a sampled-state resolution rule, not truncation-error
control; use `error_control` for that.

**Report.** Diagnostics return `source_time`, `public_clock_defect`,
`species_dt`, `last_species_dt`, `last_kick`, `next_kick` and
`last_schedule_report`. The report holds per-segment partitions, kick decisions,
charge endpoints, current impulses, exact field work and
`field_defect = field_after - field_before + work_used`, which is measured, not
forced to zero. It stores O(K × mesh) operands.

Diagnostics, checkpoint capture and restore recompute the continuity
residual of each retained segment from its charge endpoints, corrected
current and represented interval. The stored residual must agree exactly.
Use matching Fourier arithmetic for replay. Different plans or backends
that produce different rounded residuals can reject a file. This check
adds one continuity evaluation per retained segment at these boundaries.

## Relativistic diagnostics

With `relativistic=true`, `electromagnetic_diagnostics` reports physical moments
at the stored half-time velocities: momentum `sum(w*m*gamma*v)` and kinetic
energy `sum(w*m*(gamma-1)*c^2)`, with field energy counted once. Energy uses
`(gamma-1)c^2 = |v|^2 * gamma * (gamma/(gamma+1))` to avoid small-speed
cancellation; an unresolved enclosure falls back to exact evaluation of the
whole collection sum. `kinetic_energy_relativistic(species, c)` and
`total_momentum_relativistic(species, c)` accept collections
(`src/integrators/extrapolated_leapfrog.jl`,
`src/diagnostics/relativistic_moments.jl`).

## Checkpoint schemas

Source: `src/io/empic_collection_checkpoint.jl` and
`src/io/empic_coupled_error_control_checkpoint.jl`. The archive container stays
at version 4.

| Owner | Tag | Schema | Extra keys |
| --- | --- | --- | --- |
| Generic synchronous | `:empic_collection` | 1 | none (schedule keys reject) |
| Dividing (generic or `EMPIC1D`) | `:empic_collection` / `:empic1d_collection` | 2 | `schedule_policy=1`, `species_stride`, `last_species_dt` |
| Persistent | same | 3 | `schedule_policy=2`, `phase_policy=:persistent_event`, `event_proposal`, `event_phase` |
| `error_control` | same | 4–15, or 16–27 with the second Maxwell correction | `schedule_policy=3`, `phase_policy=:full_time_coupled` (see [controller persistence](EMPIC_COUPLED_ERROR_CONTROL.md#receipts-budgets-and-persistence)) |
| `error_control` with [fixed radix-2 transforms](EMPIC_COUPLED_ERROR_CONTROL.md#fix-the-order-of-fourier-arithmetic) | same | 28–31, or 32–35 with the second Maxwell correction | same full-time policy, with `spectral_plan=:fixed_radix2_v1` and a signature covering the roots |
| `error_control` with [stable projection](EMPIC_COUPLED_ERROR_CONTROL.md#stabilize-charge-current-and-fourier-projections) | same | 36–67 | append `source_projection=:stable_v1` to the corresponding policy in 4–35, adding 32 to its schema |

`EMPIC1D` payloads also require `polarization=:ex_ey_bz`. A dividing
destination can migrate valid schema 1 for its own collection kind. Each
mobile population gets stride 1 and uses the saved `last_sub_dt` after a
completed step. Immobile populations get stride 0. A default generic
destination rejects schema 2.
Persistent and coupled payloads do not migrate across owner kinds. Scalar,
generic and planar layouts never interchange. Restore validates and detaches the
incoming state before publishing the saved charge arrays verbatim.

For an initialized schema 3, the next field segment must open with the charge
that the previous segment left. Both readers deposit the saved particles on
scratch arrays and require exact agreement with `rho_np1`. At step zero,
`rho_n` must also agree and all currents must be zero. Moving even a fixed
marker can change a cell's charge while preserving the total and every
saved continuity residual. The [restart checks](../benchmark/measurements/empic_schedule_2026_12_27/endpoint.md)
cover both formats and the cost of this extra deposition. This check cannot
identify an edit that leaves the deposited charge unchanged. Synchronous and
dividing collections allow particle edits between steps.

## Charge capture

The deposited charge snapshot `rho` is reconciled so its total matches the
particles exactly up to final cell rounding:

1. Deposit the raw charge from the represented shape coefficients.
2. Compute the target `Qgrid = (exact signed sum of w*q + background)/V`, where
   `V` is the exact product of the stored cell widths (not the rounded
   `prod(dx)`). Collections use zero under `:neutralize`.
3. Shift every cell by `delta = (exact sum(raw) - Qgrid)/Ncell`, rounding each
   `raw[I] - delta` once.

The total charge error is then the sum of the final cell-rounding errors.
Legacy scalar `EMPIC`/`EMPIC1D` reconcile only finite built-in-shape results;
custom shapes keep raw semantics and nonfinite values propagate. Collections
reject nonfinite charge. Code: `_empic_reconcile_charge!` and
`_empic_charge_density!` in `src/models/full_pic.jl`, `_empic_charge_sum!` in
`src/models/empic_collection.jl`. Validation case 20
(`validation/20_empic_transverse_dispersion_2d`) checks continuity to `1e-8`.

### Cancellation between populations

A small signed source can disappear before the uniform correction.
For the built-in shapes the unmetered host sum flags a node if
the partial charge after an addition has magnitude at most
`sqrt(eps(T))` times a nonzero scale. For two terms the scale is
the magnitude of the previous partial charge. For three or more
terms, counting any nonzero background, it is the running sum of
absolute contributions including the latest addition. This catches
[several moderate cancellations](../benchmark/measurements/cumulative_charge_2026_12_27/README.md)
that together hide a unit of charge. It costs one extra grid for
these larger sums. The replay
combines all signed marker terms at that node with exact represented
shape factors, divides by the exact volume, adds the background and
rounds once. A perfectly mirrored pair can cancel without exact replay.
[Many visits to one node](../benchmark/measurements/dense_reaction_2026_12_28/README.md) can
also accumulate an error larger than the relative screen. When enough
markers or repeated images could reach one node, the solver counts
actual stencil visits per node and screens against the accumulated
roundoff bound. This count also applies to signed midpoint currents.
The scalar interface also handles signed marker weights, for which the
whole charge deposit uses exact sums. Three colocated NGP electrons
with weights `[2^p, 1, -2^p]` and `p = precision(T)` now deposit
`[-1, 0]` on two unit cells. Previously the uniform correction gave
`[-0.5, -0.5]`.

[Physical and numerical checks](../benchmark/measurements/signed_charge_2026_12_27/README.md)
cover Float32 and Float64, the implicit spectral solver and the raw
electrostatic source. A uniform correction still cannot repair every
local rounding error. Earlier metered schedules keep their original
source arithmetic for replay. Existing unmetered files retain their
layout. Corrections can change subsequent steps, and the persistent
reader refuses an incompatible stored endpoint when its fresh
charge deposit disagrees. Recompute such states from an earlier
consistent checkpoint.

### Signed midpoint current

For unmetered serial collections the same issue can arise in any
velocity component, even within one population. The midpoint deposit
tracks the sum of absolute marker contributions at each node. For a
nonzero sum, if the current magnitude is at most `sqrt(eps(T))` times
that sum, it recomputes the signed products of the stored charge,
weight, velocity and shape factors together before scaling by volume.
The planar model also checks the mean longitudinal current before
solving continuity. The implicit spectral stepper screens the midpoint
current inside the residual evaluation.

The [moving neutral distributions](../benchmark/measurements/midpoint_current_2026_12_27/README.md)
gave zero current and fields in both precisions. The screen targets
severe cancellation. Other rounding errors remain possible. These
changes retain the checkpoint layout but may change a subsequent
step. The coupled controller uses its [own arithmetic policy](EMPIC_COUPLED_ERROR_CONTROL.md#stabilize-charge-current-and-fourier-projections).

## Numerical range limits

These repairs keep the ordinary operation order and results, and switch to an
exact or scaled evaluation only when a range-sensitive stage is detected.

- **Maxwell update.** Range loss in `c^2`, the magnetic product, the force, the
  increment or the result triggers exact evaluation of the complete
  electric-field expression. The 1D and 1D–3D solvers share this path; nonfinite
  inputs still reject.
- **Spectral derivatives.** The canonical FFT call runs first. Range-sensitive
  inputs are split into disjoint, exactly scaled binary bands whose signed
  scales are carried through magnetic priming, centering and advancement
  (`_em_curl_parts!`). Each derivative keeps at most `cld(hi-lo+1, width+1)` band
  arrays, with no persistent cache. Derivatives stay at FFTW precision: modes lost
  to FFT cancellation are not recovered.
- **Longitudinal projection.** Periodic electrostatic Poisson and EMPIC Gauss
  use scaled forward and inverse transforms when their inputs or modes cross
  the FFT range guard. Gauss and magnetic projection retain the original
  exact mean in each DC/Nyquist parity class on that route. Components outside
  the spatial dimensions remain untouched. Poisson assigns zero to the
  excluded modes, including a uniform charge background.
- **Continuity diagnostic.** `charge_conservation_residual` evaluates the
  complete density plus `dt*div(J)` expression on range-sensitive inputs that the
  canonical spectral operators admit. It keeps true DC drift visible and excludes
  only non-DC null modes. Pass the substep `dt_full/n_sub`.
- **Current correction.** When the raw current, density change or spectrum
  reaches the FFT range guard, the general and planar solvers rebuild
  `Δρ = ρ_after - ρ_before` exactly from the stored endpoints. A scaled
  forward transform feeds the complete modal current law
  `i k·Ĵ = -Δρ̂/dt`. General `EMPIC` preserves the exact DC sum of the
  raw current. `EMPIC1D` includes the represented mean current before final
  spatial rounding. Inputs supported only on DC and excluded Nyquist modes
  skip the forward FFT. For mixed inputs, the range path subtracts the
  exact midrange in each DC/Nyquist parity class before transforming. This
  removes the common offset without increasing the largest absolute input
  component in that class.

**Banded FFT inverse.** For each current component, let `M` be the largest odd
part of the real and imaginary denominators. The inverse extends `M` to their
least common multiple `C` while `C ≤ M*2^w`, with
`w = max(1, precision(T) - ceil(log2(N)) - 2)` for `N` cells. It then
transforms the conjugated spectrum in dyadic bands and divides by `C*N`.
If the LCM would exceed the bound, each spectral component is truncated
on a dyadic lattice with spacing one eighth of the smallest subnormal.
The normalized inverse then adds less than `sqrt(2)/8` of the smallest
subnormal of absolute truncation error per output, before FFT roundoff.
The banded path remains available to coupled states constructed with
`extended_spectral_range=true`. Existing schemas 4–11 replay their original
transforms and work counts.

Tests: `test/models/full_pic.jl` (field equations, projection, current correction,
continuity diagnostic, total charge and field energy with numbers of every size),
`test/models/empic.jl` (one light wave, one step of scattered particles and extreme
units) and `test/models/empic_species.jl` (charges and currents of several species).

### Nearly longitudinal field and current modes

On an active axis, subtracting a large longitudinal seed from itself
could leave an electric field of 32 for zero charge in a four-cell
box. [Fourier mode and initialization tests](../benchmark/measurements/projection_2026_12_27/README.md)
now give zero. A single active direction is solved directly. Oblique
modes with severe cancellation use a compensated determinant or an
exact projection. The tests include solved currents, magnetic fields
and both precisions. In a [coupled run](EMPIC_COUPLED_ERROR_CONTROL.md#stabilize-charge-current-and-fourier-projections)
choose `source_projection=:stable_v1` to use the same projection.
Schemas 4–35 replay their original projection and can still lose these
cancellations. [Restart checks](../benchmark/measurements/coupled_projection_2026_12_27/README.md)
cover both policies, including a zero-weight marker at the field maximum.

### Cancellation in the range fallback

On grids containing an axis other than 1, 2 or 4 cells, a native FFT can
lose the small transverse part of a nearly longitudinal current before
projection. A [5×5 audit](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/295e56d0369b99700be261683c5802124f6eb7b2/docs/CONTINUITY_DIAGNOSTIC_RANGE_PLAN.md)
found relative errors of 0.59–1.58 across six such cases.

For unmetered range recovery and [coupled controllers](EMPIC_COUPLED_ERROR_CONTROL.md)
with `extended_spectral_range=:integer_fft_v1`, [integer transforms](../src/models/empic_integer_fft.jl)
carry the forward and inverse data on fixed-point lattices. The mode projector
uses rational arithmetic between them. Roots use integer series for Machin's
formula, sine and cosine. Each axis uses a radix-two transform, a direct sum
for short non-power-of-two lines, or Bluestein convolution. Scratch storage
grows linearly in the cell count at fixed precision. No plans persist across
calls. The residual projects the density in physical space by subtracting
the parity-class means and restoring DC, so a pure Nyquist increment gives
an exact zero denominator before the unit fallback.

The lattice spacing starts below the smallest subnormal and includes extra
places for the grid size, wave-number and timestep gain and, in the residual,
a small density denominator. This is a finite-precision method. Exact rounding
at an arbitrary tie or overflow threshold is unproven. The ordinary FFTW
path, grids with Gaussian-integer roots only and coupled schemas 4–11
keep their existing transforms. [Their test](../test/models/empic_integer_fft.jl)
compares transforms of rational numbers with direct sums, for each kind of axis
length. [The field tests](../test/models/full_pic.jl) compare the projection, the
current correction and the residual with exact results.

The [complete-call campaign](../benchmark/empic_continuity.jl) compares ordinary
planar and D1–3 corrections and residuals with the pre-repair revision. Values,
allocated bytes and allocation counts must match on three warmed calls. The
exceptional matrix uses exact quarter waves on 8³, 12³ and 16³ grids with
both precisions. It checks the current projection and divergence against
analytical amplitudes and records time and allocation per operation.
`peak_rss` is the process high-water mark through that row.

On [Julia 1.13.5 at `72b341d6`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49439618504/job/152185389390),
all 48 ordinary samples matched and all 18 exceptional cases passed.
The largest measured allocations were 636,198,208 bytes for the residual
and 1,526,770,472 for correction, both for the Float64 density case on
12³ cells. Skipping empty transform lines, zero factors and modes with no
sources [preserved every stored output](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49442334545/job/152194662609)
at `e61cb75a`. Compared with `72b341d6` in the same process, allocated bytes
fell 6.3–78.9% for residuals and 5.2–83.2% for corrections. Allocation counts
fell in all 18 cases. The largest correction still allocated 1,442,486,720
bytes in total. This is cumulative allocation, distinct from peak memory.

At [`2ff996c7`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49444648458/job/152202538492),
each transform reuses two GMP integers for the full-width products. Shifted
results own their storage. Exact quarter turns use a component swap and sign
change. All 378 checks and both complete-call comparisons passed. Every
exceptional result matched both fixed-point baselines with fewer bytes and
allocations. The largest measured residual allocated 200,115,160 bytes and
the largest correction allocated 488,412,536 bytes.

| Baseline | Residual bytes saved | Correction bytes saved |
| --- | ---: | ---: |
| `72b341d6` | 37.8–79.2% | 38.4–83.5% |
| `e61cb75a` | 1.1–66.5% | 1.3–66.3% |

Successive nontrivial axes of equal length now share one plan and line
within each transform. The Bluestein path forms DC and Nyquist from even
and odd sample sums and omits their final chirp products. The additional
`empic-plans.log` comparison requires unchanged stored outputs and lower
byte and allocation counts than `16062804` on every exceptional case.

[Julia 1.13.5 at `c57ddeb6`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49457448279/job/152245923609)
passed 561 regression checks and all three baseline comparisons. Across
the 18 exceptional profiles, plan reuse and parity sums reduced allocated
bytes by 1.2–48.3% for residuals and 1.3–48.7% for correction against
`16062804`. The largest measured calls allocated 180,082,344 and
440,141,776 bytes respectively. Both operations allocated fewer objects
in all 18 cases.

The [mixed-mode campaign](../benchmark/empic_mixed_modes.jl) uses independent
quarter waves in the xy and yz planes on an 8×12×16 grid. Their wave
vectors have different lengths, and the second has a negative z component.
Each case checks the divergence or the full three-component projection
against the sum of the two analytical solutions at the stored wave numbers.
It uses the same normwise bound as the cubic campaign. Each operation,
amplitude and precision runs in a fresh process. The RSS measurements
include Julia and compilation through warmup and through the measured call.
Neither includes the subsequent rational comparison.

[Julia 1.13.5 at `d758acbe`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50433920738/job/155613830267)
passed 449 regression checks and all eight mixed-mode comparisons. The four
reported residuals matched the analytical ratio exactly. Maximum relative
correction errors were `3.13e-8` for Float32 and `3.71e-17` for Float64
(rounded up). Process peaks ranged from 629,166,080 to 689,979,392 bytes.
Every peak was already reached during warmup. The measured calls still
allocated 14,452,816–95,610,504 bytes.

## Tests

- `test/models/empic_species.jl`: exact motion, energy and momentum of uniform
  beams with common, dividing, persistent and adaptive intervals. It compares
  collections in any order, with tracers, with the scalar model for NGP, TSC and
  PCS in both precisions. It checks that charge and current are added over the
  species before rounding, restarts of schemas 1–3 also into species of another
  size, and rejected steps and collections.
- `test/models/empic.jl`: the scalar model against the dispersion relation of light
  waves and the discrete equations of scattered particles, also after a change of
  the step.
- `test/models/empic_schedule_planning.jl`: cost, feasibility and limits of a
  planned dividing schedule.

## Limits

- No exact discrete energy, momentum, temporal-order or nonlinear stability
  theorem for any schedule.
- Spectral Nyquist null space and FFT conditioning apply to every continuity
  claim; see the range limits above.
- Coupled schemas 4–11 and the corresponding layouts in 16–23, 36–43
  and 48–55 retain the FFTW cancellation limit in the range fallback.
  The isolated recovery measurements exclude the full coupled controller.
  That controller's cost and the wider qualification of the extended range
  policy remain open.
- [Exact moments](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50466360891)
  on Julia 1.13.5 cost 0.6–1.4 µs per marker in 3D CIC when a density leaves the
  native range, against 0.08–0.09 µs inside it. They cost 7.1–13.8 µs before
  their integer sums, with identical results.
- These collections are periodic and CPU-resident. Nonperiodic boundaries and
  source growth under persistent schedules are not supported. Distributed
  EMPIC is covered in [DISTRIBUTED_EMPIC_IMPLEMENTATION.md](DISTRIBUTED_EMPIC_IMPLEMENTATION.md).

## Schedule checks on a single CPU

The [wave and restart measurements](../benchmark/measurements/empic_schedule_2026_12_27/README.md)
cover cold pair and unequal charge-to-mass waves, the response to changes
in timestep, grid and marker count, complete step costs, historical readers
and invalid histories. They supplement the P29 record below. The wave
examples use periodic CIC particles moving in self-consistent fields with
one resolved wave vector along x. Several ranks, devices and sources are
outside the scope of these measurements.

## Package gates

Record of P29 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers periodic electrostatic and electromagnetic species collections on one CPU
process, with common, dividing and persistent intervals. The coupled error control
belongs to P30. Collisions, sources, boundaries, several ranks and devices belong to P31.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | Equations, normalization, time levels, shapes, precision and limits are in this guide and in [Electrostatic species](ELECTROSTATIC_SPECIES_IMPLEMENTATION.md). |
| G2 architecture | pass | Every population uses the push, the deposition and the field solve of the scalar models. |
| G3 discriminators | pass | Seeded faults change one operation at a time: [collections and their checkpoints](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51365711268) 47 of 60 noticed, [collections with coupled control](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51358978505/job/158673944550) 42 of 60, [electrostatic models](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51371758715) 50 of 60, [scalar electromagnetic model](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51371766519) 43 of 60. The gaps found this way have tests. The other faults changed a repeated check, the choice between two equal calculations, the margin of an error bound, or a part that other files test. |
| G4 independent result | pass | The tests compare uniform beams with their exact motion for every schedule, and electrostatic steps with a second leapfrog. Collections reproduce the damping of electrostatic waves in case [37](../validation/37_production_electrostatic_kinetic_damping/README.md), the thermal Weibel instability in case [38](../validation/38_production_thermal_weibel/README.md) and whistlers with mobile ions in case [39](../validation/39_production_mobile_whistler/README.md). |
| G5 failure | pass | The tests named "rejected" or "refused" check that such a step leaves particles, fields, clocks and schedules unchanged. |
| G6 persistence | pass | Raw and archive files of every schedule continue with the same bits, also into other objects, and damaged files are refused. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51376549071) passed at `ca9a25ae`. A later test of a background that cancels the charge up to rounding [passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51382311388) at `5eedae97`. |
| G8 backends | not applicable | These collections are serial. Several ranks and devices belong to P31. |
| G9 resources and review | pass | SPECIES-COST-001 in the [cost record](DEEP_DEBUG_TRACKER.md) gives paired times and allocations with equal bits, for electromagnetic and electrostatic steps. |
| G10 documentation | pass | This guide, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
