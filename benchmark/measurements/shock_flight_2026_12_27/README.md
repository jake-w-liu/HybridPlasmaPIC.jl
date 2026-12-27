# Shock flights and pressure transport

These serial CPU controls cover F24 and F34 in P26. The baseline is
`7b3efdc95df41037c7675a6be85d0ea208ca03ab`. The [flight contract](contract.md)
preceded the change. The pressure and inlet overflow tests followed
during review. No published limit, checkpoint version, bath selection
rule or caller option changed.

## Why the crossing matters

Take a unit box with no fields, time step 1 and an ion at
`prevfloat(1)` with normal speed `3eps(T)/4`. It reaches the upstream
face at time 2/3. Its endpoint rounds to 1. The previous implementation
kept the ion. The reflecting-wall model should remove it, while a
Leroy bath with a cold inflow of speed 1 should put its replacement at
2/3 after the remaining third of the step. Starting exactly on the
face with outward speed `5eps(T)/4` and inflow speed 1/2 instead gives
a full return flight to 1/2. Subtracting the face from the rounded
endpoint used to give 0.6. With inflow speed 1.125 the same subtraction
hid a second crossing.

The solver tests the signed endpoint and clearance from the far face
before rounding can erase a crossing. It uses the native path away from
the faces. Ambiguous cases use certified two-component arithmetic and
exact rational fallback. An exact zero or exact box-length landing keeps
the original tie rule. The normal components for newly injected markers
include the original random age. When the full swept slab overflows,
the sampled partial flight can still fit. IDs and draws remain consumed
when an injected marker leaves in the same step.

A second, independent witness starts eight stationary ions at cell
centres in an eight-cell box with unit density, zero field, fixed ends
and uniform pressure at `floatmax(T)`. The physical pressure rate is zero.
Doubling the centre pressure in the narrow second difference used to
overflow. Individual advective fluxes can also overflow at unit speed
even though the divergence vanishes. When native transport produces a
nonfinite rate, the solver checks the inputs. For uniform pressure and
velocity only heating contributes. Other affected profiles use the same
limiter and stencil over exact rational inputs. An unrepresentable net
rate still rejects the step. This remedy applies to the transport rate,
without extending the range of arbitrary RK4 stages or the magnetic solve.

## Evidence

* [Public witnesses](edge.jl) passed 4/12 on the [baseline](edge_before.txt)
  and 12/12 [afterward](edge_after.txt). The two precisions reproduce the
  same four original failure modes. These deliberate stress cases include
  128 simultaneous hidden exits. The corrected wall steps took 8.4 and
  9.5 µs with zero allocation. Leroy took 17.9 and 21.0 µs and allocated
  192 and 256 bytes. Before the fix neither batch processed any exits.
  The nine-node maximum-pressure cases took 6.0 µs in each precision.
  The full-slab overflow cases cost 2.2 and 2.0 µs, with 2,128 and 3,136
  bytes allocated. Timings exclude setup.
* [Rational controls](oracle.jl) covered [23,008 flights](oracle.txt).
  Endpoint signs and losses must agree exactly. The arithmetic budget for
  positions within two box lengths and all retained arrivals is
  `16 eps(T) L + 8 nextfloat(zero(T))`. A single subnormal velocity
  quantum can span many boxes. These remote endpoints must equal the
  rounded rational value. Trial return speeds exercised 3,035 valid
  landings and 2,958 second crossings, with both baths represented.
* [Separate save and resume processes](resume.jl) restored the opening
  state from a raw checkpoint and a run archive in both precisions and
  checked the corrected landing and exact random stream [after restart](replay.txt).
* [Case 25](../../../validation/25_leroy1982_perp_shock/README.md) with
  fixed states and remaining drift matches every archived triple of
  overshoot, potential and reflected fraction from the
  [heating controls](../shock_heating_2026_12_27/README.md). The
  [driver](campaign.jl) compares 616 Table 1 and 664 Mach 10 rows in
  order. Both [before](screen_before.txt) and [after](screen_after.txt),
  **four of five checks pass**. The Table 1 overshoot is
  1.344294 ± 0.001856 across eight seeds against 1.32. The Mach 10
  potential is 0.684492 ± 0.001532 against 0.695. Errors are standard
  errors of the seed means. This result leaves the published discrepancy
  open and covers only two settings.

## Performance

[Step timings](cost.jl) use 20,000 cold ions, three warmups, two
allocation probes and nine batches of twenty calls per profile. Each
measurement covers step admission through publication. The column
`mass` in the original logs is an unweighted density sum used as a
checksum. All ten profiles agree on that sum, position sum and count.
The zero-allocation condition concerns the 1D wall step.

A [rejected implementation](cost_boxed.txt) captured the moving compacted
row index in a resize closure. Julia's inferred IR showed a `Core.Box`.
This added 943,680 and 1,263,680 bytes to the single and double precision
wall steps. Capturing only the final length restored zero allocations.

The [opening](cost_before.txt) and [final](cost_after.txt) panels pass
nine of ten 1.5× screens. The Float64 2D wall rose from 651.655 to
1,199.255 µs with individual final batches from 705.075 to 1,421.94 µs.
This failure remains recorded. To assess order and machine-load effects,
a second experiment ran complete panels in baseline, candidate, candidate,
baseline order with `--compiled-modules=existing` in fresh processes.

Both the [first baseline](ab_before.txt) and [candidate](ab_after.txt)
pair and the [reverse candidate](ba_after.txt) and [baseline](ba_before.txt)
pair pass all ten profiles. Pooling the 18 batches per build gives
median ratios from 0.837 to 1.093. The Float64 2D wall gives 624.380
and 657.545 µs, a ratio of 1.053. The four repeated processes reported
a maximum peak RSS below 1.2 GiB. Other processes were active during
these measurements. These timings describe local costs only.

The nonuniform exact pressure fallback is expensive. The
[isolated rate test](rate.jl) prescribes constant pressure, a velocity
perturbation in the middle of 201 nodes and a known heating rate.
At unit pressure both precisions took about 0.4 µs with no allocation.
At maximum pressure the [same stencil](rate.txt) took 1.21 and 1.39 ms,
allocating 1.65 and 2.14 MB per call, in Float32 and Float64 respectively.
This is one transport evaluation. RK4 calls it four times per substep.

## Reproduce

Use Julia 1.13.5 on Windows from the repository root with an environment
developed against the source under test. Keep Julia, BLAS and FFTW at
one thread. The run used a heap size hint of 800M and a target increment
of 256M. Put restart files in a fresh temporary directory. The
[focused suite](suite.txt) ran 14,391 assertions with bounds checking.

```powershell
$dir = "benchmark/measurements/shock_flight_2026_12_27"
$j = @("+1.13.5", "--startup-file=no", "--threads=1", "--heap-size-hint=800M",
       "--heap-target-increment=256M", "--project=$environment")
$replay = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
julia @j --check-bounds=yes -O0 test/runtests.jl initial_conditions/reflecting_wall_shock initial_conditions/shock_cn initial_conditions/shock_ramp boundaries/particle_reservoir verification/shock_sweep diagnostics/shock_surface verification/shock_campaign diagnostics/synthetic_spacecraft particles/kinematics_range
julia @j --compiled-modules=existing "$dir/edge.jl"
julia @j "$dir/oracle.jl"
julia @j "$dir/rate.jl"
julia @j "$dir/resume.jl" save $replay
julia @j "$dir/resume.jl" resume $replay
julia @j "$dir/cost.jl"
julia @j "$dir/compare.jl" ab_before.txt ab_after.txt ba_before.txt ba_after.txt
julia @j "$dir/compare.jl"
julia @j "$dir/campaign.jl"
```

The last two commands independently return 1 for the saved initial
timing comparison and the published overshoot discrepancy. The
[comparison script](compare.jl) accepts alternating baseline and candidate
log names in this directory. To regenerate panels, capture the output of
`cost.jl` once per build and order. Keep this driver directory when
switching the source environment to the baseline. The rational,
isolated rate and restart controls exercise the corrected build.
