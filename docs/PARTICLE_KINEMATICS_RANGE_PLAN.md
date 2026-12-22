# Particle kinematics range and accuracy

This page is the contract for CPU particle kicks, priming and drifts under the
[normwise accuracy standard](DEEP_DEBUG_TRACKER.md#numerical-accuracy-standard).
It covers range safety (no spurious NaN, Inf or lost kick from intermediate
overflow or underflow), charge and mass factors, relativistic priming and the
supported relativistic velocity domain. [CPU Boris accuracy](BORIS_ACCURACY_IMPLEMENTATION.md)
covers the nonrelativistic kick certificates. The shared code is
`src/particles/kinematics_range.jl`.

## Contract

1. Inputs admitted by the native range and accuracy guards keep the original
   operation order and result bits.
2. Unresolved Float16/32/64 Boris, Euler and electrostatic evaluations replay
   the same expression over exact `Rational{BigInt}` operands and round once to
   `T`. Relativistic expressions (square roots) replay in 256-bit `BigFloat`
   with the exact Lorentz gap `1 - |v|²/c²`; bounded IEEE priming and kicks
   first try a residual-certified double-word tier (below). Coordinate overflow
   uses exact rational classification. Other number types keep native
   semantics, and nonfinite inputs propagate.
3. Accuracy is four ulps of the operation scale
   `max(norm(u), |H| norm(E), |H| norm(u) norm(B))` with `H = h*qm` for kicks,
   and `|x| + |dt v|` for drifts. Componentwise accuracy under cancellation is
   not certified.
4. A result that does not fit `T` is returned as `±Inf` for the caller's
   finiteness policy; a leapfrog or ES priming back-up that does not fit raises
   `ArgumentError`.
5. Public steppers and pushers reject `0 < |dt| < 2floatmin(T)` (and EM
   substeps `dt/n_sub` below that bound) with `ArgumentError` before any
   mutation. A true signed zero `dt` keeps each caller's own zero-step policy.

Gathered-push midpoint buffers have a separate
[storage contract](PARTICLE_STORAGE_CONTRACTS.md#midpoint-output-storage).

## Implementation

| Expression | Owner | Guard (beyond finite outputs) |
| --- | --- | --- |
| Boris kick | `boris_kick` (`src/particles/boris.jl`, `boris_accuracy.jl`) | Joint range and four-ulp accuracy admission; unresolved IEEE inputs replay exactly |
| Relativistic Boris | `_boris_rel` (`src/models/full_pic.jl`) | Momentum range guards, normal `c²`, resolved Lorentz factors, supported output velocity, then the DD tier and exact-gap replay |
| Euler priming and predictor | `_euler_kick` (used by `_prime_leapfrog!`, `_predict_half_kick!`, `_prime_empic1d!`) | Range conditions, four-ulp term-scale bound and finite exact margin |
| Relativistic priming | `_rel_prime_in_range` / `_rel_prime_repair` | Normal `c²`, `h` normal or zero, finite acceleration and γ, resolved input Lorentz factor, rounded output `β² <= 1/2` |
| ES priming | `_es_prime_component` | Range conditions, electric-only four-ulp bound and finite exact margin |
| Drift and midpoint | `_particle_coordinate` | Finite native result within half of `floatmax`, or a zero displacement factor; otherwise exact overflow classification |

The `dt` guard is `_require_resolved_dt` in `src/utils/validation.jl`. It is
called through `_validated_step_dt` (`src/integrators/extrapolated_leapfrog.jl`)
and directly by the public steppers and pushers that form half steps. It is not
part of `_validated_nonnegative_dt`, whose collision, ionization, radiation,
electron-pressure and injection callers have no half-step terms; that guard
only rejects negative or nonfinite `dt`. Both classify the stored IEEE
sign and zero after conversion to `T`, so a flush-to-zero comparison cannot turn
a nonzero subnormal `dt` into a zero step.

**Batch admission.** Batch owners (`push_uniform!`, `push_gathered!`, the
hybrid kick and drift, EMPIC and EMPIC1D pushes, ES priming, kick and drift,
leapfrog and EMPIC1D priming, the predictor and the shock steppers) collect
read-only maxima of `|v|`, `|E|`, `|B|` (and `|x|` for drifts). Admitted batches
keep the original arithmetic order. Coordinate admission requires injective
position storage with disjoint components; priming and predictor admission
checks writes against later velocity and field reads. Overlapping components,
field aliases and repeated-index views are not rejected: they fall back to
per-particle scalar guards. Shock loops gather per particle, so their
certificate uses grid maxima and conservatively rejects particles at rest in a
nonzero electric field. Relativistic batch certificates also require every
velocity component to be at most `c/4`.

**Devices.** Metal kernels call the native `_boris_kick_native` and
`_particle_coordinate_native` with no guard or fallback on the device. Before a
uniform launch the host checks the velocity-independent part of the guard
(`h` normal or zero, finite `hE`, finite `|t|²`, `f >= floatmin`).
Velocity-dependent range loss on the device, which also flushes subnormals, is
unsupported.

### Coordinate classification proof

Let `M = floatmax(T)`, `u = eps(T)/2` and `D` the smallest subnormal. For
finite stored operands in nearest-even arithmetic, write `p = fl(dt*v)` and
`z = fl(x + p)`. If `z` is finite, so is `p`, and

```
|x + dt*v - z| <= u/(1-u) * (|p| + |z|) + D
```

For `|z| <= M/2` and `|p| <= M` the exact magnitude is at most
`M/2 + 3uM/(2(1-u)) + D < M` for Float16/32/64, so such outputs cannot cross
the overflow midpoint and keep their native bits. A finite native result with
`v = 0` or `dt = 0` is exactly `x` and is also kept. All other finite inputs
evaluate the expression over exact rationals and classify both sides of the
overflow midpoint with the nearest-even converter.

## Species charge and mass

- Species callers keep the original stored `q` and positive `m`. An explicit
  `boris_kick(..., qm, dt)` means that stored `qm`; it cannot recover factors the
  caller already divided.
- `_validated_charge_mass` (`src/particles/boris.jl`) accepts a finite signed
  charge and a positive finite mass after conversion to `T`, reading the stored
  IEEE sign and zero. `ParticleSet` and checkpoint scalar checks delegate to it.
  Hybrid collections additionally require positive ion charge; collection
  weights must be finite and nonnegative. Scalar hybrid and CAM-CL save and
  restore enforce the same domain and reject before any file or destination
  write.
- Species certificates need a normal rounded `q/m` or an original zero charge.
  An underflowed quotient of a nonzero charge never certifies a zero kick; the
  exact replay uses the original factors.
- Metal uniform and gathered pushes call `_validated_native_boris_qm`. It
  returns a true signed-zero charge unchanged and otherwise requires a finite
  `|q/m| >= floatmin(T)`, raising `ArgumentError` before launch, also for empty
  populations and `dt = 0`. There is no device recovery of original factors.
- Relativistic species: the BigFloat replay converts the exact rational `q/m`.
  The DD priming certificate is reused only when the stored quotient equals the
  exact `q/m` and the error-free-arithmetic context is admitted.

## Relativistic velocity domain

The supported stored velocity domain is shared by input validation
(`_require_subluminal_velocities`) and output publication through one predicate,
`_subluminal_velocity_supported`:

- all components finite and the rounded `β² = (vx/c)² + (vy/c)² + (vz/c)² < 1`;
- when `1 - β² <= 8eps(T)`, the exact stored `vx² + vy² + vz² < c²` must also
  hold. The rounded sum carries at most five relative roundings, and
  `(1 - eps)^5 >= 1 - 5eps`; the 8-eps band also covers underflowed tiny terms.

Vectors that are exactly inside the cone but have rounded `β² >= 1` are
unsupported. Inputs are rejected before any particle or field changes;
checkpoint validation of the electromagnetic steppers applies the same check
to electrons and mobile ions.

**Output publication.** Boris and priming (scalar, cold, native and batch
paths) publish a supported native result or re-evaluate through the guarded or
cold owner. If the result is still outside the domain they raise
`ArgumentError`. There is no clipping, tolerance change or hidden momentum. An
accurately rounded component can land exactly on `c` (for example an axial
kick from rest); that case is rejected, not moved inward. Generic-precision
radiation stages three velocity copies and publishes after every particle
passes. Initialization checks every required relativistic species before
resizing, deposition or clock reset.

**Public step rollback.** A relativistic `step_empic!` keeps a lazy undo cache
for standard writable CPU arrays and views: every species' x, v, weight, id,
tag, q and m; the 11 (`EMPIC1D`) or 24 (`EMPIC`) grid arrays; electron and ion
gather work at their original lengths; four FFT buffers; and time, step and
prior `dt`. An advance error restores them in place. The per-step copy is
`b*(19G + 9n) + 12n` bytes for `EMPIC1D` and `b*(32G + (11 + 2D)n) + 12n` for
`EMPIC`, with `b = sizeof(T)`, `G` cells and `n` required particles. The cache
is scratch: it is excluded from checkpoint and archive schemas, and raw
`Serialization` of solver objects is not portable across versions. Not covered:
arbitrary aliases, custom array write or restore failures, callbacks,
concurrent use of one solver, and nonrelativistic steps (no transaction).

## Relativistic accuracy and qualification

**Lorentz gap.** When rounded `β² <= 1/2` the native gap `1 - β²` is well
conditioned and kept. Above that, relativistic Boris and both priming paths
resolve the gap with scaled error-free arithmetic
(`src/utils/error_free_arithmetic.jl`); an unresolved gap falls back to the
exact-gap replay. The scaled factor rejects gaps below its resolved range and
never clips.

**Kick certificate.** `src/particles/relativistic_boris_accuracy.jl` evaluates
the unchanged `_boris_rel_momentum` expression with first-order errors, and for
the remaining kicks with residual-bounded double-word centers. Scalar admission
needs the four-ulp normwise bound, a finite exact-result margin and a supported
output. The batch admission used by
both EMPIC kick owners combines the range predicate with an aggregate finite-c
error bound, so range-only callers cannot bypass it.

**Priming certificate.** Relativistic priming evaluates

```
gamma0 = c / sqrt(c² - dot(v,v))
m      = gamma0*v - h*qm*(E + cross(v,B))
gamma  = sqrt(1 + dot(m,m)/c²)
primed = m/gamma
```

The native result is kept when the input Lorentz factor is resolved and the
rounded output `β² <= 1/2`. Otherwise `src/particles/relativistic_priming_dd.jl`
computes double-word centers with Float64 error radii, using exact residual
identities rather than a fitted error constant. With `A = a + da`,
`B = b + db`, `|da| <= ra`, `|db| <= rb`, `z` the computed center, `U` an upper
and `L` a positive lower magnitude bound:

| Operation | Radius |
| --- | --- |
| `A + B` | `|res| + ra + rb` |
| `A * B` | `|res| + U(a) rb + U(b) ra + ra rb` |
| `A / B` | `(|res| + ra + rb U(z)) / l`, with `l > 0` a lower bound on `|B|` |
| `sqrt(A)` | `(|res| + ra) / L(z)` |

Here `res` is the exactly expanded residual of the center. The tier assumes
CPU round-to-nearest, gradual underflow and single-rounded FMA, and rounds
bounds outward with `nextfloat`/`prevfloat`. Every nonzero operand must lie in
`[2^-100, 2^100]` and the term-scale sum must be finite and at most `2^300`;
these bound the working range, not the physical speed. Each output component's
interval must lie strictly inside one `T` rounding cell. Ties, ambiguous cells
and underflowed half spacings fall back to BigFloat replay. This is a
source-reviewed certificate, not a machine-checked proof.

**Limits.** Certification is local to the stored inputs of each call. An
eight-step scalar magnetic witness at 0.9c and 0.99c passes all local
comparisons, but differs from an independently rounded trajectory at 28 points
beyond an exploratory 64-ulp-per-step envelope. Trajectory-wide accuracy, a
general theorem for the extreme BigFloat replay, unsupported hardware modes
and accurate recovery of a large γ from rounded velocity are not claimed.
Near the `β² = 1/2` threshold the native and exact physical classifications
can differ by roundoff.

Not implemented: widening admission to the exact stored cone (it would require
migrating every γ, validator, diagnostic, priming, push, radiation and
persistence owner together), and momentum-authoritative particle state (which
needs its own state, schema and migration design). Stored velocity is never
reinterpreted as hidden momentum.

## Verification

- `test/test_particle_kinematics_range.jl` (with `test/particle_kinematics/`)
  keeps 10⁵ ordinary inputs per IEEE type and compares Boris, relativistic
  Boris, priming, predictor, ES priming and drift bitwise against the original
  formulas. For relativistic priming, an independent 4096-bit reference
  classifies the output: `β² <= 1/2` keeps the original bits and faster
  outputs must equal the independently rounded stage. Range witnesses agree
  with exact or 4096-bit references within four ulps; unresolved `dt` is
  rejected without state change.
- `test/test_boris_accuracy.jl`, `test/test_native_device_factors.jl`,
  `test/test_model_factor_admission.jl` and `test/test_io_hybrid_factors.jl`
  cover factor admission and checkpoint factor checks.
- `test/test_relativistic_validation.jl`, `test/test_relativistic_output_closure.jl`
  and `test/test_relativistic_species_factors.jl` cover the velocity domain,
  output publication, rollback and relativistic factors.
- The manual workflow **Relativistic normal accuracy observation**
  (`.github/workflows/relativistic-normal-diagnostic.yml`, latest stable
  Julia 1.x) runs `.github/diagnostics/relativistic_normal_accuracy.jl`. It compares
  kick and priming stages for a fixed input corpus (derived from
  `test/test_boris_accuracy.jl`) against independent 512- and 1024-bit Cayley
  references. A zero exit means the observation completed, not that every row
  passed.
