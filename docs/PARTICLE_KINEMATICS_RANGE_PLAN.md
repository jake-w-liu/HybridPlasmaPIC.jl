# Particle kinematics normwise range repair

The CPU mover evaluates particle kicks, priming and coordinates under
the [normwise accuracy standard](DEEP_DEBUG_TRACKER.md#numerical-accuracy-standard).
[CPU Boris accuracy](BORIS_ACCURACY_IMPLEMENTATION.md) covers nonrelativistic
certificates. [Charge and mass factors](PARTICLE_CHARGE_MASS_RANGE_PLAN.md)
covers factor admission and the separate device domains.

## Defects repaired

Finite inputs could produce NaN/Inf or lose kicks through intermediate range
loss: `h = qm*dt/2` overflowing in a zero field (`Inf*0 = NaN`), an overflowing
`|t|²` setting `f = 0` and dropping the rotation, an underflowed `qm*dt`
dropping a representable kick, a drift `x + dt*v` overflowing although the exact
coordinate is finite (shock steppers then absorbed the particle), the same
issues in Euler priming/predictor half-kicks, and subnormal `dt` (or `dt/2`)
erasing half-step kicks and midpoints.

## Contract

1. Inputs admitted by the native range and accuracy guards keep the previous
   operation order and result bits.
2. Unresolved Float16/Float32/Float64 Boris, Euler and ES evaluations repeat the
   canonical expression over exact `Rational{BigInt}` operands. The shared
   converter rounds once to `T`; the exact comparison retains native bits
   when the range and accuracy contract permits them. Relativistic expressions
   (square roots) use 256-bit
   BigFloat for unresolved flagged inputs with the exact Lorentz gap
   `1 - |v|²/c²`, because `(|u|/c)²` can exceed the next IEEE format for
   extreme `c`. Bounded IEEE priming first attempts a residual-certified
   double-word evaluation of that same expression.
   CPU coordinate overflow classification instead uses exact rational arithmetic
   outside its conservative finite-result certificate, as described below.
   Other number types keep native semantics; non-finite inputs propagate.
   Species callers retain original `q` and `m`; explicit numerical `qm` means that
   stored number. Species certificates also require the rounded quotient to be
   normal, or the original charge to be zero. An underflowed quotient of a
   nonzero charge cannot certify a zero physical kick.
   Relativistic species range replay converts original rational `q/m` inside
   its BigFloat tier. Its scalar DD priming certificate is reused only for an
   exactly represented quotient in the admitted EFT hardware context. Finite
   output publication checks original factors, not a derived infinite quotient.
3. Accuracy is a few ulps of the operation scale (`|v|`, `|h E|` for kicks,
   `|x| + |dt v|` for drifts); componentwise accuracy under cancellation is
   not certified in general. Euler/ES admission uses four ulps at
   `max(norm(u), abs(H)*norm(E), abs(H)*norm(u)*norm(B))`, `H=h*qm`;
   exact cold comparison retains valid native bits under that same term scale.
   Relativistic priming whose native output has rounded normalized squared
   speed `>1/2` uses the repair/publication tier: a normwise one-ulp stage
   error there can amplify the next Lorentz gap. Every admitted fast repair
   is certified to lie in one rounding cell; unresolved cells use BigFloat.
4. A wide result that does not fit `T` is returned as `±Inf` for the caller's
   existing policy; a leapfrog/ES priming back-up that does not fit throws an
   `ArgumentError`.
5. Public steppers and pushers reject `0 < |dt| < 2*floatmin(T)` (and EM
   substeps `dt/n_sub` below that bound) with an `ArgumentError` before any
   mutation; `dt == 0` is unchanged.

The optional gathered-push midpoint buffers have a separate
[storage admission contract](GATHERED_FIELD_STORAGE_PLAN.md#midpoint-output-storage): they must
not overlap particle arrays, gathered fields or each other. CPU and Metal use
the same preflight check before any particle update.

## Implementation

| Expression | Owner | Guard (beyond finite outputs) |
| --- | --- | --- |
| Boris kick | `boris_kick`, `src/particles/boris.jl` and `boris_accuracy.jl` | Joint scalar/batch range and four-ulp accuracy admission; unresolved finite IEEE inputs replay the canonical expression exactly ([contract](BORIS_ACCURACY_IMPLEMENTATION.md)) |
| Relativistic Boris | `_boris_rel`, `src/models/full_pic.jl` | Native momentum range guards, normal `c²`, finite/resolved Lorentz factors and supported rounded velocity; original-factor range replay retains the publication contract, while full normal accuracy remains open |
| Euler priming/predictor | `_euler_kick`, `src/particles/kinematics_range.jl` (used by `_prime_leapfrog!`, `_predict_half_kick!`, `_prime_empic1d!`) | Range conditions plus a sufficient four-ulp term-scale error bound and finite exact margin |
| Relativistic priming | `_rel_prime_in_range`/`_rel_prime_repair` | `c²` normal, `h` normal or zero, finite acceleration and `γ`, resolved Lorentz factor and output squared speed `≤ c²/2`, scale `≥ 256 floatmin (1+|h|)(1+|qm|)` |
| ES priming | `_es_prime_component` | Range conditions plus the electric-only four-ulp bound and finite exact margin |
| Drift/midpoint | `_particle_coordinate` (push_uniform!/push_gathered!, hybrid, EMPIC1D/EMPIC, ES, 7 shock updates) | finite native result within half the maximum or with a zero displacement factor; unresolved finite inputs use exact nearest-even overflow classification |

Boris, Euler and drift cold paths use the canonical exact conversion owners;
relativistic paths retain their separately documented square-root tiers.
`dt` validation is `_require_resolved_dt` in
`src/utils/validation.jl`, called by `_validated_step_dt` (`step!`,
`step_camcl!`, `mpi_step!`, `step_shock!`, `step_leroy_shock!`,
`step_shock2d!`, `step_shock3d!`), `step_espic!` (three methods),
`step_empic!` (both models, also on `dt/n_sub`), `step_hall_mhd!`, and the CPU
and Metal `push_uniform!`/`push_gathered!`. It is not added to
`_validated_nonnegative_dt`, whose collision, ionization, radiation,
electron-pressure and face-injection callers have no half-step terms
(`test_inject.jl` exercises a subnormal injection `dt`).
Both guards classify stored IEEE sign/zero after the existing conversion to T:
true signed zero retains each caller's zero-step policy, while nonzero stored
`|dt| < 2floatmin(T)` cannot take that branch through an arithmetic FTZ equality.
The nonnegative-only guard rejects a stored negative subnormal without imposing
a half-step threshold. Generic clocks and other numerical zero checks are
unchanged. Fixed-row tests log requested/active FTZ mode and stored words, check
public-push rejection before mutation and restore the previous mode; execution
is tracked separately from support for model pipelines under FTZ.

Batch owners (`push_uniform!`, `push_gathered!`, the hybrid kick/drift, EMPIC
and EMPIC1D velocity pushes and drifts, ES priming/kick/drift, leapfrog and
EMPIC1D priming, the predictor and the shock steppers) collect read-only maxima
of |v|, |E|, |B| (|x| for drifts) and a nonzero scale lower bound. Native
admission combines the range predicates in `kinematics_range.jl` with the
accuracy bounds in `boris_accuracy.jl`; admitted batches retain the historical
arithmetic order. Coordinate admission also requires known injective position storage and checks
that particle components are disjoint; shock admission checks field/particle
storage overlap. Euler priming and predictor admission checks writes against
future velocity and field reads. Only matching, known-injective velocity
storage is exempt from overlap checks, preserving aligned in-place updates.
Overlapping components, field aliases and repeated-index views retain sequential
scalar guards without rejecting the storage. Coordinate overlap likewise keeps
its existing sequential behavior through per-coordinate guards. Otherwise the
guarded loop runs on the inputs. The scalar `boris_kick` keeps its per-call
guard. Shock loops gather per particle, so their certificate uses grid maxima
(nonnegative interpolation weights) and conservatively rejects particles at rest
in a nonzero electric field.

Metal kernels call the native-only `_boris_kick_native` and
`_particle_coordinate_native` (no guard or fallback on the device). Both pushes
validate original q,m and require a finite normal derived quotient for nonzero
charge; true signed-zero charge remains supported. Unsupported factors reject
before launch/mutation, even for empty populations or dt=0. This native admission
does not add device original-factor recovery. Before a uniform launch the host
also checks the velocity-independent part of the guard
(`h` normal or zero, finite `h E`, finite `|t|²`, `f ≥ floatmin`); velocity
dependent range loss on the device (which also flushes subnormals) is
unsupported.

## Coordinate overflow follow-on

VERIFIED on the pre-repair source on Julia 1.12.7 and 1.13.3: an exact coordinate at the
nearest-even overflow boundary can return finite signed `floatmax` through the
native finite-result shortcut. The bounded replay retains 18 signed/type/neighbor
rows and 90 owner observations per runtime; 30 observations violate the existing
infinity rule in the private native/guarded and public uniform/gathered position
and midpoint owners. Adjacent finite/overflow controls and doubled final-position
controls remain. Root independently checks the exact dyadics and all output bits
in takeover `p1-coordinate-overflow-root-review-v1.json`.

For example, stored Float16 x=32736, v=21856 and dt=1.5 have exact sum 65520,
the overflow midpoint. The represented product rounds to 32768 and the native
sum returns 65504. This is within the absolute normwise tolerance but violates
the separate nearest-overflow contract already enforced by `normwise_ok`.
The canonical drift admission/repair and all scalar/batch/public/backend callers
use the range-classification correction below. No tolerance changes.

A second independent 18-input replay now confirms the cold-endpoint failure on
both runtimes. Set dt*v exactly to O=M+ulp(M)/2 and x=-D, where D is the minimum
subnormal. The exact target O-D nearest-rounds to finite floatmax, but Float16/32
hardware-wide addition loses D and converts O to infinity. Both signs give four
failing inputs per runtime, each in the guarded owner, public uniform/gathered
position and gathered midpoint: 16 wrong guarded/public classifications.
The six raw-native failures and Float64 exact-rational controls remain separately
recorded. Root checks all 18 inputs / 90 observations per runtime in
`takeover/p1-coordinate-wide-endpoint-actual-root-review-v1.json`.
The scalar repair must use exact overflow classification in both directions;
replaying only native nonfinite results in a wider hardware type is insufficient.

The correction preserves the raw expression, certifies inner-half
finite results and uses exact rational classification for unresolved finite
inputs. A separate actual Float16 shifted-view witness invalidates the old
pre-pass bound: stored velocity grows from an initial maximum 600 to 21,840,
exceeding the recorded bound 9,600; the final exact coordinate is the overflow
tie minus one minsubnormal. The candidate guards overlapping particle storage
and shock field/particle storage instead of rejecting it. Both runtimes pass
2,620 new endpoint/bit/alias assertions and 108 paired scalar/public allocation
profiles each; all 36 ordinary profiles per runtime retain 0 B. Independent
IEEE dyadic decoding checks the 216 recorded first outputs per runtime against
the original range/four-ulp rule. Cold exact costs are retained and disclosed.
Both runtimes also pass all 46,725 existing kinematics assertions and the
expanded 4,786 endpoint/bit/alias/model-owner assertions. The complete compiler/
Aqua comparison is accepted: all 87 candidate concrete analyses are empty;
every field in the 29/27 full-package reports matches its parent after checked
source-root and three generated-name relocations. The changed full-file source
attachments retain their complete source disposition. Actual Metal integration
passes all 3,543 assertions per runtime on functional devices. The 22-file
neighboring-model matrix passes 117,819 / 117,820 assertions on actual Julia
1.12.7 / 1.13.3. Correctness commit `a29da03` is pushed; its
[exact-SHA CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40751545173)
passes all six jobs and complete CI compiler review. Actual Julia 1.12.7 /
1.13.3 pass 1,246,963 / 1,246,964 assertions; both entire compiler forests
match accepted C1 byte-for-byte (24 / 21 reports). The first compiler harness failed by requesting the candidate-only method on the parent; that
failed capture remains. Formatting passes on all 466 Julia files. Earlier AST
checker metadata and syntax failures remain failed, with explicit corrected
checks and final-source review. Publication acceptance stays in the audit tracker.

### Coordinate classification proof and measured costs

A finite native result with v=0 or dt=0 has exact coordinate x; retaining its
native bits also preserves the existing signed-zero behavior. The outer finite
guard excludes nonfinite zero-product propagation from this shortcut.

Let M be floatmax, u=eps(T)/2 and D the minimum subnormal. For finite stored
operands in nearest-even arithmetic, write p=fl(dt*v) and z=fl(x+p). If z is
finite, p is finite. The two rounding errors satisfy
`|x + dt*v - z| <= u/(1-u) * (|p| + |z|) + D`, including subnormal rounding.
For `|z| <= M/2`, `|p| <= M` therefore gives an exact magnitude at most
`M/2 + 3uM/(2(1-u)) + D < M` for Float16/32/64. Such outputs cannot cross the
overflow midpoint. Other finite-input cases evaluate the same expression over
exact rationals. The existing integer nearest-even converter classifies both
sides of the midpoint; finite native bits remain when that classification is
finite. Nonfinite-input propagation and device-native formulas stay unchanged.

The 108 paired scalar/public profiles per runtime cover N=1/64/4096 and Array/
strided storage. All 36 ordinary profiles retain 0 B; no retained workspace is
added. Exact cold evaluation has a cost. In the sampled Array N=4096 case with
x=0.75M, v=0 and dt=1, correctness-only `a29da03` and this optimization have
these managed-byte costs for both scalar and complete public calls on both
runtimes (all three samples agree):

| T | Correctness-only bytes | Zero-product optimization bytes |
| --- | ---: | ---: |
| Float16 | 6,848,512 | 0 |
| Float32 | 7,143,424 | 0 |
| Float64 | 10,092,544 | 0 |

The old parent returns correct bits for this particular zero-product case with
0 B. The zero-product optimization admits a finite native result directly
when dt or v is exactly zero. Both runtimes pass 7,366 focused assertions,
including 2,580 added endpoint/signed-zero/nonfinite and complete-public checks.
All 108 paired profiles per runtime preserve every recorded output bit: all 36
affected near-boundary scalar/public profiles now allocate 0 B, while all 36
ordinary profiles remain 0 B. Every other recorded allocation sample is
unchanged. Actual Metal passes all 3,543 assertions per runtime. Both complete
compiler/Aqua collections match all 88 parent captures after exact checkout-root mapping,
including 87 empty concrete analyses each and the complete 29/27-report package
records. Both full legacy suites also pass 46,725 assertions each. Composition
onto `a29da03` preserves all 466 tested Julia source hashes and the formatter
config exactly; the temporary duplicate baseline is absent from commit history.
Optimization `8d7473f` passes [all six exact-SHA jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40753722133)
and complete compiler review: 1,249,543 / 1,249,544 assertions on actual Julia
1.12.7 / 1.13.3; both entire compiler forests match accepted C1 byte-for-byte
(24 / 21 reports).
Other cold profiles retain their raw costs; neither native peak memory nor portable latency is certified.

## Verification

`test/test_particle_kinematics_range.jl` retains 10⁵ ordinary inputs per type.
Boris, relativistic Boris, nonrelativistic priming, predictor, ES priming and
drift compare bitwise against copies of the previous formulas. For both
relativistic priming owners, an independent 4096-bit reference classifies the
physical output: squared speed/c² ≤1/2 must retain historical bits; the faster
slice must equal the independently rounded stage. This is an explicit change
from the original blanket priming bit-equality contract; those original
failures are retained in the takeover evidence. Range
witnesses from the certified chain agree with exact Rational (Cayley) or
4096-bit BigFloat references within 4 ulps of the operation scale (Float64
exact fallbacks equal the correctly rounded result); unresolved `dt` is
rejected without state change on every covered entry point; zero-field
extreme-charge equilibria stay unchanged for hybrid, CAM-CL, ES, EMPIC1D and
EMPIC; shock steppers keep and reflect a particle whose rounded drift product
overflows.

## Historical scalar and batch cost observations

The original pre-takeover measurement recorded the parent's vector IR (120 `push_uniform!`,
62 EMPIC kicks, 34 priming, 34 predictor operations); the pre-passes vectorize.
The scalar `boris_kick` keeps its per-call guard, so a loop over it stays scalar
(`boris_bench.jl`: 14.2–14.7 against 3.6–3.8 / 7.7–7.9 ns per push, about
3.9× / 1.9×). `push_uniform!` costs about 1.3× the parent (one extra fused
read of velocities and positions against a very cheap native kernel);
`push_gathered!`, hybrid 2D and ES 2D steps are within the load noise.

## Lorentz-gap conditioning follow-up

The historical near-light-speed witness showed that finite native
intermediates did not bound cancellation in `1-β²`. Relativistic Boris and both priming paths now
resolve the stored Lorentz gap with shared scaled error-free arithmetic when
rounded `β² > 1/2`; unresolved gaps and other range failures retain the
existing exact-gap replay. Their batch
certificates require every velocity component to be at most `c/4` before
bypassing scalar guards; other batches retain per-particle admission. The
accepted input domain and well-conditioned ordinary operation order are
unchanged. The scaled factor rejects gaps below its resolved arithmetic range; it never
clips a gap or velocity. Priming also checks the output conditioning: a
native published stage with rounded normalized squared speed `>1/2` enters
a bounded residual-certified DD tier.
Exact expansion residuals and outward interval propagation certify each
component's rounding cell, including the uncertainty of the final gamma.
Failed arithmetic/cell admission retains the existing BigFloat replay.
The old blanket ordinary-bit fixture is not claimed passed: high-output-speed
Float32/64 priming changes ordinary results by a few ulps. The revised test
keeps every original input and unchanged whole-step tolerances.
High-speed allocation and cost measurements belong to the recorded
benchmark revisions.

## Relativistic accuracy and qualification

The V5 near-light factor and priming integration is recorded at `fd0a168`.
Its exact-revision CI and compiler review passed. Related bounded output,
normal-range accuracy and phase checks are described in the
[output publication](../handoff/history/RELATIVISTIC_OUTPUT_PUBLICATION_PLAN.md),
[normal relativistic accuracy](../handoff/history/RELATIVISTIC_NORMAL_ACCURACY_PLAN.md)
and [priming intervals](PARTICLE_PRIMING_INTERVALS.md) references.
The original audit and integration records are retained in Git at
`85fa93ec`, including failed fixture and comparison receipts.

Local certification applies to the original stored inputs of each call.
The retained eight-step scalar magnetic witness at 0.9c and 0.99c
passed 32 such local comparisons. It differed from the independently
rounded sequential trajectory at 28 points beyond its exploratory
accumulated 64 ulp-per-step envelope. The experiment bounds the coverage
of the local checks. A trajectory-wide accuracy requirement needs an
independent multistep reference and a conditioning-dependent error model.
