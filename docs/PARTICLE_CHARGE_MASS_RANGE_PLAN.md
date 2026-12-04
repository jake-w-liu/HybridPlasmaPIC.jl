# Particle charge/mass factor range

CPU kick, priming and predictor paths use the original species charge
and mass when their canonical arithmetic requires them. This page
describes the factor inputs, scalar validation and native Metal push
boundary. [CPU Boris accuracy](BORIS_ACCURACY_IMPLEMENTATION.md) covers
the CPU accuracy certificates.

The physical expression uses the original stored q, positive m, dt and field
operands. A rounded derived ratio must not silently erase a representable result.
The standalone `boris_kick(..., qm, dt)` still means the supplied stored `qm`;
it cannot recover factors that the caller already divided.

## Retained failure evidence

VERIFIED on historical main `cd8b94d`, actual Julia 1.12.7 and 1.13.3:
public `push_uniform!` and `push_gathered!` returned zero velocity and coordinates
for nonzero-charge inputs below. Each used particles at rest, B=0, E=(0,0,dt),
both charge signs and independent gathered midpoint storage. All exact kick,
position and midpoint results are representable dyadics.

| Type | Charge magnitude | Mass | dt and electric amplitude | Exact kick magnitude |
| --- | --- | --- | --- | --- |
| Float16 | 2^-24 | 2^10 | 2^10 | 2^-14 |
| Float32 | 2^-149 | 2^80 | 2^60 | 2^-109 |
| Float64 | 2^-1074 | 2^600 | 2^400 | 2^-874 |

The historical `_validated_qm` rounded the quotient to signed zero; a later
product guard treated it as an exact zero factor. Original observations,
independent rational references, failed prototypes and their raw outputs remain
in the dated audit evidence. A successful observation command did not turn its
wrong outputs into passes.

Separate retained normal-ratio Float16 witnesses exceed the four-ulp contract,
and raw Float16/32/64 boundary witnesses retain finite floatmax where exact
nearest rounding selects infinity. These motivate the accuracy guard as well
as factor preservation. Bounded experiments and physical replay passed before
integration; they do not establish whole-project or performance acceptance.

The shared conversion repair is integrated in `7300c4f`. Its bit packing and
stored-input extraction address the earlier converter-mode failures. That does
not by itself verify every cold caller under all hardware contexts. The earlier
probe SIGSEGV remains unexplained and is not attributed to a converter instruction.

## Relativistic and device factor paths

Relativistic native range admission requires a normal derived quotient (or an
original zero charge) in the existing nearest/gradual context. Kicks additionally
use the bounded native/DD residual and joint batch accuracy owners in the
[normal-accuracy plan](../handoff/history/RELATIVISTIC_NORMAL_ACCURACY_PLAN.md). A certified DD
attempt precedes the inherited exact-gap 256-bit replay; both retain original
q,m rather than a lossy derived quotient. This does not prove arbitrary-extreme
accuracy of that replay.
Priming reuses the scalar DD certificate only when that quotient is exact and
its EFT context is admitted; the decision is cached on the first cold particle
per species loop. Cold allocations and non-exact-quotient output-bit changes are
not covered by a new resource guarantee. Explicit-qm scalar semantics remain.
This range slice does not prove full normal relativistic accuracy, every hardware
mode pipeline or trajectory-wide correctness.

Metal uniform and gathered pushes remain native Float32 operations. Both validate
finite original q and positive finite m, allowing true signed-zero charge or a
finite normal quotient. A charged quotient rounded to zero, subnormal or infinity
raises `ArgumentError` before launch/mutation, including empty populations and
dt=0. Original q,m may be subnormal when their host ratio is normal. No device
kernel, ordinary arithmetic or backend dispatch changes were needed for that
host-factor slice. Uniform coefficient range admission remains. The
[gathered push storage](GATHERED_FIELD_STORAGE_PLAN.md) contract covers
the input alias and index requirements.
Resident solvers have independent field, phase and numerical contracts.
[Metal ES](METAL_ELECTROSTATIC.md).
[Metal Yee EM](METAL_YEE_ELECTROMAGNETIC.md).
[CUDA ES](CUDA_ELECTROSTATIC.md).
[CUDA Yee EM](CUDA_YEE_ELECTROMAGNETIC.md).

## Stored scalar admission and checkpoint compatibility

Original IEEE factor admission now reads stored sign/zero for Float16/32/64
after the existing declared-type conversion and finite checks. The shared
`_validated_charge_mass` owner accepts finite signed charge and positive finite
mass; `ParticleSet` and checkpoint scalar checks delegate to it. Hybrid
collections retain positive ion charge. Hybrid/ES/EM collection weights retain
finite nonnegative admission, including signed zero, with negative subnormals
classified by storage. Generic number types retain their comparison semantics;
the global positive/nonnegative parameter validators are unchanged.

Scalar Hybrid/CAM-CL save and restore now enforce that existing stepping factor
domain. Previously type-correct nonfinite charge or nonpositive/nonfinite mass
could pass this scalar checkpoint gate. This is an intentional compatibility
tightening, with no new schema: valid signed charge and finite extreme ratios
still restore verbatim. Collection positive-ion policy, normalized ES/EM,
transport q=1, layout/phase rules and other legacy snapshot field/weight value
policies are unchanged. Rejection precedes file or destination publication.

Native zero charge returns the original signed zero before division, including
with a positive subnormal mass. Nonzero native quotients still require finite
normal storage; this adds no device recovery. Fixed-row tests record requested
and active FTZ mode and original words, restore the caller's mode in `finally`,
and cover public CPU pushes, collection rejection and checkpoint preservation.
The controls cover those stored-scalar admission paths. Each hardware
pipeline has its own arithmetic and publication admission.

## Qualification

Keep factor range, scalar/field accuracy, physical phase, checkpoint
publication and whole-call cost as distinct acceptance checks. Exercises
should retain the original q/m witnesses and check full-model endpoints,
zero-step rejection, rollback and checkpoint continuation. The
[normal relativistic accuracy reference](../handoff/history/RELATIVISTIC_NORMAL_ACCURACY_PLAN.md)
describes the bounded numerical evidence and remaining scope. The
[audit tracker](DEEP_DEBUG_TRACKER.md) points to revision-scoped CI
and resource evidence.
