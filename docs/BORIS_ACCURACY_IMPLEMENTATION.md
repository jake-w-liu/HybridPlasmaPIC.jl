# CPU Boris accuracy

This is the numerical contract for nonrelativistic CPU Boris kicks and the
explicit Euler kicks used for priming and prediction. Source:
`src/particles/boris.jl` and `src/particles/boris_accuracy.jl`. Tests:
`test/particles/boris_accuracy.jl` for the Boris kick and
`test/particles/kinematics_range.jl` for the Euler kicks. The related range
contract for charge, mass and relativistic kinematics is in
[PARTICLE_KINEMATICS_RANGE_PLAN.md](PARTICLE_KINEMATICS_RANGE_PLAN.md).

## Boris kick

There is one canonical expression. For finite `Float16`, `Float32` and
`Float64` operands, each output component is within four ulps at the scale

```text
max(norm(v), norm((q/m) * (dt/2) * E))
```

with the smallest normal binade as a floor. Exact nearest-even overflow
returns the signed infinity. In the standalone `boris_kick`, `qm` means the
stored number. It cannot recover a charge and mass that the caller already
divided.

`push_uniform!`, `push_gathered!` and the nonrelativistic hybrid,
electrostatic and electromagnetic model kicks instead carry the original
stored `q` and `m` in an immutable per-call carrier (`_BorisSpeciesFactors`,
built by `_validated_boris_factor`). The native result still uses the
rounded quotient. It is admitted in tiers:

1. A range guard and a sufficient 48-operation error bound for the whole batch.
   It uses the slowest particle and the largest fields, so a thermal
   population usually fails it.
2. For each particle of a batch that fails, the rounding errors of the
   native operations, carried to the output to first order. `Float32` and
   `Float64` use it when `|q/m*dt*B/2|` is at most one and the operands are
   far from the ends of the range. The charge or the time step may also be
   exactly zero, and so may the kick of a particle at rest. It admits nearly
   every kick inside the tolerance.
3. For an in-range scalar result, a double-double ball replay of the same
   expression with the original `q/m` division. This needs nearest rounding
   and gradual underflow. It decides about `Float16` kicks and faster turns.
4. Otherwise, exact replay with the original factors.

Native bits that meet the tolerance are kept, and an unresolved result is
rounded once. Under other floating-point modes, only the exact path is
used. Nonfinite inputs propagate natively. Generic (non-IEEE) arithmetic
keeps its own expression. These rules add no persistent storage and make
no timing guarantee.

## Euler priming and prediction

Nonrelativistic leapfrog and electrostatic priming (including EMPIC ion
priming) and the hybrid endpoint Euler predictor also carry the species
factors. Each needs a normal rounded quotient or exactly zero charge. The
tolerance is four ulps at

```text
max(norm(u), |H| norm(E), |H| norm(u) norm(B)),   H = h q/m
```

with the same floor. A cancelled combined force is never used as the
scale. When the batch bound fails, leapfrog priming and the predictor first
check each particle with the first-order rounding error of its native result.
Unresolved inputs replay exactly and round once. Cold replay throws
if the backed-up velocity overflows, while the predictor returns signed
infinity.

## Batch admission and aliasing

Batch certificates are used only when writes cannot change later reads.
In-place velocity (and, for coordinate batches, position) components must
have known injective storage. Overlapping components, field aliases and
repeated-index views fall back to the guarded sequential scalar loop. They
remain valid inputs, and their read/write order is unchanged.

## Factor admission

- CPU hybrid/CAM-CL and electrostatic collections need finite `q` and
  positive finite `m`. The quotient `q/m` does not have to fit in range.
  Hybrid ions still need positive charge.
- Signs and zeros of mass, charge and weights come from the stored IEEE
  bits, so flush-to-zero modes do not change these checks.
- Scalar hybrid/CAM-CL checkpoint save and restore apply the same factor
  rule.
- Native Metal pushes (`ext/HybridPlasmaPICMetalExt.jl`) validate the
  original `q, m` before launch. They reject a nonzero charge whose quotient
  is not finite and normal, and their kernels keep the explicit-`qm`
  meaning. Resident device solvers have separate numerical domains.

## Relativistic EMPIC

There is no certificate for a whole batch. Each kick is first checked with
the first-order rounding error of its native result, including that of the
initial Lorentz factor. A double-double replay and the BigFloat tier follow
for the rest.

Relativistic priming and kicks carry the original factors into range repair
and finite-output publication. Their native expression still uses the
rounded `qm`, and cold replay uses the exact ratio in the BigFloat tier.
This keeps output rejection and whole-step undo. Full normal-range
relativistic accuracy is not certified.

## Open items

- Normal-range relativistic accuracy certification.
- Original-factor replay on device kernels.
- Whole-call resource, performance and compiler measurements.
