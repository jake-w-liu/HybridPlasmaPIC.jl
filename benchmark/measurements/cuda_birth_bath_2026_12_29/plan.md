# Finite pair source followed by an endpoint bath

Use `b9aacc41` as the control with its existing order. Compare
the new explicit Lie composition against the original bath before
birth, both individual operators and independent time and work
calculations. Both sources split from the field step at its closing
time. Advect and kick only the opening population. Insert each pair
at the closing position. The new order then applies one complete
Ornstein–Uhlenbeck update to every active row, including newborns.
This is a discrete source order. A newborn has no trajectory or
continuous waiting time inside its birth interval.

For the cold neutral equal-drift case, a pair born at closing b
has exactly j−b+1 bath updates at boundary j. Require zero field
and charge, and retain the [original limits](../cuda_bath_birth_2026_12_28/exposure.jl)
of 8 storage epsilons on velocity and energy and 32 Float64 epsilons
on work. Warm cases use independent host Philox blocks and Gaussian
draws, 32 storage epsilons on each component and 512 Float64 epsilons
on transfer relative to exact differences of stored states. Require
a difference from delayed relaxation, from omitted birth work and
from the wrong draw counter. Include zero-rate and one-active-species
controls. Use the first two rows of the density and field checks in
the existing composition test without changing their criteria.

## Constant injection

For a uniform source of unit mass per unit time and drag rate 2
the exact mean velocity at time one is v₀(1−exp(−2))/2. Use
64 equal markers of each species with equal velocities and
opposite charge. Compare both orders at 8, 16, 32 and 64 steps.
The mean divided by v₀ must bracket the exact integral, with
the newly exposed cohorts below it and the delayed ones above.
Require each adjacent order in [0.90,1.10] and the ratio within
8 storage epsilons of its finite geometric sum. Test D1–3/3V
and both precisions. The zero-field control isolates source
timing. The charged composition checks separately exercise the
nonuniform field and both different masses.

## Failure, restart and cost

Use the real NVIDIA GPU outside MPI on CUDA.jl 6.4.1 and 6.
Disable scalar indexing. Retain the [steps and both file
formats](../cuda_bath_birth_2026_12_28/cross.jl), fresh writers
and readers across both versions, changed initial counts, exact
next step and full state except runtime provenance. Reject
corrupt issued velocities, closing velocities, receipts, source
order and schemas. Check that a rejected draw on the second
population changes neither state nor file.

Repeat the [growth and fixed-size cost study](../cuda_bath_birth_2026_12_28/cost.jl)
at both batch sizes with identical transfer limits and zero
steady-state GPU allocation. Retain the original order as a
regression control. Capture host and device bytes and all 15
step times. Report any >1.5 median or paired time ratio at
fixed count. These tests make no claim of multi-GPU scaling.
