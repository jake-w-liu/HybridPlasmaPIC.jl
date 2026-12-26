# Does downstream loss control the Mach 10 inlet?

Use the same source `476d349ce28d0ce41d550a6f236d40eda27b916e`,
eight seeds, 83 samples, time step 0.005, mesh spacing 0.15, fixed
magnetic endpoints and zero inlet pressure slope as the previous
[distance experiment](../shock_reductions_2026_12_27/distance_contract.md).
The original potential band is 0.657 ± 0.038 and the reflected fraction
band is 0.21 ± 0.067. Keep every result against both criteria.

1. Run the original length 30 and a length 60 box with the same
   20,000 ions translated by 30 and identical marker weights.
   Append a separate uniform Maxwellian downstream population with
   the nearest integral count at this weight. Use the same absolute
   insertion distance as in the original short box for both.
   Record counts at both faces and save all individual injected
   velocities by step in memory. Require the short box to reproduce
   the previous 664 observation triples exactly.
2. Interchange only the recorded upstream arrivals between lengths,
   then interchange arrivals at both ends. Keep all velocities,
   positions relative to each face, side and arrival times of the
   selected streams. Require replay of each native stream on its own
   box to reproduce its first seed exactly. Check count balance on
   every step. These diagnostic replays permit variable particle count.
   They are ineligible for physical acceptance.
3. For each seed decompose the native long minus short difference
   into the effect of changing the inlet at fixed local downstream
   arrivals, the effect of then changing the downstream arrivals,
   and the remaining change in distance at common arrivals. Do this
   in both directions and report seed means and paired standard
   errors. Retain the late six-sample interval separately.

As a separate count-conserving test at the original length 30, advance
each recycled marker for the time left after the live particle crossed
the face in the Boris drift. Keep the original flux sampler and the
choice of entry face. Check the mathematical crossing rule on a free
stream and test the two previously limiting observables using the
original Table 1 and Mach 10 inputs with each of the two published
inlet pressure conditions. Any candidate for qualification must face
the full original 24 checks. Keep all limits and controls unchanged.
