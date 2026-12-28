# P36 G4 prospective first-reaction experiment

This new experiment complements the earlier linear response and saturated threshold cases. The field now supplies all of the kinetic energy for ionization. A single collision can exhaust the sole neutral, so both the event probabilities and the full distribution of post-birth fields have independent exact discrete references. No solver observation for this experiment has been made. Keep the earlier contracts unchanged.

Use one initially stationary electron at 1/4 and ion at 1/8 with charges −2,+2 and masses 1,4. Each marker and the stationary cold neutral inventory have weight one. Use 4-node periodic CIC on a unit interval, area 4, binding 1/64, eight steps h=1/4 in Float64. Xoshiro seeds 76760001 through 76768192 inclusive.

## Analytic survival law

Before a birth the markers stay in the first quarter, as can be verified from the explicit formula below. For d=x_e−x_i the only active electric components have equal sine and cosine amplitudes 8d/π. The interpolated force field is constant within this quarter. The center of mass is 3/20, the relative acceleration is −20d/π and the initial velocity vanishes. Leapfrog gives

    d_j = cos(j θ)/8, cos θ = 1 − 10h²/π
    x_e = 3/20 + 4d/5, x_i = 3/20 − d/5
    v_j = 4(d_j−d_(j−1))/(5h).

The conditional probability of first reaction at step j is p_j = 1−exp(−|v_j|) when v_j²/2>1/64 and zero otherwise. Multiplying by survival through j−1 gives the unconditional probability. This predicts positive probabilities only for steps 2,3,4,7,8. Use standard Python math for this closed formula and independently recompute the entire law by the field recursion below. Require agreement within 2e-14.

## Fields after birth

For all x, interpolate the cos and sin basis functions directly. Define C(x)=|4(x mod 1)−2|−1 and S(x)=C(x−1/4). For charge q and unit weight each, the electric field amplitudes are a=sum(q C)/π and b=−sum(q S)/π. Nodes are [b,a,−b,−a] and the field at marker x is a S(x)+b C(x). Use 80-digit Python Decimal arithmetic. Enumerate every possible first-birth step plus the surviving branch. One collision takes exactly 1/64 kinetic energy from the primary, the pair has zero physical birth velocity and the new electron and ion are advanced from the carried half-time with the prescribed back-prime. There is no remaining reaction hazard. Compare each observed branch to the corresponding independently enumerated solution. No seeded draw or field from the solver enters this calculation.

## Decision criteria

- Every sample has zero or one birth with exact pair IDs, weights, clock, remaining neutral weight, net charge and binding. Every branch must be physically allowed. Zero-probability events are forbidden. Each of the six nonzero outcomes must be observed.
- Require all branch endpoint fields and the x coordinates and carried velocities of the original and any newborn pair within 1024 eps(Float64) in absolute units. Limit scaled to eight steps with CIC corner crossings and threshold square roots.
- Compare the six event frequencies and three held-out ensemble averages at step 8 with exact mixture expectations. Held out are field node 0, field energy (a²+b²)/4, and the original electron's carried velocity. Require agreement within 4.5 analytic standard errors computed from the corresponding finite distribution and 8192 independent seeds. The analytic event timing and field mixture are derived before the measurements. No estimated simulation parameters enter tolerances.
- Challenge zero electric acceleration (predicts no births), using the opening carried speed (predicts no step 2 births), and omitting speed in the hazard (predicts step 2 probability 1−exp(−1)). Each must be rejected on the step 2 frequency using the same 4.5 standard errors for the correct law.
- Preserve any failures. Use the previous offline and single-thread resource limits. This is a finite-step physical discriminator. The separate timestep, mesh and noise fits remain those of contract.md.
