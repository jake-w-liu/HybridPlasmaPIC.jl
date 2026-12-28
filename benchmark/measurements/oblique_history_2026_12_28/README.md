# Oblique shock controls at ea983b5a

These calculations use a private git archive of
ea983b5a2feebaecebef83ae8e6c0aab512d0a7f. All published comparisons
and model settings remain unchanged. The reproduced outcome is six failed
Case 42 checks in each electron force variant. Case 46 missed four
checks with pressure and three with enthalpy. None of these tests identifies a unique cause of the nonlinear
discrepancy.

## 1. Source and units

The scientific reference is [Preisser et al. (2020), section 2](https://tesiunamdocumentos.dgb.unam.mx/ptd2020/noviembre/0805125/0805125.pdf#page=44)
and [their HDF5 archive](https://zenodo.org/records/3697360).
The data of Luis Preisser, Xochitl Blanco-Cano, David Burgess, Domenico
Trotta and Primoz Kajdic are licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The transformations here are row matching, upstream averaging, total
density integrals and bounds on magnetic profile differences. Checksums
for Figures 1, 6, 7 and 8 are in benchmark/measurements/preisser_pressure_2026_12_27/sources.csv.
The four additional source hashes are in history.py. The 12 inputs were
checked against the published MD5 sums and local SHA-256 pins. The
three local TSV profiles are pinned with LF line endings.

* The longitudinal direction reverses when the wall moves from right to
  left. Under inversion of all three coordinates the polar velocity reverses
  while the axial magnetic field is unchanged. The two scalar observables
  and transverse averages permit this convention. Figure 8 gives mean
  in-plane field angles of 65.011566° and 64.894801° in the first 100
  upstream cells of a late cut.
* In Figure 7 the nominal proton and alpha densities sum to one. Taking
  them as (1 − f, f), the normalized net influx required for each species
  is 500 (mean over the whole box of n / n₀ − 1) / t. The reflecting wall
  and periodic y boundaries contribute no number flux. Figure 7 gives
  3.300006048 and 3.300000498 for 1% He, 3.300004028 and 3.299999178 for
  10% He. This checks the joint composition, inflow and ages 157.5 and
  160 given the initially filled box. It cannot provide local bulk
  velocity. The numerical field and density profiles come from arrays,
  without graph digitization. Figures 2 and 6 independently identify
  rows 63 and 64 of Figure 1. The proton anisotropy in Figure 4 identifies
  the same rows of Figure 3.
* Figure 3 provides time-dependent y-averaged proton temperature
  anisotropy. In a future run compare the transverse average of local
  ratios computed from the field-aligned central second moments in
  each cell, after locating the front using the existing field convention.
  This differs from a ratio of averaged pressures. The archived campaign
  has no equivalent temperature traces. Figure 8 pressures give proton
  spreads 0.4952 and 0.4968 in the upstream cut. The paper and
  [slides, pages 4 and 10](https://presentations.copernicus.org/EGU2020/EGU2020-12100_presentation.pdf)
  do not identify a separate alpha thermal width in normalized units.
  The VDF boxes span a perturbed region close to the shock.
* The [later pure-proton runs](https://arxiv.org/pdf/2201.10558#page=7)
  use βₑ = 0.5. For the actual model nₑ = 1 + f and
  βₑ = 0.5 (1 + f)^(5/3) give 0.508361 and 0.586081. The original
  mixture-specific electron normalization remains unconfirmed.
* The article gives 0.06 ωₚ⁻¹. The author's [thesis, Appendix A.2](https://tesiunamdocumentos.dgb.unam.mx/ptd2020/noviembre/0805125/0805125.pdf#page=95)
  writes SI equations A.9 and A.11 with ηJ in Ohm's law. In SI the
  normalized diffusivity is η/(μ₀ V_A dᵢ). A time by itself does not
  determine this SI coefficient. If the quoted number were a Gaussian
  electrical resistivity with dimensions of time, D = c²η/(4π) would
  instead imply 0.06 c/(4π V_A), requiring the unreported c/V_A.
  [Gingell et al. (2017), section 3](https://doi.org/10.1002/2017JA024538)
  used 0.01 μ₀ V_A²/Ωᵢ in HYPSI for another shock. It does not specify
  the convention of this run. The open Hall mixed Ohmic law also weights
  species drag by q² and sends heat to a reservoir. A matched replay
  requires the authors' normalization, multispecies terms and heating
  policy. Zero dissipation remains a material model difference.

## 2. The magnetic profile discrepancy survives every time average of the published profiles

In [history.py](history.py), m is the fixed local simulation profile on
the original 41 distances. Each bᵢ is one published profile located at its
own original half-rise crossing. Let sᵢ be its mean for x ≤ −10 minus its
mean for x ≥ 3. The code checks all rises are positive. Use the direction
u = (m − meanᵢ bᵢ) / RMS(m − meanᵢ bᵢ), fixed across samples in each
population. Cauchy–Schwarz gives the following lower bound for any weights
wᵢ ≥ 0 with sum 1, since the rise is linear.

    RMS(m − Σ wᵢ bᵢ) / Σ wᵢ sᵢ
        ≥ Σ wᵢ meanₓ[u (m − bᵢ)] / Σ wᵢ sᵢ
        ≥ minᵢ meanₓ[u (m − bᵢ)] / sᵢ .

This needs no search over time weights, fitted shifts, altered profiles
or replacement gates. The full-width population contains all 92 available
outputs from 20 through 247.5. Another population uses all 84 windows of
nine successive outputs. A third uses the 800 overlapping periodic strips
of the simulated width at the late observation, each located at its own
front. The [results](history.txt) include the minimum over individual
strips separately from the weaker bound for arbitrary mixtures of strips.

| Fixed simulation | Original magnetic error | Bound for all times | Bound for nine-output windows | Bound for strips | Minimum over individual strips |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42, 1% | 13.12% | 11.33% | 12.65% | 8.88% | 9.97% |
| 42, 10% | 7.22% | 6.17% | 6.93% | 2.92% | 6.00% |
| 42 enthalpy, 1% | 12.23% | 10.36% | 11.73% | 8.01% | 9.34% |
| 42 enthalpy, 10% | 6.95% | 5.60% | 6.55% | 2.49% | 5.33% |
| 46, 1% | 17.07% | 15.24% | 16.69% | 13.20% | 14.52% |
| 46 enthalpy, 1% | 13.38% | 11.44% | 12.98% | 9.67% | 11.35% |

The 5% magnetic limit fails even for any nonnegative time mixture of
the original full-width profiles. At 1% the same conclusion holds for
arbitrary mixtures of the late strips. At 10% even the closest individual
strip misses the limit, but the bound for arbitrary strip mixtures is
inconclusive. Strip controls describe the spatial sampling of one wide
simulation. An independently evolved narrow box can change the dynamics.
Likewise the full-width time test cannot predict the evolution of the
local model to late ages. None of these bounds applies to the late-only
density comparison.

The maximum peak of a nine-output window is 3.723726 and 3.549520 at
1% and 10%. Even the lowest corresponding simulated peaks across the
recorded variants exceed those maxima by more than 5%. The published
windows differ from the early field profile by at most 4.183% and 3.348%
of its rise. [Independent scalar sums](verify.py) use the source x
direction, the first crossing and prefix sums for the strips. They
reproduce all 50 percentages to within rounding to six decimal places.

## 3. A reflected field packet can return during the comparison

A separate test freezes charge density 1.01 and drift U = −3.3 across
the entire domain. It uses the uniform 65° field and linearizes the
instantaneous projected induction operator with the conducting wall
and penalized inflow. This state is not an equilibrium of a reflecting
plasma. The wall accelerates the background immediately and a real
shock changes its moments. All of the results below apply only to the
frozen derivative. They do not demonstrate a growing mode of an evolved
shock, a numerical error in the solver, or a measured error in mean |B|.

[The sparse calculation](propagation.py) uses the compact shape from
the previous packet experiment translated to x = 20, with ky = π and
helicity −1. The initial support is 0 to 40. With an alternating carrier
at adjacent nodes, Bx is the envelope a times this carrier, By = i D Bx/k
and Bz = i Bx in complex transverse amplitudes. The initial velocities
of the packet centroids reproduce the archived 4.604523 and 4.615976.
An otherwise identical longer domain has its inflow at 160. At age 22.5,
the published 1% front is at 37.271965. For the squared vector difference
between the two domains, sum over grid nodes between −15 and +5 relative
to that front with the SBP norm and divide by the initial packet energy.

| h | Centroid, L = 80 | Centroid, L = 160 | Fraction of initial energy left, L = 80 | Window difference fraction |
| --- | ---: | ---: | ---: | ---: |
| 0.50 | 36.163 | 123.602 | 0.652636 | 0.595658 |
| 0.25 | 35.779 | 123.859 | 0.377669 | 0.350836 |

Before contact at age 10 the same spatial window has a difference below
10⁻²⁸. At age 22.5 the first-difference measure Σ h |bⱼ₊₁−bⱼ|² / (4 E)
falls from 0.9984 to 0.00165 and from 0.9996 to 0.00042, respectively.
This measures a return on the smooth branch. A first-order transverse
mode of nonzero ky averages to zero. Its squared amplitude cannot be
interpreted as an error in the average of |B|. A test with a longer
domain, identical overlapping loading, independently checked injection
and time-resolved fields at both faces and the shock could establish
whether feedback affects the original comparisons.

The operator uses a divergence-free basis S with Bx fixed on both faces
and Bz fixed at the right inflow for ky ≠ 0. It advances
(S* H S)⁻¹ S* H R S for the raw linearized induction rate R. The
[independent dense calculation](modes.py) instead constructs the full
constraint null space by SVD, builds the inflow current from the SBP
adjoint of curl and computes a matrix exponential. The [three step
sizes](propagation.txt) recover the [matrix exponential](modes.txt)
energies at t = 22.5 within 1.1 × 10⁻⁸ at the smallest step. Frozen
eigenmodes of the same operator have positive growth.

| h | ky | Maximum real part | Fraction of mode energy at x < 5 |
| --- | ---: | ---: | ---: |
| 0.50 | π/2 | 0.078176 | 0.3793 |
| 0.25 | π/2 | 0.099057 | 0.3602 |
| 0.50 | π | 0.000000326 | 0.0375 |
| 0.25 | π | 0.458293 | 0.9962 |

For ky = π the growth vanishes to roundoff with zero drift or when
the left wall is replaced by a magnetic target of penalty speed 3.3.
For uniform drift frozen right up to the left conducting wall, the SBP
identity verified by the sparse calculation gives

    d ||b||²_H / dt = U (|bₜ,N|² − Re[bₜ,0* ⋅ bₜ,1]).

The second term can add perturbation power when the first two tangential
rows point in the same direction. The existing benchmark/open_hall_waves.jl
uses zero drift in the wall examples. The existing stable rows therefore
cannot certify the opening state with a moving plasma against the wall.
[An independent nonlinear rate](nonlinear.py) uses real arrays, transverse
FFT and a Lagrange multiplier projection. The central difference isolates
the linear response because the nonlinearity is quadratic at fixed
density. All 16 [checks](nonlinear.txt) agree with the eigenmodes to
within 6.4 × 10⁻¹⁴.

## Replay

Use Python 3.12.10, NumPy 2.5.2, h5py 3.16.0, SciPy 1.18.1, one BLAS
thread and an existing cache containing all 12 checked HDF5 files.
ROOT is the repository directory and MODES must be a new directory.

    python history.py CACHE --root ROOT
    python verify.py ROOT CACHE
    python propagation.py
    python modes.py MODES
    python nonlinear.py MODES
    julia --startup-file=no --threads=1,0 --heap-size-hint=1G --project=ROOT witness.jl MODES

The Julia command needs an instantiated copy at the above revision
and one BLAS thread. [witness.jl](witness.jl) reconstructs the four
eigenmodes on an 80 by 16 plane. A single uniform species supplies the
same charge and bulk velocity as the model mixture for this undamped
frozen field test. For each mode v the script evaluates the production
projected rate F about B₀ using the combination

    [F(a(v+w)) − F(−a(v+w)) − F(aw) + F(−aw)] / (2a).

The argument is the perturbation added to B₀. At fixed moments F is
quadratic, so the result is the linear response to v regardless of
the auxiliary solenoidal perturbation w on the inlet. An initial direct
two-rate test without w verified six checks, then hit the default
projection work rejection on the fine ky = π mode. The rejected
calculation had a work change 6.83 × 10⁻¹⁷ and squared correction
1.09 × 10⁻²⁷. The four-rate test keeps the gates intact and supplies a
finite correction at the face as in the earlier packet benchmark.
[All eight production checks](witness.txt) at a = 1/16 and 1/8 agree
with the independent eigenmodes within 1.43 × 10⁻¹³ on Julia 1.13.5.
The separate Python calculation verifies both choices of w.

## Diagnostic ledger

| Candidate | Dimension | Verification | Status | Fix and recheck |
| --- | --- | --- | --- | --- |
| Beam, composition or age misread | Units and conservation | Two-species inventories, matched rows, independent magnetic cuts | No mismatch found | Retain original labels and weights. Confirmed by 12 checked files. |
| Numerical extraction caused the misses | Implementation | Recomputed all reference samples, speed, downstream field and peak. Archived Decimal check replayed 72 decisions. The two enthalpy bases differ by one ulp in the mean behind the front. | Rejected as an explanation of the profile misses | The cross-job scalar identity check remains failed. SHA failure checks also rejected altered inputs. |
| Reference time choice alone causes magnetic misses | Physics and reduction | Projection bound on every nonnegative average of all 92 aligned times | Rejected on these histories | Independent sum order reproduced 50 percentages. |
| Late transverse sampling | Physics | Aligned strips compared with each archived model | Single strips insufficient to explain field discrepancy. Finite-box effects unresolved. | Test actual evolved widths. |
| Electron, alpha, dissipation and loading match | Model mapping | Paper and thesis, Figure 8 pressure, solver equations | Incomplete | Obtain actual conventions and vary one known difference per control. No parameter changes here. |
| Waves cannot return in time | Boundary and numerical method | Same packet in two lengths. Dense and sparse operators and timestep checks. | Rejected for a frozen linear example | Need paired live runs for causality. |
| Frozen wall with drift inherits stability of stationary-wall examples | Boundary and numerical method | Independent eigenproblem, finite-amplitude real-space response, Julia production rates | Rejected for these modes | Scope linear stability claims to the configurations measured. No solver edit justified. |
| Resource or cost defect in controls | Resources and runtime | Separate serial Python subprocesses measured 68.65, 66.00 and 48.04 MiB peak working set for history, verify and nonlinear. Runs took 1.04, 0.58 and 0.63 s on a shared Windows host. | No target or regression established | Each repeated output matched. No GPU, distributed or production performance claim. |

The replay of the existing pressure and strip verifiers checked eight
files, 2,000 source pressure rows, 82 interpolated pressure samples and
19,200 strip differences. The largest strip discrepancy was 8.33 × 10⁻¹⁷.
The thermal and width controls above leave both the late proton-density
mismatch and the mesh failure open.

## Longitudinal box control

To separate the frozen-field result from a change in an evolving
shock, [length.jl](length.jl) runs the original base case and a
160 by 16 box. Use the same project for both in separate processes,
one Julia and BLAS thread, `--startup-file=no -O3`. Pass
`80 1 4000 DIR` then `160 1 4000 DIR` with one new output directory.
The short run uses the original constructor. The long one copies all
409,600 original markers exactly, appends an independent upstream
population and checks the initial charge and velocity at every
common node strictly before the short inlet. The random stream for
the incoming reservoir is the same.

At 25-step intervals the program records the entire mean profile
and two complex transverse field modes at every longitudinal node,
including both faces. It also writes the exact cumulative number,
mass, charge, momentum and kinetic energy supplied at each face.
Compare the latter files for identity, then use the original
half-rise alignment, output times, scales and limits for all six
profile and scalar comparisons. Changing the inlet position also
changes which particles reach the front. A length effect alone
cannot isolate a reflected wave.

At `a4a4c8cb` the [80](lenoneb80.txt) and [160](lenoneb160.txt)
seed 1 runs each reached time 40 in 4,000 steps. The loop times
were 2,416.5 and 4,264.8 s respectively on a shared machine.
The runs ended with 1,085,440 and 1,495,040 markers. The two
[644-row cumulative inlet records](length_hashes.tsv) were byte identical.

Use Python 3.10+ with NumPy to check the [independent reduction](analyze.py).
Pass the two Julia console logs in order. The maximum difference
across all 127 values per box was 4.45 × 10⁻¹⁶ or less. The histories
are regenerated by the two Julia runs above. File hashes include the
original byte representation.

```sh
python analyze.py DIR OUTPUT --seed 1 --logs lenoneb80.txt lenoneb160.txt
```

| Comparison, errors in percent | Speed | Downstream B | Peak B | B profile | Proton profile | Helium profile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 vs published | 2.71 | 3.05 | **8.88** | **13.12** | **11.15** | 6.33 |
| 160 vs published | 2.41 | 3.00 | **8.50** | **12.37** | **11.07** | 5.83 |
| 160 vs 80 | 0.30 | 0.05 | 0.35 | 1.62 | 1.73 | 0.77 |
| Limits | 5 | 5 | 5 | 5 | 10 | 10 |

All six differences between boxes fall within the comparison
limits. Both runs still miss three published targets. See the
[decisions](length_metrics.tsv), [scalars](length_scalars.tsv)
and [aligned profiles](length_profiles.tsv). From time 20 through
40 at intervals of 0.25, the RMS of the vector Fourier amplitude at
transverse wavenumber π/2 falls from 0.01374 to 0.004775 at the
inlet. At the interpolated front it changes from 0.2315 to 0.2343.
The [trace](length_trace.tsv) uses the interpolated norm of the
mode at adjacent nodes. It cannot identify a reflected wave or
separate its effect from the new upstream population.
### Matched length replications

The [replication plan](replication.md) fixed seeds 2 and 3 before
running them. All six simulations used the same a4a4c8cb project and
[driver](length.jl), including the original scalar reduction. They
precede the change in scalar rounding at 2104c273. Doubling the
distance to the inlet left the same three published targets outside
tolerance in every pair. All 18 direct comparisons between the two
lengths passed. The published magnetic profile error dropped in all
three pairs, by at most 0.805 percentage points. Even the best of
the six was 10.55% against 5%. Peak and proton errors moved in
opposite directions depending on the seed.

| Seed | Front speed at 80 | Front speed at 160 | Peak B error at 80 → 160 | B profile error | Proton error |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1](length_metrics.tsv) | 1.54519 | 1.54990 | 8.88% → 8.50% | 13.12% → 12.37% | 11.15% → 11.07% |
| [2](seed2/length_metrics.tsv) | 1.57577 | 1.58085 | 8.05% → 7.47% | 11.35% → 10.55% | 11.96% → 11.75% |
| [3](seed3/length_metrics.tsv) | 1.56366 | 1.56191 | 7.69% → 8.30% | 11.32% → 11.11% | 10.87% → 11.13% |

The paired speed change ranged from −0.00175 to +0.00508. Inlet
π/2 RMS decreased by more than half on every seed. At the front
the change was smaller and had both signs. These three pairs cannot
bound the infinite-domain solution or attribute the remaining profile
errors to a particular mechanism.

Run the commands above for each seed. For example, after producing
both histories for seed 2, run the following here. Replace 2 by 3 for
the other replicate.

```sh
python analyze.py DIR OUTPUT --seed 2 --logs seed2/len120s2l80.txt seed2/len120s2l160.txt
python paired.py
```

The [second](seed2.txt) and [third](seed3.txt) reductions checked
identical input streams within each pair and matched all 127 Julia
values per run within 4.45 × 10⁻¹⁶. [paired.py](paired.py) uses the
stored summaries, recomputes speeds from the trajectories and checks
[all 54 decisions and six maximum error changes](paired.txt) without
the full histories. The original validation decisions stand.

## Length and registration of the published profiles

A separate [calculation](registration.py) started at `b7234019` and extended to the Case 46 enthalpy data lets every published
magnetic profile change its length scale and shift its origin independently
before averaging. It uses the same 92 full-width rows from Preisser et al.
(2020), [Figure 1](https://doi.org/10.5281/zenodo.3697360), CC BY 4.0.
The simulation profiles, comparison coordinates, linear interpolation,
magnetic rise and 5% limit stay fixed.

The sample at displacement x from a published front can move to
`a x + s`, where `7/8 <= a <= 8/7` and `|s| <= 0.5 d_i`. This allows a
one-cell alignment error. The scale range covers both the factor and the
reciprocal of the square roots of `1 - f`, `1 + f` and `1 + 3f` for both
mixtures. These are the nominal proton number, electron number and ion
mass densities in simulation units. The range tests sensitivity to
distance conventions. Replacing the normalization in the dynamical
equations would require separate simulations.

Every [lower bound](registration.txt) still exceeds 5%, even for arbitrary
nonnegative weights on the transformed profiles summing to one.

| Simulation | 1% He++ | 10% He++ |
| --- | ---: | ---: |
| Case 42 | 8.2731% | 5.6781% |
| Case 42, enthalpy gradient | 8.1937% | 5.4066% |
| Case 46 | 11.8613% | |
| Case 46, enthalpy gradient | 7.7229% | |

For the simulation vector m and a transformed published vector v, write
R(v) for the magnetic rise, the mean of the first eleven samples minus
the mean of the final five. For any fixed nonzero vector u, Cauchy-Schwarz
gives

    RMS(m - v) / R(v) >= u·(m - v) / [sqrt(41 u·u) R(v)] .

An integer direction u, chosen after inspecting the residuals, serves
all ten simulation profiles. It supplies a bound on the original RMS
with equal weights on all 41 distances. No change to the score uses u.

In units of published cells the sample indices are `c - a k`, where c
ranges within one cell of the half-rise crossing and k runs from -30
to 10. The lines `c - a k = i` for integer i divide the rectangle of
(c, a) into polygons. Linear interpolation makes each sample affine
on each polygon. The code checks that R(v) is positive at every vertex.
Since the numerator and rise are both affine there, the projected ratio
at any interior point is a weighted average of its vertex ratios, with
weights proportional to the vertex rises times the interpolation weights.
The same argument extends to arbitrary averages of the transformed rows.

The bound uses integer arithmetic on the binary64 input values, including
the crossing and the interpolation fractions. The last operation rounds
down to four decimal places in percent. An [independent check](verify_registration.py)
reverses x, obtains possible slopes from pairs of sample spacings and
interpolates with NumPy. It [reproduces all ten bounds](verify_registration.txt) to that precision.
Run both commands from the repository root with the two pinned Figure 1
files in CACHE.

    python benchmark/measurements/oblique_history_2026_12_28/registration.py CACHE
    python benchmark/measurements/oblique_history_2026_12_28/verify_registration.py CACHE

This diagnostic excludes a class of explanations based on spatial and
temporal registration alone. It leaves unresolved the plasma model,
evolved box size, loading, dissipation, boundary response and density
comparison.
