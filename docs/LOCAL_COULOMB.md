# Local Coulomb collisions

`collide_coulomb!(species, grid, dt; ...)` advances one nonrelativistic
Coulomb collision substep on a periodic `FourierGrid`. `species` is an ordered
tuple or vector of independent CPU `ParticleSet`s with the grid's dimension and
Float32/64 precision. Self and cross-species pairs are formed within each cell.

The separate method `collide_coulomb!(ps, gcoeff, dt)` is the older
prescribed-rate operator: it pairs a whole single population (0-D velocity
relaxation) with a caller-supplied rate coefficient `gcoeff`.

## Set the units explicitly

Required keywords:

- `coulomb_log`: a nonnegative scalar or a symmetric species-by-species matrix.
  Zero entries disable a channel; neutral species have no active channels.
- `epsilon0`: permittivity in the same units as the masses, charges, lengths and
  time.
- `weight_to_number`: converts each stored macro-weight to a real-particle count.

Optional keywords are `u_floor = 1e-3` (relative-speed floor, in particle
velocity units; rescale it when changing unit systems), `rng` and `workspace`.

For the package's normalized hybrid units, splat `coulomb_normalization(units)`,
built from the same `PlasmaUnits` as the fields and particles. It supplies
`epsilon0` and `weight_to_number` only; it does not choose the Coulomb logarithm
or `u_floor`. Set weights with `set_density_weight!` using density normalized
by `units.n0`. In one or two dimensions the omitted directions have unit
normalized extent, so the physical cell volume is `prod(grid.dx)*d_i^3`.

The runnable [two-species example](../examples/local_coulomb.jl) makes this call:

```julia
workspace = CoulombCollisionWorkspace(species, grid)
collide_coulomb!(species, grid, 0.01;
    coulomb_log = 10,
    coulomb_normalization(units)...,
    workspace, rng)
```

Allocate the workspace once and reuse it. It resizes when particle counts
change; the species count and grid cell count must match the constructor. Use a
separate workspace and RNG for each concurrent call.

## Physical and numerical contract

- Equal macro-weights conserve pair momentum and energy to roundoff. Unequal
  weights use Higginson–Holod–Link rejection, which conserves them only in
  expectation; assess that across seeds or ensembles.
- The Takizuka–Abe small-angle law switches to isotropic scattering when the
  sampled variance exceeds one.
- Conservation does not imply finite-step accuracy. Check relaxation under
  timestep, cell and population refinement.
- The operator does not choose the Coulomb logarithm, validate a weak-coupling
  model for a given application, or include relativistic collision physics.
- Particle inputs must be finite. An accepted update that cannot be represented
  as a finite velocity raises `ArgumentError`.

## Method

### Pairing

Only positive-weight particles pair. In a cross channel each population is
shuffled within the cell, the smaller list is cycled, and every entry of the
larger list is visited. A smaller-list particle used `D_j` times uses density
coefficient `max(Na,Nb)/D_j` on each visit, so reuse cancels at first order,
including for nonintegral count ratios.

A self channel has `N-1` partners per particle. Even lists use disjoint pairs;
odd lists use one half-strength three-edge cycle plus disjoint pairs. Empty and
single-particle cells do not collide.

For a pair, the rate uses `max(wi,wj)` and each side accepts its update with
probability `w_other/max(wi,wj)`. The centre-of-mass transform uses the physical
masses. References: [Takizuka and Abe (1977)](https://doi.org/10.1016/0021-9991(77)90099-7),
[Higginson, Holod and Link (2020)](https://www.osti.gov/servlets/purl/1623345).

### Rate

With `mu = ma*mb/(ma+mb)`, `V = prod(dx)` and `s = max(norm(g), u_floor)`:

```text
K        = (qa*qb)^2 * logLambda / (8*pi*epsilon0^2*mu^2)
variance = K * dt * weight_to_number * wmax * count / (V * reuse * triplet * s^3)
```

For a self pair `count = N-1` and `reuse = 1`. For a cross pair `count` is the
larger population's count and `reuse` is the chosen smaller-list particle's
actual reuse count. `triplet` is 2 on an odd self-triplet edge and 1 otherwise.

For an unlike pair with `f = mb/(ma+mb)`, the small-step reference (away from
the speed floor), summed over eligible partners, is

```text
E[Δva]/dt   = -2*f*K*weight_to_number*wb*g/(V*|g|^3)
Cov(Δva)/dt =  2*f^2*K*weight_to_number*wb/(V*|g|) * (I - g*g'/|g|^2)
```

The rate keeps the original masses, widths, weights and integer counts through
binary scaling, so intermediate products do not overflow or underflow. Near
variance one, a Float32 call first re-evaluates in Float64 and accepts the side
of one only outside the guard `(64 + 4D)*eps(Float64)`. Otherwise an exact
rational comparison against Machin-formula bounds on π decides; it does not
depend on the caller's BigFloat precision.

### Numerical range

The sampled-angle code in `src/particles/coulomb_scattering.jl` is shared by the
cell-local and prescribed-rate methods. With `δ = tan(θ/2)`, it uses
`cos(θ) - 1 = -2δ²/(1+δ²)` to keep tiny deflections. An exactly null rotation
leaves the velocity bits unchanged and consumes the usual draws. Widened,
compensated or exact arithmetic completes updates that ordinary precision would
lose; the exact path can allocate.

### Population weight normalization

The prescribed-rate method (`src/particles/collisions.jl`) normalizes weights by
their maximum and takes the mean over the whole population, zero weights
included. Hardware floats accumulate in compensated Float64 or wider; BigFloat
uses local guard bits. A positive weight that rounds to zero after
normalization is rejected before pairing. The cell-local method counts positive
weights per cell instead.

## State, failures and coupled evolution

Validation runs before sampling. Velocities are staged and published for every
population only after all channels succeed. A validation or sampling failure
leaves particles unchanged, though the RNG and workspace may have advanced.
Positions, weights, ids, tags, charges and masses never change. The call returns
the same `species` collection.

A stand-alone call's RNG is not part of any particle checkpoint. Save the evolved
RNG with the ordered particle state for exact continuation, and recreate the
workspace on restart.

For coupled runs, the family guides define phase, normalization and checkpoint
policy:

- [Serial electrostatic PIC](COLLISIONAL_ELECTROSTATIC.md)
- [Serial electromagnetic PIC](COLLISIONAL_EMPIC.md)
- [Serial hybrid PIC](COLLISIONAL_HYBRID.md)
- [Native-pencil electrostatic PIC](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md)
- [Native-pencil electromagnetic PIC](DISTRIBUTED_COLLISIONAL_EMPIC.md)
- [Native-pencil hybrid PIC](DISTRIBUTED_COLLISIONAL_HYBRID.md)

## Tests

Source: `src/particles/coulomb_local.jl`, `src/particles/coulomb_scattering.jl`,
`src/particles/collisions.jl`.

| Topic | Test file |
| --- | --- |
| Pairing, cells, conservation | `test/test_local_coulomb.jl`, `test/test_local_coulomb_boundaries.jl` |
| Physical rate and variance-one boundary | `test/test_local_coulomb_rates.jl` |
| Generator statistics, thermal relaxation | `test/test_local_coulomb_statistics.jl`, `test/test_local_coulomb_thermal.jl` |
| Arithmetic range | `test/test_local_coulomb_range.jl`, `test/test_coulomb_angle_range.jl`, `test/test_coulomb_sampled_update.jl` |
| Finite draws, null rotations | `test/test_coulomb_finite_draw.jl`, `test/test_coulomb_null_rotation.jl` |
| Population means | `test/test_coulomb_weight_mean.jl` |
| Workspace allocation | `test/test_local_coulomb_resources.jl` |

## Serial resource campaign

Dispatch `collision-resources` in [Implementation essentials](../.github/workflows/implementation-essentials.yml).
The [timing driver](../benchmark/collisions.jl) compares reuse against default
allocation in Float32 and Float64. Each pair starts with identical particles
and independent `Xoshiro(12)` generators. The complete public call includes
validation, binning, pairing, scattering and velocity publication. Setup is
outside the timer.

| Local profile | Grid | Occupied cells | Markers per occupied cell by species |
| --- | --- | ---: | --- |
| Single | 1024 | 1,024 | 8 of equal weight |
| Mixed | 32² | 1,024 | 8, 4, 1, 2 with the fourth species neutral |
| Balanced | 16³ | 4,096 | 13, 5 |
| Clustered | 16³ | 512 | 97, 31 |
| Extreme | 16³ | 1 | 65,537, 3 |
| Production size | 32³ | 32,768 | 25, 7 for 1,048,576 total markers |

The mixed case alternates weights 1 and 2⁻³². Other multispecies cases use
1 and 1/8. The homogeneous Coulomb, BGK and neutral MCC controls use 101,
1,001 and 10,001 markers.

After one warmup the driver alternates first position over five timed pairs
and measures allocated bytes on the seventh call. It checks finite velocities,
exact agreement, RNG state and the next draw. Logs give minimum ns per marker,
raw times, medians, the median paired ratio and the ratio of medians
(reuse divided by default). Preserve zero allocations for ordinary reusable
calls and the existing test budgets. Investigate nonzero scratch bytes before
accepting a workload.

Dispatch `collision-peaks` for process memory. The [peak driver](../benchmark/collision_peak_memory.jl)
compares `143f2892` with the candidate on one runner per precision. Both
checkouts use the same manifest. Each of the 18 profile and storage pairs
runs seven fresh processes per revision in alternating order, at the largest
homogeneous size and for every local case. Processes run one at a time.

Each record holds the package-load peak and, after the Linux high-water mark
is reset, the peaks after setup, warmup and the same six subsequent calls.
`process` is the overall peak and `growth` is the increase over the loaded
package. A metric fails when every candidate value exceeds every baseline
value. With equal distributions that happens once in 3,432 comparisons.
A second live production workload must fail the same comparison, and both
revisions must reach identical velocities and RNG draws. A flat peak can
hide transient allocations.

The [Float32 comparison at `389ec07f`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50456204795/job/155685218375)
failed 4 of 18 pairs, all on `process`: BGK reuse, both MCC pairs and
`local-single` reuse. No pair failed on `growth`, whose median fell by 1.7 MB
over the 126 paired rounds. The package-load peak rose in 125 of them, by a
median of 1.2 MB. It set `process` in every BGK and MCC observation of both
revisions, but in none of `local-single`. The [Float64 job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50456204795/job/155685218602)
failed 5 of 18: `Coulomb` default, both BGK pairs, MCC default and
`local-production` reuse, the only pair that failed on `growth`. Its growth
regression disappeared when setup garbage was freed before the first call.
The gate is unchanged and open.

The [load probe](../benchmark/package_load_memory.jl) measured only loading, in
seven processes for each of eight revisions from `143f2892` to `8014968e`
([run at `719c37d6`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50459931941)).
The median peak went from 367.8 to 368.9 MB, with overlapping ranges. Five of
the six revisions between them lay below the baseline, down to 364.6 MB. The
package image grew from 45.7 to 46.5 MB, with the largest step, 0.48 MB, between
`7ae30df1` and `dbc2bca1`. That interval contains `308b9f30`, which precompiles
the shared particle storage checks. [A comparison of named revisions](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50472747156)
puts 0.45 MB of that step in `308b9f30` itself, 45.94 to 46.39 MB. Its median load peak
moved from 366.5 to 366.7 MB with overlapping ranges, so these statements do not
explain the gate. In that run all seven peaks of `a845b79a` lay above all seven of
`143f2892`, with medians of 368.0 and 364.7 MB. [A second run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50473631029)
at `06ed667f` gave 366.4 and 365.3 MB, again without overlap. Loading the package after its
dependencies adds 57.5 MB, against 56.5 MB at `143f2892`. The dependencies add the same
89 MB at both revisions, so the difference is in the package itself.

These measurements establish a baseline for optimization. Require unchanged
seeded results, no allocation or peak memory regression and both time ratios
at most 1.5 against the same policy on the parent revision under controlled
conditions. A hosted comparison of two storage policies alone cannot settle
that revision comparison or qualify coupled production stepping.

[Julia 1.13.5 on `143f2892`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49435303756/job/152170583414)
passed 472 assertions. All 30 reusable calls allocated zero bytes in the
warmed allocation sample. The 18 pairs of fresh processes included these
1,048,576-marker observations.

| Type | Median time, reuse / default | Peak RSS in bytes, reuse / default |
| --- | --- | --- |
| Float32 | 159.45 / 169.87 ms | 578,961,408 / 631,799,808 |
| Float64 | 184.33 / 201.24 ms | 627,085,312 / 688,988,160 |

The [revision comparison](../benchmark/collision_comparison.jl) applies both
policies to the baseline and candidate in one process. It resets velocities
and RNGs outside each batch, then compares particle fields, RNG states,
allocation counts and bytes. Each of 60 cases uses 30 alternating pairs
after five warmed batches of at least 50 ms of thread CPU time. Both wall
time ratios must lie in [2/3, 1.5] for identical work, exceed 1.5 for four
doubled-work controls and stay at or below 1.5 for the candidate.

The candidate avoids a second scan of validated species when allocating
workspace. Each cell computes the native scattering coefficient once per
reuse count. A cyclic index traverses the shorter permutation in the original
pair order. Exact variance decisions still use the original physical factors.

[Julia 1.13.5 on `fb08c732`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49437589580/job/152178472796)
passed 472 assertions and all 124 timing comparisons against `143f2892`.
The 30 reusable profiles again allocated zero bytes. The ranges below
include both time ratios and both precisions.

| Comparison | Cases | Observed ratio range |
| --- | ---: | ---: |
| Identical work | 60 | 0.8825–1.0214 |
| Doubled work | 4 | 1.9847–2.0117 |
| Candidate | 60 | 0.9278–1.0067 |
| Candidate, extreme occupancy | 4 | 0.9675–0.9863 |
| Candidate, production size | 4 | 0.9384–0.9829 |

Process peaks varied in both directions between hosted runs. In the
million-marker case, scratch peaks rose by 241,664 and 921,600 bytes
for Float32 and Float64, respectively. Default peaks fell by 12,869,632
and 27,598,848 bytes. The same-run comparison establishes timing,
allocation and seeded equivalence. Peak-memory acceptance remains open.

[Seven paired processes per case](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50441106188)
then compared `c2c54cf0` with `143f2892`. All trajectories agreed and both
doubled-workload controls were detected in each precision. The gate failed
for these cases. Growth is the median increase over the loaded package.

| Type | Failing cases | Growth, `143f2892` → `c2c54cf0` |
| --- | --- | --- |
| Float32 | Coulomb, both policies | 27.8–30.6 → 36.8–38.5 MB |
| Float32 | BGK, default | 14.6 → 16.3 MB |
| Float64 | Coulomb, both policies | 28.1–29.2 → 35.4–35.5 MB |
| Float64 | BGK, both policies | 15.3–16.6 → 17.7–18.1 MB |
| Float64 | MCC, both policies | 1.2 → 1.4 MB |
| Float64 | Balanced local, default | 63.1 → 64.6 MB |

The homogeneous cases reach their peak in the first call, and the next six
calls add nothing. The driver now also records first-call compilation, repeats
the calls on a second workload and lists the methods that only one revision
compiles.

[A second run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50444539709)
at `4efba508` repeated the Float64 Coulomb failure, 26.8–27.6 → 32.0–34.7 MB.
Both BGK policies passed. The second workload, with its code already compiled,
raised the peak by zero bytes on both revisions. Memory kept from the first
workload can hide a small increase there. For Coulomb, first-call compilation
took 0.07 to 0.09 s longer on the newer revision, while both compiled the same
59 methods. This points to compilation, not particle storage. The job then
stopped because the Linux peak counter read 104 KiB below an earlier reading,
so the driver now keeps the running maximum.

[The first complete run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50453568952)
compared `61a17464` with `143f2892`. Every trajectory agreed and all four
doubled-workload controls were detected. Float32 passed all 18 comparisons.
Float64 failed five:

| Float64 cases | Failing metric | `143f2892` → `61a17464` |
| --- | --- | --- |
| BGK and MCC, both policies | Process peak | 480.4–481.1 → 484.1–484.2 MB |
| Million-marker local, reuse | Process peak | 590.6 → 599.1 MB |
| Million-marker local, reuse | Growth | 131.2 → 136.5 MB |

Loading the package sets the BGK and MCC process peaks, and it rose by 3 to 4 MB
between the revisions. Growth over the loaded package passed for both models.
In the million-marker case the first call added 58.4 MB instead of 50.3 MB. A
second workload, with its code already compiled, added 112.2 MB on the new
revision and 115.0 MB on the old one, so the reused path needs no extra storage.

Hypothesis (untested): garbage left by setup decides which pages the first call
can reuse. For a growth failure the driver now repeats the comparison with a
collection before that call. This explains a failure and does not clear it.
Peak-memory acceptance stays open.

After collision storage validation changed, [the run at `11844a67`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49456338467/job/152242196653)
passed 514 assertions, 64 timing controls and 60 candidate comparisons.
Candidate time ratios spanned 0.940–1.022 against `143f2892`. In the
1,048,576-marker case the scratch and default process peaks were
583,946,240 and 633,151,488 bytes for Float32, and 626,692,096 and
688,189,440 bytes for Float64. These are workspace comparisons within
one revision. They do not resolve peak variation between revisions.
