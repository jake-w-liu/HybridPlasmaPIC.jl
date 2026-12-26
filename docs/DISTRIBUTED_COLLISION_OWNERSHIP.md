# Collision cells and particle reuse on MPI ranks

## Target and checks

M016 covers collision-cell ownership, physical rates and per-rank restart
of the [electrostatic](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md) and
[electromagnetic](DISTRIBUTED_COLLISIONAL_EMPIC.md) models. P03 also
requires device evidence. The tests below use the carried split on a
single host and complement the [global stream checks](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md).
Their reference limits were fixed before the runs.

### A heavy marker with two partners

Two light markers have charge −1, mass 1 and axial velocity 1/2. One
heavy marker has charge 2, mass 2 and axial velocity −1/2. All weights
are one. Their colocated charges cancel for the opening field. All
three drift through the periodic y seam to a different rank. The new
integer-time positions determine their collision cell. A rank must
allocate one bin for each owned cell and use the global volume 1/4.

The heavier marker is used twice. Thus the cross density factor for
each encounter is 2/2. With unit permittivity and number conversion,
the reduced mass is 2/3 and the squared charge product is 4. Choose the
Coulomb logarithm so the first angular variance is `log(2)/2` for unit
relative speed. For relative speed `u` in either encounter the exact
mean law gives

```text
variance = log(2)/(2u³)
cos θ = 2(1−U)^tanh(variance) − 1
```

The independently predicted partner order and draws use the global
cell key. Infer the intermediate heavy recoil from the first light
kick using momentum conservation, then compute the relative speed
and direction for the second encounter. Bound absolute errors in the
two angle cosines, relative speed squared and each component of final
momentum by `256eps(Float64)`. The first recoil leaves a second relative
speed of at least 1/3. This margin covers the divisions by the squared
speed and the rounding of the two mass updates. Omitting the reuse
factor doubles the variance. Exchanging cell streams or skipping the
heavy recoil changes the second encounter.

### Independent samples

The [beam fixture](../test/support/pencil_collision_statistics.jl) gives
the light marker weight 1 and the heavy marker weight 3. Repeat with
three seeds, 20261219, 20261223 and 20261226, and 128 pairs in each of
eight cells per seed. The mean axial light kick is −1/3 with variance
1/15. Its outgoing axial velocity is below −1/6 exactly when the
deflection cosine is negative, with probability 1/8. The heavy marker
accepts with independent probability 1/3. Its outgoing axial velocity
exceeds −1/6 with probability 1/24. Check all four quantities and signed
momentum and energy at six analytic standard errors across the 3,072
independent pairs per solver. Repeating seeds across layouts does not
add samples.

Reduce the multiplicity of every marker globally, including those whose
recoil was rejected. Require one copy per input row, with its original ID,
tag and weight. For the two-encounter reference, a double rate, a stream
from the next global cell and a second encounter that ignores the first
recoil must each fail the same absolute tolerance.

## Ownership and failure checks

The [ES](../ext/pencil_collisional_electrostatic.jl) and
[EM](../ext/pencil_collisional_empic.jl) steps first advance the field
and migrate candidate particles. The
[shared collision operator](../ext/pencil_collisional_pic.jl) translates
the periodic floor cell into local logical coordinates. The
[serial scattering kernel](../src/particles/coulomb_local.jl) receives
the global grid spacings, even on a rank with empty cells. Only after
all ranks finish their local collision candidates does the step publish
the new particles, fields, clock and advanced generator. These checks
exercise the existing public API and checkpoint formats.

The [MPI test](../test/mpi/pencil_collision_ownership.jl) uses a periodic
8 × 8 × 16 grid in a 2 × 4 × 32 box, CIC, Float64 and a step of 1/64.
The process grid is `(2, ranks ÷ 2)`. After the y crossing, half the
ranks have no particles. Duplicate a light ID in the first occupied cell
before the drift. Only the receiver should reject the duplicate after
migration. All ranks must report that receiver and retain their original
particles, fields, history, phases, clocks and RNG state. Repair the ID
and repeat the step. The independent angle checks apply to this retry.

Seeded replay uses 20261202 with Philox for ES and SHA-256 for EM.
The [test stream](../test/support/pencil_collisions.jl) implements the
documented SHA-256 draws independently. Philox shares the production
generator. The unequal-weight cases use Philox in both models. Separate
tests use rank-local Xoshiro for ES and MersenneTwister for EM and
inspect a copy of each generator to check that only receivers consume
draws. Restore into an independent object. Require exact equality before
and after a second step of 1/128. Append a byte to rank 1's saved file.
Every rank must reject the damaged generation and preserve its advanced
state. These are recoverable validation errors on a working communicator.

## Measurements on 26 December 2026

The collision source and dependencies for the following runs were
unchanged between `f9dc31ec` and `7fa39421`. A single Windows host
with an Intel Core Ultra 7 265K ran Julia 1.13.5 at `-O0 --check-bounds=yes`,
one thread per rank. The local environment used MPI.jl 0.20.29,
MicrosoftMPI_jll 10.1.5+0, PencilArrays 0.19.13, PencilFFTs 0.15.4
and FFTW.jl 1.10.0.

On two ranks the maximum absolute error across 16 encounters exceeded
the `256eps(Float64)` limit for each incorrect reference. Each control
changed a single prediction on the same output particles.

| Reference | ES | EM |
| --- | ---: | ---: |
| Predicted angles, speed² and recoil | 6.66e−16 | 4.44e−16 |
| Twice the angular variance | 0.40005 | 0.42630 |
| Draws from the next global cell | 0.92363 | 0.93011 |
| Second incoming velocity before the first recoil | 0.31542 | 0.51399 |

The independent three-seed means on two ranks passed each six-standard-error
bound. Momentum and energy changes are signed and include the weights.

| Per pair | Target | ES | EM |
| --- | ---: | ---: | ---: |
| Axial light kick | −1/3 | −0.331469 | −0.340644 |
| Negative cosine | 1/8 | 0.126302 | 0.134440 |
| Heavy acceptance | 1/3 | 0.332682 | 0.339193 |
| Joint fraction | 1/24 | 0.035156 | 0.050781 |
| Axial momentum change | 0 | −0.001244 | 0.013242 |
| Kinetic energy change | 0 | 0.000207 | −0.002207 |

The test file ran in a separate Julia module on each rank. Counts sum
over processes. Times include compilation of this file. The normal test
runner selects it with `test_args = ["mpi/pencil_collision_ownership"]`
and uses four ranks unless `HPIC_MPI_RANKS` is set.

| Ranks | Assertions passed | Slowest test (s) | Peak per rank (decimal GB) |
| ---: | ---: | ---: | ---: |
| 2 | 354 | 18.0 | 0.971 |
| 4 | 610 | 18.4 | 0.972 |
| 8 | 1,122 | 20.7 | 1.022 |

A separate two-rank writer saved the first and second steps in different
directories. Fresh readers restored the first step three times and
repeated the second step each time. Two ranks matched the uninterrupted
second generation exactly, including both stock generators and both
seeded modes. Four ranks read both seeded generations with
`repartition = true`. The largest field, position and velocity
differences were zero after matching the particles by ID. Tags, weights,
source count and elapsed time agreed. The four-rank reader reached
1.354 GB per rank. The extra two-to-eight reader would have exceeded the
available memory budget. All eight ranks did run the matching-layout
checkpoint, continuation and corruption checks.

## Scope of the M016 evidence

The earlier [P10 review](DISTRIBUTED_COLLISIONAL_HYBRID.md#package-gates)
covers the same operators and checkpoint schemas. The existing four-rank
ES and EM suites also passed locally with 1,928 and 1,180 assertions
respectively. The following conclusions apply to the rank portion of
P03 on a single host.

| Gate | Result | Scope |
| --- | --- | --- |
| G1 | Pass | Carried Coulomb split, prescribed reuse and weighted acceptance laws above. |
| G2 | Pass | Shared owned cells, global spacing, staged collision and existing checkpoint owners. |
| G3 | Pass | Three wrong predictions separated from the exact rate on the same two-rank solutions. |
| G4 | Pass | Two successive kicks and one-step beam relaxation for three independent seeds, with analytic first moments and probability bounds. |
| G5 | Pass | Collective rejection after migration and after corruption of one rank file. |
| G6 | Pass | Live RNG continuation on all three layouts, fresh matching and seeded changed-layout reads, plus the [earlier layout runs](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#repartition-and-scaling-on-one-machine). |
| G7 | Pass | All 11 [CI jobs on 1f3d27dc](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51960711158) passed. Both Julia selectors resolved to 1.13.5. The eight test shards included Aqua 0.8.19, inference and JET 0.13.7. Formatting and both CUDA host jobs passed. |
| G8 | Pass | Real CPU processes on 2, 4 and 8 ranks, including empty ranks. |
| G9 | Pass | Existing [cost comparisons](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#single-host-weak-scaling-at-060adedc) and P10 review, new local memory and elapsed-time observations. The solver did not change. |
| G10 | Pass | [F29](OPENCODE_SUPPORT_MATRIX.md), [P03](OPENCODE_PACKAGE_STATUS.md) and [M016](OPENCODE_ACCEPTANCE_TRACKER.md) link these results and retain the outstanding gates. |

These measurements cover the rank ownership milestone. They do not
establish long-time unequal-weight relaxation or performance across
nodes. Device pairing, rejection, statistical checks and restart require
their own hardware evidence for P03.
