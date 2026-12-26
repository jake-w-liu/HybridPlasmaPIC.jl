# Unequal-weight CUDA collisions

On one NVIDIA RTX PRO 4000 Blackwell, a four-seed test of the resident
[CUDA electrostatic solver](CUDA_ELECTROSTATIC.md#resident-cell-local-coulomb-scattering)
found a largest deviation of 2.86 standard errors against a limit of five.
This covers endpoint self scattering, matched cross scattering and cross
scattering with cyclic reuse. It tests the prescribed CUDA rate law. [Physical rates](#physical-rate-beams)
use separate tests below.
[Physical-rate normalization on CPU pencils](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#unequal-weight-statistics-on-actual-ranks)
has a separate reference.

## Beam reference

The [test](../test/device/cuda_collision_statistics.jl) advances a complete
Float64 Verlet interval with scalar indexing disabled, `dt = 1/64`,
2,048 half-unit cells and seeds 2026122601–2026122604. The beams point along
z. Their uniform grid charge projects to zero electric field, checked at
the collision boundary. Every active cell has one light marker of weight
one and one heavy marker of weight three. The opening relative speed is
one, above the floor of 1/8. The self case uses CIC, equal masses and
initial speeds 3/4 and −1/4. The matched case uses TSC, masses 1 and 2
and speeds 1/2 and −1/2.

With `v = gcoeff * dt` at this speed, the cosine of the deflection is
`c = (1 − v Z²)/(1 + v Z²)` for standard normal Z when `v ≤ 1`.
The reference integrates its first, second and fourth moments over
the normal density. It also checks the mean half-angle tangent squared
and the probability that its value is at most v. For `v > 1` the
cosine is uniform on [−1,1]. Switching to the isotropic law at equality
would change the expected cosine from 0.31136 to zero.

For heavy mass m, let `f = m/(1 + m)`. The light z kick is
`f (c − 1)`. Each transverse second moment is `f² E[1 − c²]/2`
because the azimuth is uniform. The heavy recoil is accepted with
probability 1/3 independently of the angle. The test matches each
accepted recoil to its light partner and checks the cosine separately
for accepted and rejected kicks. If I is the acceptance indicator,
the total signed momentum and kinetic changes equal the light changes
times `1 − 3I`, which has zero mean and variance two.

These means use 8,192 pairs per row. The maximum discrepancy in each row
uses the individual seed tests, including transfer, recoil and angular checks.
The same seed reuses draws across coefficients and CUDA versions.

| Channel | v | Expected z kick | Measured z kick | Measured x², y² | Expected each | Largest deviation in standard errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Self | 1/16 | −0.05339 | −0.05343 | 0.02370, 0.02252 | 0.02309 | 2.65 |
| Self | 1 | −0.34432 | −0.34431 | 0.07950, 0.07601 | 0.07784 | 2.36 |
| Self | 2 | −0.50000 | −0.50086 | 0.08507, 0.08186 | 0.08333 | 2.22 |
| Matched | 1/16 | −0.07119 | −0.07149 | 0.04093, 0.04151 | 0.04105 | 2.84 |
| Matched | 1 | −0.45909 | −0.45890 | 0.13810, 0.13704 | 0.13838 | 2.14 |
| Matched | 2 | −0.66667 | −0.67182 | 0.14835, 0.14766 | 0.14815 | 2.33 |

The heavy acceptance fractions were 0.32910 for self collisions
and 0.31897 for matched collisions. A method that updated the heavy
marker on every encounter would miss the probability and the signed
balances. Using the smaller mass fraction for the light kick in the
matched case would halve its mean.

## How occupancy changes the rate

Each cell has two repeated heavy markers and five fresh light markers
at rest. After shuffling, one heavy marker meets three partners and the
other meets two. Heavy speeds vary by cell from 1 to just below 1.5.
Accepted kicks contract the relative speed, so the floor of two sets the
denominator throughout the chain. The variance is
`72 × dt × 5 × 3 / (r × 2³)` for r encounters. The two chains lie on
opposite sides of the unit-variance switch. Replacing r by a common mean
would put both below the switch.

In units of the opening heavy speed, the heavy velocity H changes to
`H + I f (R H − H)`, where R rotates the relative vector and here
`f = 1/3`. With `p = 1/3` and `A = E[1 − c]`, the mean axial velocity
after r encounters is `(1 − p f A)^r` and the mean squared speed is
`(1 − 2p f (1 − f) A)^r`. The probability of no recoil is `(1 − p)^r`.
The test propagates second and fourth moments to bound sampling error.
Conditional signed energy and momentum changes have zero mean, so their
variances add across encounters.

| Partners | v | Mean cosine | Mean axial velocity | Mean squared speed | No recoil |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.703125 | 0.41933 (0.41851) | 0.81430 (0.81842) | 0.75800 (0.76318) | 0.29639 (0.29630) |
| 2 | 1.0546875 | 0.00153 (0) | 0.78825 (0.79012) | 0.72342 (0.72565) | 0.43970 (0.44444) |

Parentheses give predictions. A separate ownership check uses the
[host Philox primitive](DEVICE_COUNTER_STREAM.md) for the shuffled row
order and acceptance addresses. It reconstructs the heavy velocity from
each light recoil and tests `|H − 3L/2| = |H|` for the outgoing light
velocity L. A second deck follows 65 partners per chain in 16 cells.
The rate predictions above use no sampled Philox reference.

## Failure and continuation

The [nonuniform fixture](../test/device/support/cuda_collision_statistics.jl)
has populated, empty and one-sided cells, both orientations of the
occupancy imbalance, and evolving electric fields. After one accepted
step, opposite finite velocities force a relative-velocity overflow in
the selected device scatter. Each of the three channels rejects the
step, returns to the caller's context and stream, preserves the snapshot
and reproduces the next accepted step after input repair.

At `0ac06cbc` the shared CUDA and Metal host checks began rejecting five
impossible checkpoint histories. The original CUDA reader accepted an
energy transfer without events, a triplet with just one earlier event,
cross work without earlier cross pairs, a self pair for a single marker
and an excess of prior matched pairs. The last interval and the preceding
intervals now have separate bounds. For P self events including T
triplets, the occupancy is `2P − 3T` rows. The checks preserve genuine
earlier work when the latest interval has zero events. The stored phase
and latest device replay cannot establish every earlier pairing.

Self pairs cannot span populations or intervals. The CUDA and Metal
readers check the latest interval and all preceding intervals separately
against the fixed number of markers of each active species. In C cells
with n markers, t triplets leave at most ⌊(n − 3t)/2⌋ ordinary pairs.
At most C − t cells can hold singletons. When t = 0 and n > C, at least
one cell must hold pairs. These bounds rule out, for instance, a
historical self pair from two different one-marker populations. The
readers combine the bounds in one pass over the species, independent
of the number of completed steps.

For cyclic cross collisions of populations a and b, one interacting
cell gives at most max(a,b) events. Each additional interacting cell
uses at least one row on its smaller side. With two or more interacting
cells, the count is at most a + b − 2. Either empty population gives
zero events. A test with opposite 3:1 occupancies in two cells reaches
the limit of six, restores an archive and advances another step.
For a prescribed velocity bath, no active species with positive
weight means that all energy and momentum receipts must be zero.

The [restart driver](../benchmark/cuda_collision_statistics.jl) reinitializes
once to epoch one, advances two steps and writes a raw checkpoint and an
archive. A fresh reader starts with empty populations and restores nine
markers per species. No node sees more than two deposits per species in
this deck, so atomic addition order does not affect the result. Snapshots
at steps 2, 3 and 4 must match bitwise apart from runtime provenance.
The next two diagnostic reports also agree exactly. This covers schemas
9–12 and 19–20, including simultaneous self and cross stages. It does not
establish bitwise identity for arbitrary atomic reductions.

## Signed kinetic work

With an unchanged common y velocity of `2^600`, the CUDA work reduction
scaled order-one x and z velocities down so far that their squares
underflowed. The original self, matched and reused ledgers reported zero.
Exact changes of kinetic energy from the represented velocities were
−0.00142838, −0.02037538 and +0.00133319. A velocity bath using the
same reduction lost +0.08257759. At `bbd707cc` the reduction began ignoring
unchanged magnitudes when choosing the scale and summing the changes.
All four examples now pass. The same tests at `2^300` check ordinary
scaling for each collision policy.
Old checkpoints with an incorrect last collision receipt can fail the
existing exact replay check. The CUDA/MPI bath calls this routine too.
Its multi-device operation still needs separate qualification.

## Cost of exact endpoint diagnostics

The host diagnostic now subtracts exact sums over the opening and closing
velocities. It reuses the closing kinetic energy and the package's exact
accumulators. The previous implementation converted every component of
every active row to a rational number and accumulated each change in turn.
The new approach also visits inactive rows. A neutral marker at speed
`2^700` tests exact cancellation when its energy exceeds Float64 range.
At both problem sizes, exact work and all three momentum components
equaled independent sums of rational per-row changes at steps 1 and 10.

The [before](../benchmark/measurements/cuda_collisions_2026_12_26/before.txt)
and [after](../benchmark/measurements/cuda_collisions_2026_12_26/after.txt)
measurements used CUDA.jl 6.4.1. The TSC reuse fixture enabled both self
stages with coefficients 3 and 5 and used seed 2026122601, seven markers
per cell and `dt = 1/64`. Times are medians in milliseconds, including
synchronization. Trial zero warmed up each operation. Each step series
consisted of nine consecutive steps after a priming step. The other
medians use three calls each. Host allocations use decimal MB.

| Cells | Version | Setup | Step | Step bytes | Diagnostics | Diagnostic MB | Save | Load | Archive | Resume |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | Before | 2.15 | 4.49 | 141,840 | 6.61 | 5.615 | 15.71 | 5.59 | 74.66 | 5.15 |
| 64 | After | 2.11 | 4.29 | 141,840 | 2.03 | 0.237 | 17.06 | 4.13 | 66.21 | 5.37 |
| 4,096 | Before | 5.27 | 5.68 | 280,256 | 541.62 | 357.832 | 21.34 | 10.44 | 77.84 | 13.98 |
| 4,096 | After | 5.53 | 6.99 | 280,240 | 11.56 | 9.251 | 17.49 | 10.72 | 70.65 | 14.07 |

At 4,096 cells the time and allocation ratios for the diagnostic were
46.9 and 38.7, exceeding the diagnostic target of two for both. The
unchanged step had a 23% higher median on this shared machine. Its range was
4.88–8.85 ms before and 5.39–11.47 ms after. These samples support a
speedup claim only for the host diagnostic. Process peak memory reported
during timing was 1.92 and 1.79 GB respectively. The largest live device
allocation sample was 31,939,512 bytes for both runs. The samples cannot
bound peak device use between calls.

After ten steps the small and large cases recorded 640 and 40,960
triplets, 3,200 and 204,800 cross pairs, and total energies 615.9349831925375
and 38818.537434538135 at Float64 precision. The largest projected Gauss
error was below `8.25e-16` against a limit of `1e-10`. Last bits of some
transfers varied between runs. Both raw and archive round trips preserved
each run's snapshot and report exactly.

CUPTI recorded one additional step at each size after timing. Both builds
transferred 976 bytes from device to host in 41 calls and eight bytes
from host to device in one call per step. Six device copies totaled
10,752 bytes and 688,128 bytes for the small and large cases respectively.
The step still requires repeated scalar transfers.

## Reproducing the runs

On 26 December 2026 a Windows host with driver 596.36 ran Julia 1.13.5,
one Julia thread and one OpenBLAS thread. The paired builds started at
`0ac06cbc` with the `velocity_bath.jl` change from `bbd707cc`. The second
also included the `checkpoint.jl` and statistics test changes from
`f9598cac`. These isolated runs exclude unrelated concurrent changes.

Both [CUDA.jl 6.4.1 with runtime 13.4.0](../benchmark/measurements/cuda_collisions_2026_12_26/cuda641.txt)
and [CUDA.jl 6.6.0 with runtime 13.5.0](../benchmark/measurements/cuda_collisions_2026_12_26/cuda660.txt)
passed 930 of 930 checks on the second build, including 734 in this
campaign and 196 in the other electrostatic tests. Each log starts with
36 restores in three groups. CUDA.jl 6.4.1 wrote all three groups, using
the optimized build, the [original implementation](../benchmark/measurements/cuda_collisions_2026_12_26/original-writer.txt)
and the build with the scale fix alone, in that log order.
[Earlier failure excerpts](../benchmark/measurements/cuda_collisions_2026_12_26/rejections.txt)
omit local paths, stack traces and full snapshots.

Use two Julia projects `$env641` and `$env660` with this checkout developed,
MPI installed and CUDA.jl pinned to the respective versions. From the
repository root, outside MPI, run the following PowerShell commands.
The writer needs a new directory. Each reader runs in a new process.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:HPIC_CUDA_COLLISION_REPORT = "1"
$flags = "--startup-file=no", "--threads=1", "--compiled-modules=existing"
$driver = "benchmark/cuda_collision_statistics.jl"
$history = Join-Path ([IO.Path]::GetTempPath()) ([IO.Path]::GetRandomFileName())
julia @flags --project=$env641 $driver write $history
foreach ($project in $env641, $env660) {
    julia @flags --project=$project $driver read $history
    julia @flags --project=$project test/runtests.jl device/cuda_collision_statistics device/cuda_electrostatic
}
$env:HPIC_CUDA_TRACE = "1"
julia @flags --project=$env641 $driver measure
```

The recorded runs grouped the three reads and the tests into separate
modules within each reader process. Each measurement log also includes
the following untimed comparison, then a fresh history for the corresponding
build. To repeat the comparison, run this loop after loading
`test/device/cuda_collision_statistics.jl` from `f9598cac`.

```julia
for n in (64, 4096)
    st = collision_chains(n, COLLISION_SEED; self = (3.0, 5.0))
    for k = 1:10
        step!(st)
        k in (1, 10) || continue
        work, impulse = direct_transfer(snapshot(st))
        report = cuda_electrostatic_host_diagnostics(st).coulomb_source
        @test report.last_exact_work == work
        @test report.last_exact_momentum == impulse
    end
end
```

## Physical-rate beams

The [physical rate](CUDA_ELECTROSTATIC.md#physical-rates-from-the-closing-cell)
uses charge, reduced mass, a supplied logarithm, weights and closing cell
occupancy. Solving that formula for the logarithm gives a prescribed
variance at unit speed. The two-marker tests use `dx=1/2`, number scale
1/2, weights 1 and 3, and the four seeds above. Both self scattering and
cross scattering with a single use per partner passed the same five
standard error checks, including conditional recoil and signed balances.

| Channel | Heavy acceptance | Mean light z kick at 1/16 | At 1/2 | At 2 | Largest deviation in standard errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Self | 0.32910 | −0.05343 | −0.24222 | −0.50086 | 2.65 |
| Reuse | 0.33008 | −0.07076 | −0.32253 | −0.66825 | 3.25 |

The shape tests compare locally calculated rates against prescribed
equivalents over several occupancies. They scale the logarithm, permittivity
and number conversion together by 2⁶⁰⁰ or 2⁻⁶⁰⁰. The collision records
and particle endpoints were identical. At unit variance a borderline
physical pair rejected the step without changing its snapshot. Values
scaled by 1 ± 2⁻³⁰ passed.

On the RTX PRO 4000 Blackwell with Julia 1.13.5, both
[CUDA.jl 6.4.1](../benchmark/measurements/cuda_collisions_2026_12_27/cuda641.txt)
and [CUDA.jl 6.6.0](../benchmark/measurements/cuda_collisions_2026_12_27/cuda660.txt)
passed 659 electrostatic and 1,331 statistical checks. A separate 6.4.1
process wrote CIC and TSC states after two steps with physical self and
cross rates, unequal weights and a new initialization epoch. A fresh 6.6.0
process restored each format into empty populations. Endpoints and
diagnostics agreed on both following steps.

## Relaxation of angular moments

The [fixed-time experiment](../benchmark/cuda_collision_relaxation.jl)
keeps two equal markers in each of 32,768 cells. Each starts a unit
distance from the edge at speed 1/2. The pair has zero momentum, so the
linear deposits of the two markers sum to a uniform grid charge. The
relative speed stays one throughout the unit interval. A physical rate
of 1/2 gives one-step variance 1/(2k) for k equal steps.

Write z for the relative direction along the initial beam. Uniform azimuth
and the Legendre addition theorem multiply the expectation of Pℓ(z) by
the mean Pℓ(cos θ) at each encounter. Independent midpoint integration over
the Gaussian density predicts both moments and their sampling variances
from orders 1, 2 and 4. As k increases the moments approach
exp(−ℓ(ℓ+1)/2). Four new seeds, 2026122621–24, give 131,072 pairs per row.

| Steps | Predicted P₁ | Measured P₁ | Predicted P₂ | Measured P₂ |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.431975 | 0.431360 | 0.095180 | 0.094388 |
| 8 | 0.405195 | 0.405877 | 0.074592 | 0.074678 |
| 16 | 0.388375 | 0.390824 | 0.062879 | 0.064154 |
| 32 | 0.378697 | 0.377669 | 0.056541 | 0.055981 |
| 64 | 0.373450 | 0.371746 | 0.053223 | 0.051505 |

Both versions passed 159 checks. The largest single-seed deviation was
2.35 standard errors. The squared relative speed differed from one by
at most 2.23 × 10⁻¹⁵. Fitted orders against the diffusion limit were
0.884 and 0.932 by quadrature and 1.003 and 1.140 on the device.
Sampling uncertainty in each pooled mean was about 0.0013, comparable
to the last P₂ error. This measures repeated binary rotations in isolated
pairs. Relaxation in a mixing plasma, coupled electromagnetic and hybrid
models, physical Metal and multi-GPU operation require separate evidence.

Use the two projects above with two threads. Run the electrostatic and
statistical files and `benchmark/cuda_collision_relaxation.jl` directly.
Set `HPIC_CUDA_COLLISION_REPORT=1` for the seed records and
`HPIC_PHYSICAL_COULOMB=1` for the benchmark writer, reader and cost mode.
Use a new directory for each writer.

## Physical rate cost on a mixed plasma

The [benchmark](../benchmark/cuda_collision_statistics.jl) uses five
unit-weight light markers and two triple-weight heavy markers per cell.
The TSC run includes both self stages and cyclic cross collisions.
At the opening occupancy the physical settings give self coefficients
3 and 5 and a cross coefficient of 72, matching the prescribed run.
When occupancies change, the two rate laws need not give the same path.

The separate [prescribed](../benchmark/measurements/cuda_collisions_2026_12_27/prescribed-cost.txt)
and [physical](../benchmark/measurements/cuda_collisions_2026_12_27/physical-cost.txt)
processes at `c27b8f82` each ran with one thread and CUDA.jl 6.4.1.
The 4,096-cell median setup time increased from 3.499 to 5.610 ms.
A [repeat in alternating order](../benchmark/measurements/cuda_collisions_2026_12_27/alternating.txt)
used `measure-pairs` in one Julia process with tracing off. Both modes
ran once for warmup and six times for measurement. Each row gives the
median across those six medians. Each inner median uses nine synchronized
step samples or three samples for the other operations. Times are in ms.

| Cells | Rate | Setup | Step | Host bytes per step | Diagnostics | Raw save / load | Archive / resume |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | Prescribed | 1.913 | 4.148 | 141,840 | 1.914 | 15.460 / 5.437 | 67.539 / 5.932 |
| 64 | Physical | 1.688 | 4.133 | 141,968 | 1.828 | 15.958 / 5.760 | 69.936 / 5.813 |
| 4,096 | Prescribed | 3.045 | 5.694 | 280,320 | 10.678 | 18.992 / 11.289 | 82.559 / 14.490 |
| 4,096 | Physical | 2.988 | 5.808 | 280,448 | 10.266 | 19.361 / 10.533 | 83.362 / 15.521 |

The 4,096-cell paired setup ratios ranged from 0.28 to 1.41 with median
0.997. One 64-cell setup ratio reached 1.58. Both step ratios stayed
between 0.94 and 1.13. These timings include other CPU workloads.
The process peak including compilation was 1.917 GB. The largest
ten-step projected Gauss residual was 1.07 × 10⁻¹⁵ or less.

CUPTI reported the same transfers for both modes and sizes. Each step
downloaded 976 bytes in 41 records and uploaded eight bytes. Six internal
device copies totaled 10,752 or 688,128 bytes at the two sizes. Explicit
diagnostics and persistence download more data. These results measure
the overhead of changing the input law on this device.
