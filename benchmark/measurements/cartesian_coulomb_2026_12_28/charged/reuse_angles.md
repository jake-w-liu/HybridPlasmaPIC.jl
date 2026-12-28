# Repeated visits and the measured angle law

The [history test](portable/reuse_counts.jl) considers both self channels
and cyclic reuse. Let `k` be a number of intervals, `P` the self event
count, `T` the triplet count and `R` the cross count. For a species with
`n` rows against `m` in `C` cells, let `X` count all rows beyond the
first in each occupied cell over those intervals. Two bounds apply.

* Every visit beyond `k*m` uses another row of the first species in a
  common cell. Thus `X ≥ R - k*m`.
* Its number of empty cells over all intervals is `X + k*(C-n)`.
  Each interval without an empty cell contributes at least `m`
  visits. Thus `X ≥ k*(n-C) + max(0,k-floor(R/m))`.

Call the larger of these bounds and zero `d`. Each cell with `r` rows
contributes `floor(r/2)` to `P - 2T`. The species needs at least
`ceil(d/2)` such units. For positive even `d` it needs one more unless
a triplet is available, as every even nonempty cell supplies one less
surplus row than twice its units. Add the demands of the two species
before comparing with the saved totals. This uses constant storage
and gives a necessary condition on the saved counts. Many earlier
cell arrangements can have the same counts.

Take three rows per species in three cells. If the only self interaction
is one ordinary pair or one triplet, the other species must have one
row in each cell. Cyclic reuse therefore requires three visits.
Altering only the accumulated count to put four visits
in a previous interval used to pass restore, replace an existing archive
and advance the solver. The new test also checks two visits, preservation
on refusal, a successful fresh continuation and four legitimate visits
with both self channels or only one.

## Transport with speed-dependent rotations

Run [reuse_angles.jl](reuse_angles.jl) from the repository root using the
Julia arguments from the [charged-cell study](README.md). The NGP
grids have 4,096, 64 × 64 and 16 × 16 × 16 cells. The width tuples
are (1), (3/2,1) and (3/2,2,1), respectively. The two species have
charge and mass (−1,1) and (1,2). Advance by 1/16 with a common
longitudinal velocity of 16. The four cell populations, in order along
the last axis, are (2,0), (2,1), (0,2), (1,2). All weights equal the
cell volume. At the four phases the exact charge density is (−2,−1,2,1)
and the exact electric field is (2,−4,−2,4)/π. Both translate by one
cell. Check every marker position against the drift with the first half
kick, each pre-scatter velocity against both half kicks and every closing
cell index. Also test the per-cell momentum and work in the moving frame.

Each cell schedules one self event. The two rows in a mixed cell start
with identical velocities. They receive no self kick and each collides
with the singleton. The singleton participates twice with its updated
velocity. Relative speeds start at 0.375, 0.625, 0.75 and 1.75. The
electric kick shifts the relative speed in mixed cells by ±6/(16π).
With the supplied logarithms and masses 1 and 2, all nonzero encounters
have variance `s = 1/(4|g|³)`. The speed floor 1/16 stays inactive.

Recover the intermediate singleton velocity from momentum balance for
each possible first partner. Use the order with the smaller relative
speed defect. Count both orders as admissible when the two defects
are each at most 16 storage spacings at velocity 16. Also count a
second speed within four spacings of the switch as ambiguous.
The analysis keeps all draws. The reported distribution bounds
include a penalty for every ambiguous order.

For the first angle cosine `c`, conservation and the equal initial
partner velocities give `|g₂/g₁|² = (5 + 4c)/9`. A first Gaussian draw
therefore produces a second isotropic draw if
`c < [9(4^(-1/3)/|g₁|)² − 5]/4`. Each probability follows from the
Gaussian half-angle tangent law. Compare the observed transition count
with the sum of those probabilities to within five standard deviations,
using the sum of the Bernoulli variances.

For measured cosine `c`, the conditional tail probability is
`erf(sqrt((1-c)/(2s(1+c))))` for `s ≤ 1` and `(1-c)/2` otherwise.
In nine groups, test these values, azimuth in turns and their sum and
difference modulo one against the uniform law. The groups separate the
two self channels, either ordering of the species on either visit, second
visits with or without a regime change, and first visits taken across the
threshold by the field. Require every Kolmogorov distance multiplied by
the square root of the sample count to stay below three. At least one
cross group must score five or higher for each deliberately altered law.
The alternatives freeze the second speed, omit the reuse divisor, replace
the inverse cube by an inverse speed, omit the isotropic branch or use
the initial speed before the electric kicks.

## Observations on CUDA.jl 6.4.1 and 6.6.0

The test of all one-interval count triples with 2–6 cells and 0–8
markers per population produced 13,240 distinct cases across the
grids and population sizes. Extending through four intervals and
adding other species gave 3,891,972 valid comparisons. The new
guard also rejected all 24 contradictions from placing an erroneous
visit count in the last or preceding interval, and the warmed
large-count guard call allocated zero host bytes.

The GPU runs used Julia 1.13.5, one Julia and one BLAS thread, an
RTX PRO 4000 Blackwell and seeds 70171–70174. Each passed 1,825 checks,
including the Cartesian collision tests, this experiment and the
separate four-step [moving-wave control](transport.jl). At each
grid and precision 8,192 double visits supplied the transition count.
The largest angular score includes the penalty
for ambiguous order. Each negative control is evaluated by its largest
cross-channel deviation after subtracting that penalty.

| D | Precision | Transitions | Prediction | Ambiguous | Largest score | Smallest negative score |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Float32 | 1,478 | 1,456.56 | 12 | 1.690 | 8.537 |
| 1 | Float64 | 1,478 | 1,456.52 | 0 | 1.460 | 9.164 |
| 2 | Float32 | 1,485 | 1,456.56 | 12 | 1.835 | 8.522 |
| 2 | Float64 | 1,485 | 1,456.52 | 0 | 1.542 | 9.147 |
| 3 | Float32 | 1,449 | 1,456.56 | 14 | 1.722 | 7.703 |
| 3 | Float64 | 1,449 | 1,456.52 | 0 | 1.306 | 8.443 |

The least observed incoming speed was 0.08529. The
predicted standard deviation of the number of switches was 18.90.
The largest raw discrepancy was 1.51 standard deviations. The
Float32 momentum and work errors per unit volume were at most
2.87 × 10⁻⁶ and 1.78 × 10⁻⁶. The Float64 bounds were 7.11 × 10⁻¹⁵
and 6.22 × 10⁻¹⁵. The measured charge was exact. The second seed
per geometry and precision returned 736 or 744 B on 6.4.1 and 740 or
752 B on 6.6.0 in 31 downloads with no upload. The smaller continuations compared full snapshots
before and after a further step on the archive and raw paths.

The separate translating charge-wave calculation had a maximum normalized
residual of 2.797 and the five wrong force schedules each missed by
95.54 or more standard errors. These experiments use fixed grids
and reuse the same seeds across precisions. They leave convergence
of the full space-time solution and other hardware untested.

## Reproduction and records

[Cyclic input](cyclic/before.jl) on the uncorrected implementation
at f12f0453 [loaded seven visits](cyclic/before.txt) where six were
required, overwrote a valid archive and continued in both precisions.
The [original count probes](cyclic/neg.txt) and the [corrected
run](cyclic/cyc144cpu.txt) isolate the change. Run cyclic/cpu.jl
and portable/reuse_counts.jl from the checkout root to repeat the
[comparison against enumerated histories](cyclic/cyc144counts.txt).
The two CPU drivers passed 356 checks.

Run cyclic/gpu2.jl in the corresponding CUDA test project outside
MPI on a physical NVIDIA device. [CUDA.jl 6.4.1](cyclic/reuse144641.txt)
and [6.6.0](cyclic/reuse1446.txt) gave identical numerical records in
all 12 angle and moving-wave rows. The correction and its new tests
were applied to 9a3f622f. Use `--startup-file=no --threads=1,0
--heap-size-hint=2G --check-bounds=yes -O1` and one BLAS thread.
The host count validator is shared with Metal. Physical Metal
qualification remains open.
