# Collision storage and the order of source splitting

## Keeping the accepted state through a failed step

The one-dimensional Faraday law fixes Bₓ. At `5ca0f4ed`, backing the
opening collision velocities with Bₓ changed it from one to values
between 0.056 and 0.068 in one step. A Runge–Kutta stage could also
overwrite Bₓ. Overlapping a collision array with a wave number or
Fourier mode damaged differentiation. Overlapping a velocity backup
could shorten it and make retry impossible. The [first probes](baseline.txt)
and [neighboring cases](before.txt) construct the overlaps deliberately.

With 501 markers per species, the [RNG test](rng-before.txt)
found that a phase or gather buffer sharing the rollback cache could
alter all 432 remaining cached MersenneTwister draws after a late
failure. The validator now checks the fields, phase, collisional
workspaces, Fourier metadata and both RNG caches before writing.

The [corrected runs](final.txt) repeated six continuations, covering raw
and archive restore under three synchronized policies. After a rejected
transport interval the retry reproduced the uninterrupted parent.
The same log retains an error in the first regression test invocation.
The test passed the wrong argument list to `step!`. After correcting
that call, [all 1,593 checks](tests.txt) passed.

| Markers per species | μs per step before | μs after | Median bytes, both |
|---:|---:|---:|---:|
| 4 | 53.325 | 58.163 | 44,460 |
| 256 | 440.138 | 450.113 | 44,795 |
| 4,096 | 6,458.821 | 6,529.229 | 44,902 |

These are warmed batches of 24 alternating steps on one shared CPU.
The largest median time ratio was 1.091. To reproduce, use
[baseline.jl](baseline.jl), [neighbors.jl](neighbors.jl) and
[rng.jl](rng.jl) on each revision. Run [lifecycle.jl](lifecycle.jl)
with `write` on the parent and `read` on the revised project, in
separate processes using the same writable study directory.

## Which moments converge at second order?

Two species of unit mass and opposite unit charge occupy one periodic
cell. Each species has N markers and density n. The initial velocities
are ±2⁻¹³ along y. Fields start at zero. Use the integer endpoint
EMPIC split, CIC and the exact-mean angle law. Only cross scattering
is active. With log Λ = π/n and a speed floor of one the collision
rate stays constant. Divide velocities and fields by the initial
relative drift.

Let D be the difference of mean velocities. The field map evolves
D′ = 2E and E′ = −nD. The source map gives D′ = −D in expectation.
The maps do not commute because changing D changes the current.
Define four tensors

```text
T = mean(v₊ v₊ᵀ + v₋ v₋ᵀ)
M = D Dᵀ
C = (D Eᵀ + E Dᵀ)/2
K = E Eᵀ.
```

Total momentum is zero. A fresh uniform matching therefore gives
G = T + M/2 as the expected relative-velocity tensor. The field terms
are T′ = 2C, M′ = 4C, C′ = 2K − nM and K′ = −2nC. For a collision
interval τ, write t = tanh(τ/2), c = exp(−τ), q = c(1−2t)/(1+2t).
Integrating cos θ = 2Uᵗ−1 over uniform U gives mean cosine c and mean
second Legendre polynomial q. The two particles conserve their relative
speed. Independent draws across N pairs leave a variance term when
the pair differences are averaged. With A(X) = Xᵧᵧ − tr(X)/3, one
conditional source update gives

```text
tr(T) → tr(T)
tr(M) → c² tr(M) + (1−c²) tr(G)/N
A(T)  → A(T) + (q−1) A(G)/2
A(M)  → c² A(M) + (q−c²) A(G)/N
C     → c C
K     → K.
```

The [Julia reference](moment-oracle.jl) differentiates at zero, adds
the field terms and exponentiates the resulting generator. It compares
this continuous solution with the conditional maps on either side of
the integer endpoint field update. For one pair T = M/2. For a fresh
matching the second derivatives of A(T) differ by (1−1/N)/2 at the
initial state. Two half intervals give a local error (1−1/N)h²/8 to
leading order. This term persists when the field solver is refined.

For times one through four the reference gives the following slopes
from h = 1/64 to 1/128. Alternating intervals are 3h/2 and h/2.

| N | Steps | Mean Eᵧ | Mean E·E | Mean A(T) |
|---:|---|---:|---:|---:|
| 1 | Equal | 2.0001 | 2.0001 | 1.9999 |
| 1 | Alternating | 2.0044 | 2.0004 | 1.9957 |
| 1,024 | Equal | 2.0001 | 1.9722 | 1.0039 |
| 1,024 | Alternating | 2.0044 | 1.9905 | 0.9969 |

At finite N the field second moment also has a smaller first-order
term. The [decimal calculation](check.txt) gives E·E slopes 1.0007
and 1.0009 at h = 2⁻²¹ to 2⁻²² for N = 1,024. Only the moment
equations were evaluated at those very short intervals.

## Measured weak errors

The [original plan](moments-contract.md) uses 256 independent Xoshiro
seeds per setting, with h = 1/2, 1/4 and 1/8 for N = 1,024. A separate
N = 128 run uses alternating intervals at h = 1/4. Omitting either
scatter or freezing one partner changes a primary observable by at
least 0.149, above the 0.001 detection threshold.

Only two of the six [coarse fits](measure.txt) passed both the original
order bands and the limit of 0.1 on the standard error. The table uses
the 1/2 to 1/4 pair and jackknife standard errors.

| Steps | Mean Eᵧ | Mean E·E | Mean A(T) |
|---|---:|---:|---:|
| Equal | 2.144 ± 0.071 | 2.100 ± 0.065 | 1.384 ± 0.215 |
| Alternating | 2.490 ± 0.031 | 2.782 ± 0.031 | 2.129 ± 0.313 |

The discrete equations predict slopes of 2.552 and 2.785 for the two
alternating field quantities on this coarse pair. The held-out
lower-count estimate of the squared anisotropy error was nonpositive,
so it gives no slope.

The [separate early-time study](anisotropy-contract.md) used n = 1/16,
N = 8,192, time 1/2 and mean intervals 1/4 and 1/8. With 256 new
seeds per setting the [measured anisotropy orders](write2.txt) were
1.057 ± 0.072 for equal intervals and 1.117 ± 0.050 for alternating
intervals. The reference predicts 1.042 and 1.121. These results leave
the four coarse failures and the spatial-wave results in Case 48 intact.

## Reproduction

Use a writable copy of this directory with Julia 1.13.5, FFTW 1.10.0,
MPI.jl 0.20.29, SpectralOperators 0.1.10 and one Julia, BLAS and FFTW
thread. The particle runs used `5ca0f4ed` and a 1200M heap hint.
Run [moments.jl](moments.jl) and [slow/anisotropy.jl](slow/anisotropy.jl)
in separate processes with `--startup-file=no --threads=1,0 --gcthreads=1`.
They write [the first table](moments.csv) and [the early-time
table](slow/anisotropy.csv). The logs also contain the adjacent
storage tests performed in those processes.

Run `python check.py` to check both tables independently. The Python
calculation uses a closed-form field map, conservation of T−M/2
under common forces, a Taylor expansion for the continuous generator
and matrix powers with 46 decimal digits. It reproduced [all 160
means](check.txt) within 2.602 standard errors of the discrete reference,
including the two held-out velocity quantities. The six-standard-error
limit concerns agreement at a fixed interval. The order tests above
compare with the continuous model.

## Fixed-density refinement and independent histories

The [follow-up plan](refinement.md) keeps 1,024 markers per sign,
density one and observation times 1, 2, 3 and 4. It fits h = 1/4
to 1/8. This separates the coarse-step error from the uncertainty
of the previous samples without using any earlier seed again.
All 80 component means met the six-standard-error bound in each
ensemble. The table reports order ± jackknife standard error.
The field band is 1.7–2.3 and the anisotropy band 0.65–1.35.
Each standard error must be at most 0.1.

| Seeds per setting | Intervals | Eᵧ | E·E | A(T) | Order tests passed |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 | Equal | 2.067 ± 0.071 | 2.142 ± 0.069 | 1.346 ± 0.174 | 2/3 |
| 4,096 | Alternating | 2.132 ± 0.036 | 2.243 ± 0.034 | 1.453 ± 0.164 | 2/3 |
| 65,536 | Equal | 2.014 ± 0.017 | 2.007 ± 0.016 | 1.301 ± 0.043 | 3/3 |
| 65,536 | Alternating | 2.154 ± 0.009 | 2.230 ± 0.009 | 1.265 ± 0.038 | 3/3 |

Both [4,096-seed anisotropy fits](refine84.txt) failed the precision
requirement, with the alternating estimate also outside the band.
At 65,536 seeds the independent discrete predictions 1.316 and
1.294 for A(T) lie within one standard error of the estimates.
[All ten checks](large84.txt) passed across 262,144 trajectories
in 74m47.9s. The largest discrepancy from an individual predicted
mean was 3.283 standard errors. These finer-step results leave the
four original coarse failures and two intermediate failures intact.
They do not imply second order for every moment or at every fixed
particle count.

Each history owns the stepper and RNG. Thirty-two identical initial
seeds returned bitwise identical observations on one and four Julia
threads. In three interleaved pairs the median went from 2.320 to
0.714 seconds (3.25× throughput), with 665.87 and 658.83 MB
allocated. This comparison measures independent histories on the
shared workstation. A single trajectory was serial in both runs.

### Repeating the refinement

The solver and extension sources match `99473bec`. Use Julia 1.13.5
with one BLAS and FFTW thread. In separate processes run refine.jl
and large.jl with `--startup-file=no --threads=4,0`, giving each a
new CSV path. The first run is expected to report two failures.
Feed each output into `python ensembles.py 4096 PATH` or
`python ensembles.py 65536 PATH`. This checks every seed index,
setting and observation before reducing the data into 256-seed
blocks. The raw table hashes and Python results are recorded for
[4,096](ensemble4096.txt) and [65,536](ensemble65536.txt).
The full 65,536-seed input is 133,961,941 bytes.

Without the PATH argument the same commands check the archived
[small](blocks-4096.csv) and [large](blocks-65536.csv) summaries.
Each block retains sums, squared deviations and sums of delete-one
log errors and their squares. The latter are calculated from the
dot product of one history with the sum of all other histories.
Both summary-only runs repeated the individual decisions and all
reported digits. The 4,096 analysis returns status one as required.
