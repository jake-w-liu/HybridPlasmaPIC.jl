# Scattering and thermal relaxation in either order

The classical Cartesian electrostatic solver requires an explicit order
when given both velocity sources. Both maps act after the second electric
kick. They share the cell location, time and accepted step index. They
have distinct random-number families. An active map records its own
opening velocities even when its result is only an intermediate value.

| First map | Second map | Ordinary schema | Signed-bin schema |
| --- | --- | ---: | ---: |
| Bath | Coulomb | 10 | 11 |
| Coulomb | Bath | 12 | 13 |

These measurements used Julia 1.13.5 on an RTX PRO 4000 Blackwell
with driver 596.36, outside MPI. The [test driver](suite.jl) passed
3,396 checks on [CUDA.jl 6.4.1](bc190641.txt) and
[6.6.0](bc1906.txt). They include adjacent single-source and
one-dimensional solver tests. The [independent calculations](independent.jl)
passed 5,925 additional checks [on 6.4.1](in196641.txt) and
[on 6.6.0](in1966.txt). They compute Philox draws, rotations and
thermal updates separately. A pair crosses a periodic seam into a
shared cell. The two orders straddle the variance switch under both
prescribed and physical rates. A five-population case also checks
active, inactive and empty populations, unequal weights, cyclic reuse,
exact transfer accounting and 76 distinct nonempty buffer addresses.
A late failure keeps the previous openings and permits checkpoint replay.

The [history generator](legal.jl) produced [200,000 legal histories](in196legal.txt).
A [small occupancy enumeration](occupancy.jl) checked
[1,319,590 combinations](in196occupancy.txt) against reachable counts.
These are separate CPU checks on the acceptance logic.

## Cooling and angular relaxation

[The GPU study](cooling.jl) starts 8,192 cells with pairs moving at
±1/2 along the third axis. Zero charge removes the electric force.
With zero bath temperature, unit drag and unit collision coefficient,
the relative speed is exp(−t). It remains above the floor and each
pair stays in its cell. For a step of size h the variance parameter
is h exp(3t), evaluated at the start of the step for scattering first
and at the end for the bath first.

For a standard normal Z and that variance v, the cosine of the
scattering angle is (1 − v Z²)/(1 + v Z²). Uniform azimuth makes
the expected Legendre moments multiply over steps. Half-normal
quadrature with 8,192 and 16,384 intervals gives the first, second
and fourth moments independently of the particle draws. The fourth
moment enters the standard error of the second. At time 1/4 the
small-step limit of moment ℓ is exp(−ℓ(ℓ+1) expm1(3/4)/3).

| First map | Steps | First moment from quadrature | Second moment from quadrature |
| --- | ---: | ---: | ---: |
| Coulomb | 4 | 0.552923 | 0.185650 |
| Bath | 4 | 0.496541 | 0.138658 |
| Coulomb | 32 | 0.487087 | 0.118309 |
| Bath | 32 | 0.479031 | 0.112655 |
| Continuous limit | | 0.474893 | 0.107099 |

The GPU samples used four seeds, 4, 8, 16 and 32 steps, both orders,
both precisions and one to three dimensions. The largest absolute
differences from the finite-step predictions were 2.297 and 1.912
standard errors. For temperature 1/8 the elastic maps preserve the
sum of squared speeds between baths. The noncentral chi-square law
gives a mean squared speed of 0.2991836675 after eight steps. The
largest discrepancy was 0.164 standard errors. The fixed five-standard-
error check passed for all comparisons. The controls reuse seeds across
layouts and software versions. [6.4.1](co191641.txt) and [6.6.0](co1916.txt)
each passed 2,028 checks.

## Restart and transfer volume

[Separate processes](cross.jl) wrote three phases for each order,
dimension and precision with signed bins, charged species, unequal
weights and cyclic reuse. Each reader started with empty populations.
For raw checkpoints and archives it compared the restored state, a
zero step and the next positive step exactly. Each process records
its own CUDA and cuFFT versions. The check verifies both version
pairs explicitly. Each direction exercised 72 restores.

| Writer | Reader | Writer checks | Reader checks |
| --- | --- | ---: | ---: |
| [6.4.1](cr193write641.txt) | [6.6.0](cr193read641.txt) | 252 | 468 |
| [6.6.0](cr193write6.txt) | [6.4.1](cr193read6.txt) | 252 | 468 |

[Copy-only CUPTI traces](transfer.jl) measured 36 device-to-host
copies, no upload and the same copy volumes for both orders at each
matched size. The grid had 256 cells. The marker count grew from
1,792 to 32,512. The aggregate downloaded bytes remained constant.
Device-internal traffic still grows with the population.

| CUDA.jl | Float32 bytes | Float64 bytes | Scattering first, 32,512 markers, ms | Median host bytes per step |
| --- | ---: | ---: | ---: | ---: |
| [6.4.1](tr194641.txt) | 872 | 880 | 3.74–6.46 | 274,472–292,576 |
| [6.6.0](tr1946.txt) | 876 | 888 | 3.22–4.21 | 51,904–62,424 |

Ranges cover medians of 16 synchronized steps per precision and
dimension. Timings on a shared workstation do not establish which
order is faster. These traces exclude diagnostics and checkpoint I/O.

## Reproduction

From the repository root, set `d` to this directory, `OPENBLAS_NUM_THREADS=1`
and use a pinned CUDA environment pointing to this checkout. Run each
script in a new Julia process. Use fresh paths for the two state folders.

    jl() { julia --startup-file=no --threads=1,0 -O1 --heap-size-hint=2G --check-bounds=yes --project="$project" "$@"; }
    jl "$d/suite.jl"
    jl "$d/independent.jl"
    jl "$d/cooling.jl"
    jl "$d/transfer.jl"
    jl "$d/legal.jl"
    jl "$d/occupancy.jl"
    jl "$d/cross.jl" write "$new_folder"

Switch to the other CUDA project and run
`jl "$d/cross.jl" read "$new_folder"`. Repeat in the opposite direction.
The recorded cross-version runs used a 1 GB heap hint.
