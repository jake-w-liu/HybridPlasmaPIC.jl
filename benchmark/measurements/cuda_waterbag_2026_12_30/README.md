# Warm relativistic waterbag on one NVIDIA device

The [test design](DESIGN.md) fixes the physics, the diagonal
Fourier mode, the error limits and the refinement ranges. The
continuum calculation follows both edges of the distribution.
An independent discrete calculation evolves one copy of each
distinct particle phase on a plane. The [derivation](DERIVATION.md)
gives the initial and boundary data, linear limit, crossing
bound, discrete sine kernel and noise statistic.

## Convergence

Julia 1.13.5 ran the physical solver at `71fcbbbb` with scalar
indexing disabled, one Julia thread and one BLAS thread outside MPI.
Both [CUDA.jl 6.4.1](r672warm641.txt) and [6.6.0](r672warm6.txt)
passed 688 checks in 36 runs on an RTX PRO 4000 Blackwell. All
orders of the complex fundamental at t = 1 were strictly between
1.7 and 2.2. The ranges below include every consecutive pair
in one, two and three dimensions. The two releases gave the same
ranges.

| Storage | Time order | Mesh order | Largest normalized mode error against discrete calculation | Largest projected Gauss error |
| --- | ---: | ---: | ---: | ---: |
| Float32 | 2.00043–2.01202 | 1.90929–2.00208 | 6.411e−7 | 3.536e−7 |
| Float64 | 2.00185–2.01308 | 1.90931–2.00220 | 6.245e−15 | 1.667e−16 |

The time comparison uses 4, 8 and 16 steps at 8 cells per side.
The mesh comparison uses 8, 16 and 32 cells per side at 32 steps,
with 12 Gauss velocities per cell and a cubic cloud. The largest
run had 393,216 markers. [Independent CPU controls](cpu.txt)
passed 102 checks including the zero-amplitude limit, phase and
time refinement and separate marker quadrature. The largest
change between continuum calculations was 5.75e−14 in the electric
field coefficient. The 64-cell control was a reduced CPU calculation.

Each physical run compares every orbit, the full grid, the
mass shell, transverse motion, charge, momentum and signed energy
change. The largest observed energy change per volume was
6.34e−6. Its largest discrepancy from the discrete calculation
was 1.045e−7 for Float32 and 5.33e−15 for Float64. D1 also
checks raw and archive restore into empty populations, exact
continuation, alias protection and rollback. The original cold
CIC and TSC cases have separate gates.

## Measurement correction

[Two initial D3 checks](r671warm641.txt) failed on CUDA.jl 6.4.1.
The projected Gauss residual was 2.598e−14 and 2.657e−13 against
1.4211e−14. The [original Fourier measurement](observe_original.jl)
also failed [two of 108 constructed host cases](large.txt) with
no CUDA kernels involved. The [revised measurement](observe.jl)
retains roundoff in the real and imaginary sums. It passed
[108 of 108](large2.txt) at the same limit. The [small layout
check](layout.txt) covers the eight-cell load. Both physical
versions ran the full experiment with that correction. The
production solver and reference equations were unchanged.

## Sampling and allocations

The stochastic experiment fixes the D1 grid and duration and
draws 4, 16 or 64 independent uniform proper speeds per cell.
The two blocks of 64 paired seeds produced 384 trajectories
per release. The final standard deviation scaled with count as
K⁻ᵖ. The estimates of p were 0.49497 and 0.53282, with paired
jackknife standard errors of 0.02751 and 0.03239. Both physical
runs passed all 12 checks against the independent plane solution
and Gauss bound ([6.4.1](r675noise641.txt), [6.6.0](r675noise6.txt)).
The [CPU comparison](noise.txt) also checks the analytic initial
derivative. These exponents describe velocity sampling at a fixed
grid and step count.

Every measured step after three warmups allocated zero device
bytes according to CUDA.@timed. The largest signed charge buffer
held 23,592,960 bytes. Host allocations reached 44,096 bytes per
measured step. The individual times include synchronization on a
shared workstation and do not establish throughput or scaling.

## Reproduction

Use one Julia and one BLAS thread. Run from the checkout with a
project bound to that checkout and set `STUDY` to this directory.
Use separate processes for each CUDA version. For the earlier
measurement, copy the study to an empty working directory and use
`observe_original.jl` as `observe.jl` in that copy. The original
failure is expected only for the uncorrected measurement.

```sh
julia --startup-file=no --threads=1,0 "$STUDY/waterbag.jl"
julia --startup-file=no --threads=1,0 "$STUDY/layout.jl"
julia --startup-file=no --threads=1,0 "$STUDY/largelayout.jl"
julia --startup-file=no --threads=1,0 "$STUDY/noise.jl"
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" --heap-size-hint=1550M -O1 --check-bounds=yes "$STUDY/device.jl"
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$PROJECT" --heap-size-hint=1550M -O1 --check-bounds=yes "$STUDY/device_noise.jl"
python -B "$STUDY/verify.py"
```

[Recomputed results](results.txt) use the saved error sequences,
device measurements and noise summaries.
