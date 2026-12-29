# Implicit CUDA synchronization costs

The original [oscillator driver](../../../../../cuda_implicit_em_2026_12_28/cost.jl)
sets a limit of one 3,600-byte work record and at most 4 + iterations
status records of 72 bytes, plus eight bytes of other traffic.
The [earlier run](r487old6.txt) on CUDA.jl 6.6.0 failed the limit on
all three binary64 grids. Two iterations needed eight status reads.
Additional divergence checks can require another transform and status
read on both the opening and the proposal.

The opening now keeps the particle validation flag through bounded
charge deposition and the field check. The endpoint force residual
decides on device whether to compute the five signed work sums.
The work kernels precede the independent Maxwell check on the same
stream. Failed work remains visible in that check. Only after the
checks pass does the host receive the work sums.

## Observed copies per accepted step

CUPTI recorded the same counts on 9³, 17³ and 33³ cells, each with
four particles per cell. Each step took two trials. Each row includes
one eight-byte upload and one 3,600-byte download. The last column
excludes device-local copies.

| CUDA.jl and solver | Storage | 72-byte downloads | Kernels | Bytes across host boundary |
| --- | --- | ---: | ---: | ---: |
| 6.6.0 earlier | Float32 | 6 | 94 | 4,040 |
| 6.6.0 earlier | Float64 | 8 | 118 | 4,184 |
| 6.4.1 and 6.6.0 revised | Float32 | 4 | 93 | 3,896 |
| 6.4.1 and 6.6.0 revised | Float64 | 6 | 117 | 4,040 |

Both [6.4.1](r490trace641.txt) and [6.6.0](r490trace6.txt) passed
90 checks, including the analytic particle and electric-field phase
after four and twenty steps. The logs include all 15 synchronized
warm samples per case. Median GPU allocation was zero throughout.
Wall times on this shared machine varied in both directions. These
data establish the reduction in transfers for this trajectory.

The [publication tests](../../../../../../../test/device/cuda_implicit_em_publication.jl)
exercise invalid positions, weights, velocities and compensated
offsets, then test the work path with a staged overflow on rejected
and converged trials. The focused [6.4.1](r490publish641.txt) and
[6.6.0](r490publish6.txt) runs passed 144 assertions. The registered
spectral selection passed 3,803 including these assertions on
[6.4.1](r490all641.txt) and [6.6.0](r490all6.txt).

Reproduce with Julia 1.13.5 on the physical RTX PRO 4000 outside MPI,
one BLAS thread and `--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`.
Use the driver above and `test/runtests.jl device/cuda_implicit_em`
in the respective CUDA projects. The earlier trace uses the CUDA
spectral path before the line shifts in `3195b2bb`. The revised
runs include both the line shifts and the synchronization change.
