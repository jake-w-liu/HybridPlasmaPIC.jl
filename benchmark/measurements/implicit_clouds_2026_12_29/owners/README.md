# Implicit EM population identity

A second ParticleSet can refer to every original particle array while
being a different object. Replacing an entry of the exposed owners
vector and then passing that same vector defeated a comparison with
itself. When the model published new arrays, the substitute moved to
1/8 while the original stayed at zero. The constructor now retains an
immutable tuple of the objects supplied at construction. Each call
checks the argument and current vector against this independent tuple.

[owners.jl](owners.jl) compares step, diagnostics, raw restore and
archive restore for the spectral and Yee models. Each operation has
a control that keeps the original object. The [earlier version](r690old.txt)
accepted all eight substitutions. The [revised version](r690new.txt)
refused all eight. Both accepted all eight controls. The two runs
used 80 assertions each, including movement, time and step number.

| CPU execution | Checks |
| --- | ---: |
| [Serial implicit EM and Yee](r690serial.txt) | 4,760 |
| [2 ranks](r689r2.txt) | 4,980 |
| [4 ranks](r689r4.txt) | 8,842 |
| [8 ranks](r689r8.txt) | 16,566 |

Distributed counts sum the checks performed by each CPU rank in
`test/mpi/pencil_implicit_empic.jl`. The new asymmetric test changes
a single rank's population and checks collective failure, unchanged
checkpoint and state, cleanup, and successful subsequent restore.
All ranks ran on one Windows machine with MS-MPI. No device or
multi-node results are implied.

## Reproduction

The baseline used the relevant sources at `71fcbbbb`. The revised
runs used `82f41824` plus the population changes. The three affected
production files were otherwise identical. Use Julia 1.13.6 with
one Julia and OpenBLAS thread per process, `--startup-file=no -O1
--check-bounds=yes` and a project resolving the respective checkout.

From the checkout root run this directory's `owners.jl` with
`before` or `after`, followed by `test/runtests.jl models/implicit_em
models/implicit_yee_em`. For each rank count run the registered
pencil test under MPI with PencilFFTs and PencilArrays loaded,
one FFTW thread per rank, and the test support module included.
The per-rank logs retain the count and peak process bytes and omit
the local checkout prefix.
