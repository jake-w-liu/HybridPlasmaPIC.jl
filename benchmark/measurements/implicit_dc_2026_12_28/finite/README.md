# A finite-mass stream at a CIC node

Three equal-volume planes start with velocities (1, 1, −1), weights
(32, 1, 32) and mass 131,072. A fixed negative species cancels the
opening charge. The time interval is six and the spacing is one.
An unaccelerated marker completes two periodic turns. The finite-mass
solution differs from that ballistic estimate.

Let u + d be the mean velocity and w the weights. For −1/6 < d < 0
the mean and final positions lie 3|d| and 6|d| to the left of a node.
The [independent three-plane calculation](reference.jl) uses the cyclic
difference of 6wd for endpoint charge and the mean of w(u + d) for
uniform current. It solves the longitudinal field from Gauss's law,
gathers the half field with the displaced shape and iterates in BigFloat.
The three electric components along the propagation axis are approximately
−1.998198, −1.998204 and −1.994687.

## Verification

A forward difference on the two sides of a CIC node samples different
slopes. The [basis trace](trace-0.txt) shows a relative linear defect
of 1.46343 for the assembled update. Applying the vacuum inverse to
the Maxwell rows at fixed velocity and reevaluating the entire action
reduced this to 0.000230. The solver spends one remaining linear
iteration on this correction only when the original verification fails.
It retains the original limit of 0.5, line search and all physical gates.

| Implementation | Before | After | Largest final electric residual in machine epsilons |
| --- | ---: | ---: | ---: |
| [Serial](compare-0.txt) | [9/18](prior-0.txt) | 18/18 | 82 |
| [Two MPI ranks](mpifix-0.txt) | [9/18](priormpi-0.txt) | 18/18 | 115.5 |

The primary matrix covers two precisions, three axes and all three cyclic
shifts. The unchanged limit is 128. All 27 previously successful rows in
the [serial two-weight sweep](priorserial-0.txt) retained [identical
reported quantities](repaired-0.txt). In the wider matrices, all 20
earlier serial and 24 earlier two-rank successes retained their printed
numerical results and iteration counts. Allocation and wall time were
excluded from that comparison.

With no forward-difference shrink, the first Float64 case still refused
linear budgets of one and four. It passed at five and above in the tested
range. Float32 weights 128 and 256 still failed linear verification.
The two-rank Float64 weight 256 case failed line search. These rows are
recorded as failures in the matrices. A failed solve cannot publish an
endpoint. [Serial restart and rollback](fm151check.txt) passed eight
checks. The [model suites](fm151after.txt) passed 839 and 107. The
[distributed restart tests](fm151mpafter.txt) and the full pencil suite
passed with [1,335](mpi2.txt), [2,467](mpi4.txt) and [4,731](mpi8.txt)
rank-local assertions in the latter on two, four and eight ranks.

## Reproduction

Copy the Julia scripts to one writable directory. Run from each package
root with MPI, PencilFFTs, PencilArrays and FFTW available, Julia 1.13.5,
one BLAS thread and `--startup-file=no --threads=1,0 -O1
--heap-size-hint=1G --check-bounds=yes`. Use the [plane
correction](../planes/README.md) over `0c1ac249` for the prior code and
add the nonlinear refinement for the second pass. The historical
initial and trace files predate the plane correction.

| Prior arguments | Revised arguments | Processes |
| --- | --- | ---: |
| serial.jl priorserial | serial.jl repaired | 1 |
| comparison.jl prior | comparison.jl compare, also run by serial.jl repaired | 1 |
| comparison.jl priormpi | mpi-suite.jl mpifix | 2 via mpiexec |

Run restart.jl separately. The full MPI test is mpi/pencil_implicit_empic.
Reported logs replace local paths and use a txt suffix.
