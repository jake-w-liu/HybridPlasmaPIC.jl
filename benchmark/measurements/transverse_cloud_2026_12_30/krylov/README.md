# Adaptive composite restart across the conjugate gradient change

The historical solver and the package solver use the same schema
but different status text. A first regrid on a grounded 2 × 2 mesh
made both a zero-source file and a charged file unreadable. The
[writer](r838write.txt) passed 14 checks, then the [original reader](r838read.txt)
raised two errors and failed five follow-up checks. The [revised
reader](r843krylov.txt) passed 14 with those same two files.

For Krylov 0.10 the exact-zero exit precedes the initial tolerance
test. Also, a successful last iteration at the cap carries the
iteration-limit text. The reader reconstructs the scaled initial
right hand side and the Jacobi product for these decisions. It retains
the historical text through resave. The numerical replay still
requires exact agreement and duplicate receipts must have the same
status. An isolated report does not identify its writer. Either
writer's valid text for its arithmetic can occur there.

## Two fresh processes

Use Julia 1.13.6 on Windows, one Julia and BLAS thread and
`--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`.
Run [grounded.jl](grounded.jl) with `write <fresh-directory>` at
`fc8c71e8` with Krylov 0.10.14. Run `read <same-directory>` on the
current code. Repeat with [roundtrip.jl](roundtrip.jl) in another
fresh directory. These are test projects with each package revision
developed separately. The writer environment alone needs Krylov.

The [extended writer](r848write.txt) passed 140 assertions. The
[first reader](r848read.txt) and [reader checking duplicate reports](r851read.txt)
passed 472 each. These cover raw and archive files, corruptions,
resaves and two further steps. The seven examples span schemas
1, 14, 15, 19 and 22 with empty, charged, last-iteration,
below-tolerance, dielectric, repeated and programmed histories.
The seven related suites passed [2,023](r843adapt.txt) and
[2,035](r851adapt.txt) checks respectively. The earlier
[matched moving-pair comparison](r846compat.txt) remained exact.

Run `python -B independent_cg.py` for a [separate calculation](r853cg.txt)
of projected basis integrals and floating-point CG steps. For the
charged regrid its constrained matrix has diagonal 17/6 and 8/3
and both off-diagonals −2/3. The right hand side is (23/576, 121/144).
The two iterations reproduce a maximum residual of
13/324259173170675712. The Float32 calculation also shows how a
nonzero represented charge can have a vanishing initial inner product.
These runs do not establish cross-platform bitwise identity.

## Active solution at the checkpoint boundary

The one-free-vertex [control](active.jl) has K = 8/3, right hand
side 1/4 and a unit scaled Jacobi operator. It converges in one
iteration. Changing the count to two fits the iteration cap and
can leave every field diagnostic intact. Both the ordinary and the
historical last-iteration status were accepted. The earlier reader
[failed four of nine checks](r855prior.txt). Replaying the active
solution [passed all nine](r855after.txt). A transported state also
needs this check after advancing beyond the last regrid. For a
zero right hand side, checking every component against positive
zero and the count against zero suffices.

The [first](r855read.txt) and [signed-zero](r859read.txt) readers
each passed 472 checks on the same seven historical files. Two
intermediate runs ([first](r855adapt.txt), [second](r859adapt.txt))
hit a parse error in the new test because its composition operator
had been replaced by a question mark. Restoring that character
gave [263/263](r860focus.txt) for adaptation and
[2,048/2,048](r860adapt.txt) across all seven suites.

### Cost of a cold solve

Run [cost.jl](cost.jl) with arguments `8 7` and the Julia options
above. This periodic example has 160 leaves, 151 free vertices and
52 iterations. These medians over seven warm operations compare
the [prior reader](r856prior.txt) with [active replay](r856after.txt).

| Operation | Prior ms | Replay ms | Additional allocated bytes |
| --- | ---: | ---: | ---: |
| Snapshot | 35.541 | 39.608 | 768,607 |
| Raw save | 78.079 | 56.326 | 768,463 |
| Raw load | 33.136 | 55.129 | 769,743 |

The isolated extra solve took 4.104 ms and allocated 768,287 bytes.
The change adds about 3.2–3.4% to the allocated bytes for these
operations. File timings varied in both directions. The stepper
uses its previous solve schedule.

### Dependence on the arithmetic

Run `python -B blas_variance.py` and `python -B blas_iterations.py`.
These model dot products in both orders and fused or separate
multiply-adds. The [first experiment](r864blas_variance.txt)
found three solutions meeting the residual test. The
[second](r864blas_iterations.txt) found that a right hand side
of (0, 9/64) with relative tolerance 3.5e−17 can take two or three
iterations. These are simulated reduction choices. Physical
cross-platform migration remains unverified. Exact checkpoint
replay requires matching arithmetic.
