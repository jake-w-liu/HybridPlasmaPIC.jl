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
