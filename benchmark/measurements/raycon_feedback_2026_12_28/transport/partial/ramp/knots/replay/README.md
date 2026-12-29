# Conversion endpoints, split wall clocks and ion work

The [earlier run](r483ray0.txt) accepted a transmitted child reduced
to its launch sample with status absorbed when the optional tube power
was omitted. The annulus received 0.27229308 instead of 0.28734871
in one C-Mod example. The [revised run](r483ray1.txt) rejected the
truncation and preserved the intact partially logged and unlogged paths.
The conversion or launch must precede the stopping sample.

For a material boundary, let one tick be the smallest positive value of
the grid precision. Events one, three and four ticks ahead led to
proposals of one, three and four ticks. Splitting either odd duration
failed before the first kick. The revised limiter returned two, two and
four ticks in both Float32 and Float64. A one-tick launch still supplied
exactly one tick of work. The reader rejected an odd total exposure
and preserved the feasible even alternative.

The [ion controls](ionprobe.jl) change the earlier momentum or stored
kinetic work, compensating the latter in the RK energy defect. A
represented velocity is an integer number of ticks. For each component
that integer and its square have equal parity. Factoring out the common
mass and the greatest common divisor of the positive weights yields a
necessary condition on earlier total momentum and work. All six
contradictions failed the new check and the original values replayed.
This cannot reconstruct all earlier velocities.

[The combined selection](r481ray.txt) passed 4,436 assertions on Julia
1.13.6. [Six alternating pairs](r483branch.txt) of 1,024 conversion
validations each yielded [median time ratios](results.txt) between
0.920 and 1.046 with unchanged allocated bytes. These are local
conversion costs. Refinement of smooth forcing between material wall
kicks remains separate.

## Reproduction

Use one Julia and BLAS thread and the package test dependencies with
`--startup-file=no --threads=1,0 --compiled-modules=existing -O1
--check-bounds=yes`. From both roots run [rayprobe.jl](rayprobe.jl)
by absolute path with Julia 1.13.5. From the revised root run
[branchperf.jl](branchperf.jl) with RAYCON_OLD set to a checkout of
the prior annulus sources at `53536e68`. Use [reduce.py](reduce.py)
with Python 3. The initial sample for each implementation is warmup.

The registered command is `test/runtests.jl raycon/
electrons/annulus_rf_heating models/toroidal_annulus_ion_rf
models/toroidal_annulus_hybrid models/toroidal_annulus_walls`.
The checkout also included the receiver changes. Paths in the logs
have been normalized.
