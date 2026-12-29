# Ampère residual of the published periodic Yee field

On four periodic unit cells put three triangular clouds at 1.5 with
half-width 1/4, charges (+1, −1, +1), weights (W, 2W, W), unit masses
and velocities ±(3/4, 3/8, 0) along the line, with the same sign for
both moving clouds. All fields start at zero. Set h to one spacing
at 1 and first advance h/2. All three stored positions are unchanged.
At the next step of length h only the first position moves by one
spacing. The current cancels but the nodal charge changes by ±Wh
on two adjacent nodes. Gauss conditioning adds a field of magnitude
3Wh/4, with energy 3(Wh)²/8.

[Exact quadrature and inversion](yee_oracle.py) give [24 controls](yee_controls.tsv).
All meet the raw equation, Gauss and continuity criteria. Eight
[exceed the tolerance](yee_oracle.txt) for the published field.
At W = 1/h the accepted raw defect was zero while the physical
defect reached 0.75 and the energy gain was 0.375. The signed work
budget still closed. At W = 64 the physical defect is 48h, within
the 64h absolute tolerance. The solver now accepts this step and
reports the larger defect. Larger weights trigger rollback in the
test and a subsequent half step succeeds.

A second [exact control](history_control.py) changes only the
transverse current after a zero-update solve. A resting pair of
opposite mobile charges has zero fields, so neither continuity nor
a work bound detects the edit. It requires an electric defect of
1/4 against a stored zero. [All 16 edits](history_control.txt) fail
the necessary condition. A nonzero current balanced by curl remains
admissible.

## Reproduction

Run `julia --startup-file=no --project test/runtests.jl models/implicit_yee_em`
in an instantiated test environment. The [original](r752old.txt)
at `2d567c74` with both new test sets failed 24 assertions on
published endpoints and five on current history.
[Both edits](r752new.txt), committed as `fbf5ebd2` and `ac5f96dd`,
passed 1,842 assertions including the plate tests.

From each checkout root run [yee_repro.jl](yee_repro.jl) with
`before` for the reference and `after` with the edits. The script
also checks the vacuum Maxwell preconditioner, default relative
tolerance, both directions and precisions, and two substeps as an
independent control. The [480 reference checks](r755old.txt)
measure the earlier acceptance. The [448 candidate checks](r755new.txt)
require rejection and rollback for the large-defect cases.
Both used Julia 1.13.6 with bounds checks. Run both Python scripts
with the standard library to regenerate the independent results.

A zero-update history constrains the raw current because the initial
unknowns equal the opening fields. Full retrospective checking of
older single-orbit files still lacks the opening fields. These serial
experiments do not establish MPI or device equivalence.
