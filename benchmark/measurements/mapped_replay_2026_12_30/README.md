# Mapped clocks, free flight and wall accuracy

[Seven registered files](r727before.txt) on `41eb7eb0` with the additional
cases gave 38 failed assertions and two errors. The two errors arose
when a finite free flight produced an invalid ion phase. With the four
corrections below [all 3,584 assertions passed](r727after.txt).
The [four-rank MS-MPI test](r738solid.txt) also passed 123 assertions
on every rank against the serial solid electrostatic solver.
The comparison used Julia 1.13.6 on Windows with one Julia thread and
one BLAS thread. The fixtures check both precisions where indicated.

## Restart and arithmetic

- In a solid electrostatic record, a single positive representable tick
  before the final interval cannot contain two strictly advancing steps.
  Check the available count even if the final addition absorbs that tick.
- The sheared hybrid, annular hybrid and three solid torus models now
  bind the accepted clock during publication. Editing public time or its
  matching report before a step or a save cannot rewrite that phase.
  This protects against edits to public fields. Deliberate mutation of
  private state is outside the check.
- Electron RF work follows the exact sum of delivered intervals. With
  an unknown opening, intersect the possible time range with the
  representable openings that can reach the saved time in one step.
  Check ties and exact small sums. A material step must also admit
  equal halves. The [clock control](clocks.py) kept 84,430 ordinary
  and 29,356 material cases and rejected the eight IEEE alterations.
  [Four-bit enumeration](clocks.txt) still finds 2,964 ordinary and
  308 material false admissions among impossible nearby exposures.
  The check remains necessary and insufficient to recover a whole
  unrecorded sequence.
- For the contained toroidal orbit, each speed, intermediate position
  and kinetic energy is finite. Adding the six weighted velocities
  before dividing can overflow. Preserve the original result when
  finite and recover nonfinite components with the exact affine helper.
  [Independent arithmetic](range.py) gives a [displacement of two](range.txt)
  for each precision. The Julia tests also cover both signs, the wall,
  raw and archive restore and another step.

## Independent wall and deposition checks

[The study plan](study_contract.md) fixed a held-out geometry with
major radius 2.63, minor radius 0.91 and phase 0.437. An independent
[meridional operator](axis.py) reproduced the 24 earlier PEC errors
to within 2.44 × 10⁻⁶ in relative L2. The [new results](qualification.txt)
give finest orders 2.023 globally and 1.957 at the wall for current.
Axial induction gave 1.491 globally and 0.990 at the wall, where the
last three shells contained 99.54% of the squared error. This remains
a spatial limitation. The three manufactured deposition problems
test constant density and the work identity. Removing each geometric
correction gives a visible error. These are independent operator checks
and do not establish long-time coupled convergence.

## Reproduction

Run the [spatial study](qualification.py) from the repository root with
Python 3.12 and NumPy, using one BLAS thread. The commands below use
a Julia project resolving the checkout with test dependencies.

```
python -B benchmark/measurements/mapped_replay_2026_12_30/range.py
python -B benchmark/measurements/mapped_replay_2026_12_30/clocks.py
python -B benchmark/measurements/mapped_replay_2026_12_30/qualification.py
julia --startup-file=no --threads=1,0 --project --compiled-modules=existing -O1 --check-bounds=yes test/runtests.jl electrons/annulus_rf_heating.jl models/sheared_hybrid.jl models/toroidal_annulus_hybrid_restart.jl models/toroidal_hybrid_pic.jl models/toroidal_solid_electrostatic_restart.jl models/toroidal_solid_hall.jl models/toroidal_solid_hybrid_pic.jl
```

To repeat the before run, overlay only those seven test files from this
change on `41eb7eb0`. The after tree also contains the matching model
and checkpoint changes. The intervening RF work check in `e6ceb1b0`
was absent from both frozen trees.
