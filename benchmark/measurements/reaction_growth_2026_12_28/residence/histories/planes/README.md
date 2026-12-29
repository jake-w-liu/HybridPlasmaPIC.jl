# Transport along a line cannot move stock to another row

A periodic cold-cell remap uses a common velocity. Every coordinate
with zero velocity stays fixed during every overlap. A whole-domain
balance previously accepted a pair of edited opening arrays after
three intervals. The two arrays agreed with the final translation but
put stock on the wrong row. On the next step a stationary electron
then ionized a target that it could never meet.

The reader now groups the inventory by the stationary coordinates.
In each group the pre-translation stock plus all earlier debits and
exhaust must equal the initial stock plus earlier feed. Every term is
rational. The same group bounds the supply available for earlier exhaust.
All moving axes give one domain balance. With no moving axis each cell
has its own budget. This constraint alone cannot reconstruct arbitrary
unrecorded earlier translations inside a moving region.

## Results

The [witness](witness.jl) uses two or three dimensions, Float32 or
Float64, and both raw and archive loaders. All eight edited histories
previously restored and produced a spurious pair, advancing the next ID
to 5 instead of 3. The revised reader refused all eight before changing
the destination. The next step then reproduced the complete unmodified
state. [Independent totals](stress.jl) checked six unequal intervals,
positive and negative velocities, line, plane and full-volume transport,
cell-dependent feed and exhaust, births and exact restore. All 750
checks passed.

| Julia | Before | Revised | Registered tests |
| --- | --- | --- | --- |
| 1.13.5 | [28 witness checks and 750 controls](r550before.txt) | [44 witness checks and 750 controls](r550after.txt) | [7,354](r550tests.txt) |
| 1.13.6 | [20 review checks](before136.txt) | [36 review checks and 750 controls](after136.txt) | [1,402](after136.txt) |

The review on 1.13.6 used a separate tree and a narrower set of
assertions. The parent run also verifies pristine restore before each
edit. The 1.13.5 medians below are from 21 warm validations of a 256 × 2
mesh per case. Elapsed times moved in both directions on a shared host.
The [reducer](verify.py) checks the challenge matrix and recomputes
the [medians](summary.txt).

| Feed and exhaust | Before ms | Revised ms | Before allocated bytes | Revised allocated bytes |
| --- | ---: | ---: | ---: | ---: |
| No | 3.7023 | 3.4794 | 3,502,586 | 3,501,385 |
| Yes | 5.7882 | 5.9449 | 4,812,156 | 4,749,933 |

## Reproduction

Use the ionizing sources at `197ff083` for `before` and the revision
in this directory for `after`. Isolated projects can differ in unrelated
models. Develop each package root in a Julia test project including FFTW
and the test dependencies. Run the [driver](run.jl) by absolute path from
each tree. Set `OPENBLAS_NUM_THREADS=1` and replace `MODE` with
`before` or `after`.

```text
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project=PROJECT -O1 --check-bounds=yes --heap-size-hint=2500M DRIVER MODE
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project=PROJECT -O1 --check-bounds=yes --heap-size-hint=2500M test/runtests.jl particles/collisions particles/ionization_bounds integrators/ionizing_ integrators/collisional_electrostatic models/paired_empic
python -B verify.py
```

For the narrower registered selection use
`integrators/ionizing_es_cell_stock integrators/ionizing_es_maxwellian_target`.
