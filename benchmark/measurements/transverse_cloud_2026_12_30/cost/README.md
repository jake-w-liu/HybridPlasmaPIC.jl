# Cost of an exact adaptive trace

A corner of a multiaffine cell has only one nonzero basis value.
Validation can read the existing constraint row for that vertex.
A hanging point in the coarse neighbor still needs interpolation.
Each internal or periodic face also has identical lower and upper
normal coordinates. Inspect each distinct tangential corner once.
To order leaves, compare their lower indices on the finest logical
lattice. Each physical axis is the corresponding integer times a
positive scale common to all leaves.

## Matched timings

The [driver](../cost.jl) initializes the moving pair on the east
mesh at base size 8, advances one interval, moves refinement south,
advances again and requests diagnostics. It compares each checkpoint
and diagnostic with the original trial. The same reference crosses
all processes. Each of the three runs passed 40 assertions.

| Operation | Prior MB | Corner reuse MB | Reuse and order MB | Reduction | Prior ms | Reuse and order ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Build | 58.658 | 27.819 | 24.592 | 58.08% | 51.75 | 28.82 |
| Regrid | 171.505 | 78.988 | 68.974 | 59.78% | 145.69 | 89.44 |
| Step | 167.556 | 75.039 | 65.358 | 60.99% | 173.60 | 83.31 |
| Diagnostics | 75.675 | 44.834 | 41.607 | 45.02% | 81.18 | 43.54 |

These are medians of nine warm trials after trial zero. MB means
cumulative allocated bytes divided by one million. The [prior](r803prior.txt)
and [corner reuse](r803trace.txt) runs precede the new physical
receipt checks. The [logical order](r821order.txt) run includes those
checks. The combined change in allocation includes their cost.
Timing on a shared machine varies. Each process had to remain within
the existing 4 GiB resident limit.

Use a project developed at each revision with Julia 1.13.6 on Windows,
one Julia thread and one BLAS thread. From the checkout root run
`julia --startup-file=no --compiled-modules=existing --threads=1,0 -O1 --check-bounds=yes benchmark/measurements/transverse_cloud_2026_12_30/cost.jl write <fresh-directory>`
on the original source. Use the same driver with `check` on subsequent
sources and the same directory. The corner-reuse test source was based
on `caa41540` and the ordering run included the changes through
`ef19ecb5` in the adaptive model.

## Controls

* [Hierarchy](r802mesh.txt), [cloud](r802cloud.txt) and
  [adaptive](r802adaptive.txt) runs passed 1,493, 139 and 290
  assertions. The [ordered run](r821adapt.txt) passed 1,658.
* Run `python -B` on [proof.py](proof.py) and [order.py](order.py).
  The [exact Q1 checks](r845proof.txt) include periodic and ordinary
  traces. The [ordering checks](r845order.txt) compare the logical key
  to rational coordinates at depths through 60 in 2D and 3D.
* From the repository root run [independent.py](independent.py)
  with Python, NumPy and SciPy. A second reconstruction checked
  [20 runs, 240 observations and 13,208 field entries](r845independent.txt)
  from the [moving-pair study](../README.md).

## Retaining the previous mesh dimensions

After a regrid, live checks can use the previous, validated box,
boundary types, refinement addresses and two counts. These are
immutable values. The old mesh, interpolation rows and operator can
be released. An incoming checkpoint is evaluated independently of
any such values in the destination. Logical cells suffice for
expanding and collapsing material data on a known tree.

A first same-clock regrid after a physical step must also agree with
the tree of the retained state. Moving a split to a different corner
keeps both counts unchanged. The [first public probe](r833prior.txt)
had eight failed assertions on this edit. [All 17](r833after.txt)
passed after binding the first remesh to the retained state. A
second same-clock regrid can still have a different parent.

With the same [driver](../cost.jl), the initial [metadata run](r822cost.txt)
agreed with the original trial in all ten repetitions. Relative to
corner reuse and logical ordering, warm median allocations fell
from 68.974 to 50.238 MB on regrid, 65.358 to 27.884 MB on the
following step and 41.607 to 22.872 MB in diagnostics. Build used
24.592 MB again, while its median time rose from 28.82 to 40.99 ms.
The [initial two suites](r822adapt.txt) and [five profile suites](r822profiles.txt)
passed 465 and 1,495 assertions. The [two suites after the retained
tree check](r833adapt.txt) passed 471.

## Endpoint velocity after a remesh or physical step

With a stored drift, the saved half velocity, closing potential and
prescribed second half of the field interval determine the spatial
velocity. On a zero-field pair moving together, changing the sign of
one final velocity preserves kinetic energy, charge and the entire
drift. The next x position then becomes 16/64 instead of 18/64.
Restore now repeats the final electric kick for each represented drift
in current, retained and pre-transition states. It does not add a
gather to ordinary stepping. A historical state without a drift has
no half velocity to use. A 2D path likewise carries no third component.

Run [kick.jl](kick.jl) or the [preceding topology probe](retained.jl)
on its own with the Julia options above. The sign probe found
[four failures](r835prior.txt) across both precisions. The revised
reader passed [all 14 checks](r835after.txt) and the
[seven related suites](r835adapt.txt) passed 1,971.

## Receipts after coarsening

A cold solve with exactly zero charge takes zero iterations. A level
limit must cover the incoming leaves even when the proposal removes
them. The absolute gauge residual is bounded by the maximum residual
of the gauged solve. The absolute sum over grounded free rows cannot
exceed their count times their maximum. The [coarsening test](receipts.jl)
changes one record at a time. The prior code had
[six failures](r839prior.txt). The revised code passed
[nine checks](r839after.txt) and the [seven suites](r839adapt.txt)
passed 1,976.

With the tree, kick and coarsening checks all present, the original
[cost comparison](r846shape.txt) still passed 40 assertions. Warm
median allocations were 24.592 MB on build, 50.611 MB on regrid,
28.257 MB on step and 22.870 MB in diagnostics.
