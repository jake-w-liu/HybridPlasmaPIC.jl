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
