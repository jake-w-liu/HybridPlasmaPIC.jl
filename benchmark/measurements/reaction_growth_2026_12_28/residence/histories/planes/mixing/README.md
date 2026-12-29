# Cold gas cannot concentrate under periodic mixing alone

Two periodic translations can preserve every earlier regional budget
yet leave an impossible local inventory. For one common drift the exact
remap is a convex combination of shifts. No cell can acquire a new
maximum or minimum in a line, plane or box connected by that drift.

[Uniform gas](uniform.jl) and [two different lines](regions.jl)
demonstrate the difference. At step three a replacement opening moves
weight between cells and replays the last translation. The second line
in the 2D case makes the global extrema uninformative. In the first
line the original inventories range from 7/8 to 9/8. The replacement
contains zero and two. The fourth draw at seed 17 is approximately
0.3626, between the two reaction probabilities 0.2592 and 0.4512.

* The [earlier reader](r561before.txt) loaded and republished the
  edited histories. Both readers then produced a spurious pair and
  advanced the next identity from three to five. The unchanged run
  had no birth. This happened in 16 combinations of dimensionality,
  precision, cold inventory or cold moment bath, and file format.
* The [revised reader](r561after.txt) rejected all 16 without changing
  the destination. Loading the original file and advancing still
  reproduced the accepted state exactly. Six [longer histories](trajectories.jl)
  each passed a 384-step run, restore from both formats and 13 more
  variable steps. The [registered selection](r561tests.txt) passed
  7,370 assertions.

Each downward rounding of a 128-bit inventory loses at most 2⁻¹²⁷
of the amount being rounded. The difference of two such remainders
is bounded by the region's total times that factor per moving axis.
Identical cold cells cancel that difference. The moment projection
can aggregate remainders from the entire domain, so its allowance
uses global mass once per previous step. A uniform initial moment
field also has a known first projection. This test does not recover
the earlier intervals or certify all rearrangements within the range.

Run from the checkout root using Julia 1.13.5, one thread, the test
environment, `--startup-file=no --compiled-modules=existing -O1 --check-bounds=yes`.
Pass the absolute [driver](run.jl) path, a new shared scratch directory
and `before` with the 62005c89 archive plus the stationary-axis budgets
of c4ccdbaa. Repeat against the af11883b source with this correction,
the same directory and `fixed`. Run `test/runtests.jl particles/collisions particles/ionization_bounds integrators/ionizing_ integrators/collisional_electrostatic models/paired_empic`.
[verify.py](verify.py) checks the draws and produces the [summary](summary.txt).
