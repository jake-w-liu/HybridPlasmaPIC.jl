# Ion RF release times and marker availability

A marker belongs to one site in a kick. Releasing heat at a site
requires two positive-weight markers. Four markers can therefore
release heat at most at two sites on that step. A release at three
sites with identical partial exposure cannot use pairs from a later
step if that exposure identifies a unique boundary.

[The file probe](markers.jl) redistributes the same pending energy
over three sectors, retaining nonnegative balances and zero latest
work. It covers one and two earlier intervals, both wall policies,
raw records and archives. The [previous reader](r528before.txt) loaded
eight altered records. [The revised reader](r528after.txt) refused all
eight and restored all eight genuine files. Each rejection preserved
the opening destination's pending heat.

For a prescribed source the reader counts releases by exposure.
A zero-gain plateau or depletion can make a time ambiguous.
For a live source, sectors below their ring maximum must have
released heat. If the total dose is larger than the sum implied by
the maxima, all sectors of at least one ring must have released.
These tests give necessary bounds. They cannot reconstruct every
marker trajectory or local dose from the retained history.

## Independent controls

- [Counting reachable states](occupancy.py) checks [319,225 cases](occupancy.txt)
  on two rings with three sectors each.
- [Enumerating scheduled histories](temporal.py) covers [29,966 cases](temporal.txt)
  with up to four intervals, zero-gain segments and finite pair counts.
- [Material clocks](splitclocks.jl) retained [5,600 exact and rounded cases](r528clocks.txt)
  under both precisions. At a wall the two represented half steps
  require even tick counts. Even endpoints alone cannot guarantee
  a valid duration after rounding.
- Julia [1.13.5](r515suite.txt) passed 2,888 checks. The [1.13.6
  combined run](r520annulus.txt) included three checks of a separate
  reference-unit correction and passed 2,891.

Run each Python file with Python 3. Use one Julia and BLAS thread,
`--startup-file=no --threads=1,0 --compiled-modules=existing
-O1 --check-bounds=yes` and the test dependencies. From each checkout
use absolute paths for the two Julia controls. Run markers.jl with
`before` and `after` on the annulus sources at `135d27f9` and this
change respectively. Run splitclocks.jl after the change. The test
selectors are `models/toroidal_annulus raycon/annulus_feedback`.
