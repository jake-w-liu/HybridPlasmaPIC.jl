# Matching composition before scoring a refinement

At `b7234019`, custom time, width and mesh settings could change the
helium fraction while retaining the self-convergence label. In the
[reduced mesh experiment](before.txt) the base has 10% helium and
the mesh has 1%. Speed, downstream magnetic field and peak all
passed the self-comparison, even though the plasmas were different.
The normal campaigns already use matching compositions.

The campaign checks published labels, requires a base for refinements
and compares each refinement fraction with the base before loading any
reference. A [repeat](retest.txt) rejected both pressure laws before
the first read, with no artifact directory created. The two original
published loads still gave the recorded values within the reference
check. The [final 98 checks](guard123test.txt) on the patch over
`4b551fe1` also exercise missing published labels and both reduced
campaigns in each pressure mode.

To reproduce, use a fresh checkout of each revision with the scripts
here available by absolute path. Start from its root. Put the pinned
Preisser HDF5 files in `cache` and leave the `before` and `after`
paths unused. Run Julia 1.13.5 with one Julia and BLAS thread,
`--project=validation --startup-file=no --check-bounds=yes -O1`.
Run [before.jl](before.jl) at the earlier revision, [retest.jl](retest.jl)
with the corrected campaign, and `validation/test/preisser_shock.jl`
for the last set. The archived diagnostic scripts resolve includes
from the checkout root. Formatting and include locations differ from
the private runs. Only the public validation tests are needed for the
98-check repeat.
