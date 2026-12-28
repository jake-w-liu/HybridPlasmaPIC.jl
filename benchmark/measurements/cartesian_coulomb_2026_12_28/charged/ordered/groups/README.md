# Cyclic visits and ordered scattering

For a common cell the visit count equals the larger population. With
both self channels enabled, those rows are a union of ordinary pairs
and triplets, or a singleton paired with another singleton. A smaller
side with only one row also consumes a singleton. Counting these
resources excludes four historical visits for the tested three-plus-three
case with one triplet, one ordinary pair and one singleton.

Run [history.jl](history.jl) from the package root at this revision
with Julia 1.13.5. It enumerates zero through eight markers on each
side, two to four cells and up to three previous intervals. The
[host sweep](history.txt) admitted all 78,953 two-species combinations
and 291,390 with a third population. Among 20,728 impossible visit
totals over one or two prior intervals, the isolated count bounds
admitted 10,583 before and 8,479 after. These are necessary conditions.
Complete occupancy reconstruction is still open.

Run [public.jl](public.jl) outside MPI with CUDA.jl [6.4.1](cy154641.txt)
and [6.6.0](cy1546.txt) on the RTX PRO 4000, using
`--startup-file=no --threads=1,0 -O1 --check-bounds=yes --heap-size-hint=2G`.
The new count guard and tests over `54a91ea8` passed 1,409 assertions
per version. The public tests include failed restore, publication,
advance and preservation of the previous archive.

In a separate 6.4.1 test, run [angle.jl](angle.jl) and [reload.jl](reload.jl)
in that order from fresh Julia processes, with the scripts and
angle_setup.jl in one writable folder. Cooling 4,096 pairs by a
factor of two before collision moves both cases into the isotropic
regime. The reverse order predicts a mean cosine of at least 0.407.
The [measured means](angle.txt) were −0.01204 for unequal masses
and −0.01441 for self collisions, with second moments 0.33619 and
0.34172. The [second process](reload.txt) passed all 12 continuation
checks on raw files and archives including empty destination arrays.
