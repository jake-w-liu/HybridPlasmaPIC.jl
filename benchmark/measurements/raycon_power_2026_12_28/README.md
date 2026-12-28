# Ray power and annulus release histories

The source in the [initial damping probe](a0.txt) was `2a56e9cc`.
In the C-Mod case at span 10⁻¹⁶, log launch power zero gave absorbed
fraction 2.903810109657 × 10⁻¹⁶. Initial logs −32 and 16 gave zero.
The loss rounded away while updating the absolute log. For finite
nonunit launches the solver now evolves the relative log and species
fractions, then applies the launch scale. Reported absolute log values
can still coincide. The [repeat](p2.txt) recovered the small fraction
at all four sampled scales. Previous absolute-log, phase and dielectric
policies remain available to replay historical receipts.

[Moving half of a sector balance](p0.txt) left total pending energy
and the per-site supply checks unchanged. It changed the next ideal
work from 3/32768 to 1/16384. At that point each sector could only
retain the entire previous delivery or none. The [first correction](p1.txt)
checks for realizable release counts. It passed 1,454 assertions.
The check bounds histories without reconstructing every past kick.

After both changes the focused tests passed 1,490 assertions. The
[previous writer](history0.txt) passed 12 checks and [new readers](p2.txt)
passed 30 on six combined live electron and ion configurations. The
two maps, single, multiple and joint receivers and both storage
precisions appear in this sample. The saved states matched across
the revision, and raw and archive readers agreed after the next step.

[Independent mixed receiver control](mixed.jl) uses deuterium and
helium, log launch −32, resolved maps and 2, 4, 8 and 16 steps to
1/256. Its 188 checks passed, including per-receiver launch and
pending energy. With the predeclared 0.7–1.3 bounds, the dose orders
were 0.931 and 1.006. Full velocity orders were 1.004 and 0.785.
The mesh and ray tolerance stayed fixed.

For reproduction, use Julia 1.13.5 with one Julia, GC and BLAS thread,
bounds checking and a 1 GiB heap hint. Run from each checkout with a
project referring to that checkout. With this evidence directory
available as D and two sibling checkouts, create an empty sibling old
directory first. In the old source run `julia --startup-file=no
--check-bounds=yes "$D/historical.jl" write ../old`. Run pending.jl
and ampl.jl separately there. In the new checkout run all.jl with
the same switches. This reads ../old. For the intermediate run
use the focused selectors at the top of all.jl on `010dbf0c`.
The scratch paths in the logs are abbreviated.

## Integration and historical continuation

An export of `d6979877` with both fixes from `010dbf0c` and `d0a4ffca`
passed the [4,013 package assertions](rr94tests.txt) selected with
`-O1 --check-bounds=yes test/runtests.jl raycon/ models/toroidal_annulus electrons/annulus_rf_heating diagnostics/ray_tracing`.
[JET](rr94jet.txt) found no package reports and 86 external reports.
The [847 coupled checks](rr94coupled.txt) from `benchmark/raycon_coupled.jl`
measured orders 1.8432 for mesh, 2.0001 for composite midpoint loading, 0.9298
for dose and 0.9975 for velocity.

Use the [twelve earlier histories](../raycon_replay_2026_12_28/README.md)
with `benchmark/raycon_history.jl`. The [electron reader](rr94eread.txt)
used `read eb3 ea1 eb1 eb2 ea2 ea3`. The [ion reader](rr94iread.txt)
used `ion-read ib3 ia1 ib1 ib2 ia2 ia3`. Each compared four raw
boundaries across six runs. For each leading history the raw file and
archive at step 96 both reproduced step 128 through the package's
history comparison and closed the accounting balance exactly. Both
readers passed all 26 assertions. This test does not exercise launches
with the lost attenuation above.
