# Reconstructing earlier impact energy and work

A unit electron strikes a stationary atom of mass 5 at unit
relative speed. With binding energy 1/8 there must be
5/12 − 1/8 = 7/24 left for the two Jacobi modes. A depleted
step then moves this event into the cumulative history. The
earlier reader allowed 7/48 for the same impact. Separate
edits reached the lab momentum, the target work and each
rounding term while preserving the earlier aggregate tests.

The [model guide](../../../../../../docs/IONIZING_ELECTROSTATIC.md)
derives the joint velocity constraints and the three separate
rounding bounds. The mean relative energy can lie in a gap in
a table. If the relative velocity has zero variance, the area
at that energy must itself be positive. A cold event without
finite-mass recoil must also have a possible initial energy.
These are necessary conditions on earlier batches. Individual
draws outside the latest batch are unavailable in the file.

## Results

* [Before](r545before.txt), all 52 edited raw files loaded.
  [After](r545after.txt), all 52 were refused. The 9,502 checks
  include four more earlier-history discrepancies tested through
  both validators, independently generated velocities, small and
  large magnitudes, table support and exact continuation.
* The [Julia 1.13.5 selection](r542tests.txt) passed 7,350 checks.
  The [Julia 1.13.6 review](julia136.txt) passed 7,081 checks in a
  narrower selection, 9,450 additional checks and 83 fresh-process
  or single-batch checks. The first private harness used a module
  without an include function and stopped after 44 checks. Both
  complete 1.13.5 runs use standard Julia modules.
* [Case 49](r546full.txt) passed 64 checks. The table matched
  the [earlier values](../../case49/49_reaction_statistics.csv)
  exactly. The [independent reference](crosscheck.txt) agreed to
  6.96 × 10⁻¹⁴. An initial private checkout lacked the shared
  validation include. The reported run used the full dependencies.
* [The 18 models](r542after.txt) matched every saved state, diagnostic
  and following step of the [earlier run](../prior/r532before.txt),
  including raw and archive continuation. The two migration drivers
  passed 57,890 assertions across [two](r544r2.txt), [four](r544r4.txt)
  and [eight ranks](r544r8.txt) on one machine.
* [The JET selection](r544jet.txt) exited successfully. Its
  package pass reported no external diagnostics and completed in
  under a second. This run alone gives little evidence about full
  analysis coverage.

## Cost and reproduction

[Paired restores](paired.jl) alternate order over 35 pairs after
two warm pairs, with nine calls per measurement. The median
paired ratio was 1.125 at 128 markers and 1.032 at 2,048 markers.
Allocated bytes increased by 14,688 and 14,752 per restore.
The comparison renames the earlier validator and outer restore
within the same process. The inner replay and records are shared.

Run [run.jl](run.jl) by absolute path from each checkout root
with `before DIRECTORY` at `62005c89` and `after DIRECTORY` with
this change. Point `REACTION_PRIOR` to the earlier checkout for
the second invocation. Use a fresh directory for the continuation
files, Julia 1.13.5, one Julia, BLAS and FFTW thread and
`--startup-file=no --threads=1,0 --compiled-modules=existing
-O1 --check-bounds=yes`. The independent 1.13.6 review used the
same affected code with other changes to unrelated solvers.
The [residence instructions](../../README.md#reproduction)
cover the registered cases, MPI migration and Case 49. Use the
[earlier files](../prior/README.md) as INPUT in the full replay.
