# Source, controller and restart checks

These are development comparisons from isolated snapshots on Julia
1.13.6. The baseline for each comparison includes the added tests.
A failure tally includes downstream checks of refusal, rollback and
continuation. It is unsuitable as a count of distinct defects. Larger
logs retain failure excerpts and summaries, with local paths removed.
Passing runs include the whole test file summaries.

| Group | Earlier result | After changes | What was tested |
| --- | --- | --- | --- |
| [r780](r780base.txt) | 5,073 passed, 49 failed, 1 error | [5,123 passed](r780confirm.txt) | The prior continuous and NGP controller work, zero-iteration spectral sources and opposing Hall ion streams |
| [r786](r786base.txt) | 1,079 passed, 46 failed | [1,125 passed](r786confirm.txt) | Equal-sized species in a proposed interval and periodic Yee current in two and three dimensions |
| [r789](r789base.txt) | 3,462 passed, 9 failed, 2 errors | [3,490 passed](r789confirm.txt) | Population selection during publication, opening particle energy, cumulative work and spectral motion by direction |
| [r791](r791baseline.txt) | 12 passed, 18 failed | [865 passed](r791confirm.txt) | Equal shifts in both finite bath energies and the corresponding two registered annulus files |

## Interpretation

* r780 started at `88c96f23`. The Hall probe calls a helper introduced
  by the fix. That helper was absent on the earlier version. Public
  reader and continuation checks also failed. The integrated changes
  include `f5fdf7d7`, `93dd9e17` and the stationary case of
  `cb4ef10a`. A [four-rank run](r783rest.txt) passed 8,952 checks
  in aggregate with the stationary case.
* r786 started at `1efd3b74`. The plan must stay bound to the ordered
  populations through use, even when counts agree. On a periodic
  tensor mesh, the integrated Ampère equation limits the mean current
  and a stationary component cannot carry current. The corresponding
  changes are `c0e29772` and `8c3f83c4`.
* r789 builds on the earlier controller and source changes. Baseline
  errors include a later population mismatch and an inconsistent NGP
  published state. The corrected runs include additional motion
  checks. Changes `78b55ff8` and `8c878042` bound implied initial
  energy and evaluate the selected populations once. The directional
  checks in `cb4ef10a` combine information across ranks first, because a
  marker on one pencil can contribute on another. The [four-rank
  run](r789motion.txt) passed 8,972 checks in aggregate.
* r791 started at `31a26636` with the finite store test run separately.
  With no prescribed pressure, the change of the finite energy stores
  must account for all cumulative thermal work. The latest interval
  alone admits a common offset. Change `a483781b` checks the balance
  and allows external work from a prescribed face.

## Repeating the checks

The integrated commits contain the corresponding registered test cases.
Use a test project with one Julia thread, one BLAS thread, bounds checks
and Julia 1.13.6. The MPI runs used four MS-MPI processes on one host,
with one test sandbox per rank. Use the MPI project and the project's
MPI test launcher for the last file.

```
julia --startup-file=no --threads=1,0 --compiled-modules=existing --check-bounds=yes -O1 test/runtests.jl models/coupled_empic_restart.jl models/empic_ngp_restart.jl models/implicit_em.jl models/open_hall_hybrid.jl
julia --startup-file=no --threads=1,0 --compiled-modules=existing --check-bounds=yes -O1 test/runtests.jl models/empic_schedule_planning.jl models/implicit_yee_em.jl
julia --startup-file=no --threads=1,0 --compiled-modules=existing --check-bounds=yes -O1 test/runtests.jl models/toroidal_annulus_hybrid.jl models/toroidal_annulus_hybrid_restart.jl
```

The distributed test file is [pencil_implicit_empic.jl](../../../test/mpi/pencil_implicit_empic.jl).
The shared operating system and rank-local measurements do not establish
multi-node behavior.
