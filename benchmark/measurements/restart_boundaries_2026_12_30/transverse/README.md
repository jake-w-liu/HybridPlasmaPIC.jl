# Implicit EM motion transverse to the mesh

The zero-Newton-update limit constrains the solved current even with
nonzero transverse velocities. When the particles have no velocity in
the mesh directions, the charge map cannot move. The corrected spatial
current must vanish. The line Yee orbit test also covers unequal
subcycle counts and periodic motion.

The focused driver ran the corresponding testsets from
`test/models/implicit_em.jl` and `test/models/implicit_yee_em.jl`
on Julia 1.13.6 with one thread, bounds checking and `-O1`.
The [original implementation](r804base.txt) admitted damaged states
(95 passes, 17 failures and two errors). The [first revision](r804test.txt)
had 111 passes, two failures and one error. A nested test helper
reassigned the captured stepper, so the checks acted on a different
state. The corrected [focused run](r810final.txt) passed 128 assertions.

The [combined runs](r804physics.txt) passed 3,640 assertions with the
spectral change and the first version of the Yee checks. The
[revised Yee file](r806yee.txt) passed 1,013 assertions separately.
These are serial CPU results. For a combined rerun on a single revision
in the test environment use

```
julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes test/runtests.jl models/implicit_em.jl models/implicit_yee_em.jl
```
