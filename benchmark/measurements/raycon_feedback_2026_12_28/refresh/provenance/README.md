# Capturing the archive's source revision

After confirming that the directory has no Git metadata all the way
to its physical root, the writer can return the existing `unknown`
value without spawning Git. An explicit Git directory, checkout,
worktree, bare repository or error inspecting a parent still goes
through Git. Neither result is cached.

The [plan](plan.md) specifies 24 warm observations per source and
an 80% target for the plain distribution. Run [profile.jl](profile.jl)
from each source root at Julia 1.13.5 with one Julia, GC and OpenBLAS
thread, `--startup-file=no -O1 --check-bounds=yes`. Supply the output
of `git rev-parse HEAD` as its single argument for the checkout.
The two snapshots used the source at `2858d3e9` plus the then pending
changes to ionization replay, affine root dispatch and Raycon split
times. Only the new snapshot changed metadata. The checkout controls
used local clones with that HEAD. The timing concerns the metadata
call and excludes archive serialization.

| Source | Previous median | New median | Previous bytes | New bytes |
| --- | ---: | ---: | ---: | ---: |
| Plain distribution | [60.187 ms](r347before.txt) | [1.625 ms](r347after.txt) | 14,192 | 30,784 |
| Git checkout | [67.261 ms](r347gitold.txt) | [68.478 ms](r347gitnew.txt) | 14,512 | 15,488 |

The 97.3% drop in the plain distribution exceeds the timing target
at the cost of 16,592 extra Julia bytes. The checkout still launches
Git. Its median was 1.8% higher. The [52 metadata checks](r347meta.txt)
include a source that acquires a checkout during the process.
Use [report.py](report.py) to reproduce [all four profiles](report.txt).
The longer receiver studies separately test the cost per archive.
