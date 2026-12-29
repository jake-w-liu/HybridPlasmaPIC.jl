# Original CUDA population owners and native writer replay

On a successful step the solver publishes its accepted arrays into the
objects supplied by the caller. Replacing a population object with a
different one sharing all its arrays could leave the original object a
step behind. The original ordered tuple now survives vector edits for
implicit ES, implicit Yee, spectral implicit EM and PEC. ES additionally
checks working arrays for count, extent, context and overlap. For
example, an aliased candidate impulse could clear the accepted field
before the nonlinear solve failed.

At a checkpoint boundary both file writers now repeat the implicit ES
interval and the conductive PEC layer transition on the GPU. A change
of sign of one electric sample can preserve its squared energy. Native
replay distinguishes those states. Single-step periodic batch files now
also replay the Maxwell update. A subnormal difference can fail the
device curl despite rounding to zero after multiplication on the host.
A neutral PCS marker must have a supported closing coordinate even
when it supplies no charge. This policy also applies at initialization.

## Physical regression checks

All selections ran outside MPI on a single NVIDIA RTX PRO 4000 Blackwell,
with Julia 1.13.5, bounds checks and scalar indexing disabled. Files
under [device](../../../../test/device) include raw and archive rollback,
accepted continuation and recovery after failed operations.

| Selection | Checks per runtime | CUDA.jl 6.4.1 | CUDA.jl 6.6.0 |
|---|---:|---|---|
| Owners, implicit ES origin and explicit Yee | 1,409 | [log](r477owner641.txt) | [log](r477owner6.txt) |
| PEC | 1,392 | [log](r477pec641.txt) | [log](r477pec6.txt) |
| Implicit Yee, spectral EM, Float32 and initial fields | 8,116 | [log](r477other641.txt) | [log](r477other6.txt) |

Use the [earlier project setup](../initial/README.md) with
`test/runtests.jl` and each of these filter lists.

```text
device/cuda_resident_owners.jl device/cuda_implicit_electrostatic_origin.jl device/cuda_yee_owner.jl device/cuda_yee_em.jl
device/cuda_pec_
device/cuda_implicit_yee_em.jl device/cuda_implicit_em.jl device/cuda_yee_float32 device/cuda_yee_origin.jl
```

## Cost of checking the interval on write

[The driver](cost.jl) uses two markers per cell on periodic domains,
or prescribed current with conductive layers on both PEC faces. After
warmup it checks exact snapshots after writing and after each restore.
All 288 checks passed in each run. [The 6.6.0 medians](results.txt)
compare the [earlier CUDA code](r480before6.txt) at `0ff28325` with
[the owner and replay changes](r480after6.txt).
[6.4.1](r480after641.txt) also ran the revised code.

At 64 cells, ES raw save grew from 13.08 to 22.19 ms and archive save
from 15.47 to 23.45 ms. At 1,024 cells they grew from 14.83 to 20.97
and 18.08 to 25.87 ms. Recomputing the ES trajectory adds the same
temporary device allocation as one step, 880 and 17,264 bytes.
The two small-grid time ratios, 1.697 and 1.516, exceed 1.5.
The layer writer reused resident candidate storage but added about
466 kB of host allocation at each size. [The paired reduction study](bins/README.md)
measures the exact energy and work reconstruction separately.

Use one BLAS and Julia thread, `--startup-file=no --threads=1,0
--compiled-modules=existing -O1 --check-bounds=yes --heap-size-hint=1G`.
Run cost.jl by absolute path from the tested root, then use
[reduce.py](reduce.py) with Python 3 for the medians. Each revision
ran in its own process with 11 warm samples per operation on a shared
machine. The step timing differences cannot establish a speedup.
