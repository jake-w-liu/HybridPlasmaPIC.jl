# Charge across a persistent restart

On the workstation at `8af03a0d`, a schema-3 reader accepted a marker
displacement that the live persistent schedule refused. The saved charge,
current, work, clocks and segment residuals all belonged to the unedited
run. Reconstructing the committed state from these inconsistent values
let charge jump between the last retained segment and the next one.

## Four-cell check

Use a periodic line of length 4 with four cells, `c=1`, stationary
electrons and fixed singly charged ions of mass 4. Put a unit marker
of each sign at each cell midpoint, use `species_dt=[1/4,0]`,
`event_budget=16` and advance by 1/16. Both populations give the same
number density. Zero fields and velocities stay zero. No kick is due
during the next 1/16.

In the saved file, move the first ion from 0.5 to 1.5. For CIC the
change of deposited charge density must be `[-0.5,0,0.5,0]`. This
first harmonic is resolved. The next step started with exactly that
change from the preceding endpoint, yet the electric field, current
and reported residual stayed zero. The jump fell outside the interval
on which continuity was measured. The [32 observations](endpoint-stalecharge.txt)
also move a mobile electron and cover both owners, both precisions
and NGP, CIC, TSC and PCS.

The [before](endpoint-seed.txt) and [after](endpoint-seednow.txt) records
use the same CIC pair. Each test edits one of the following values.

- Move the first mobile or fixed marker by one cell, either at initialization
  or after a macro step.
- At initialization add one to the first element of `rho_n`, the longitudinal
  current, or the raw longitudinal current where present.

Each record was written with both `serialize` and `save_run` with a fresh
checksum. The destination had already advanced to 1/8. Old readers admitted
52 of 52 inconsistent states. The new readers refused all 52 and preserved
the destination clock. The [permanent tests](../../../test/models/empic_species.jl)
also compare every stored value before and after a refused displacement
in both formats. The [bounds run](endpoint-verify.txt) passed 9,326 checks.

```sh
julia +1.13.5 --startup-file=no --threads=1 --project=. -O0 --check-bounds=yes test/runtests.jl models/empic_species models/empic_schedule_planning models/empic_restart models/full_pic integrators/collisional_empic models/paired_empic models/radiating_empic models/coupled_empic models/empic_ngp_restart
```

## Historical readers and cost

The [driver](endpoint.jl) uses three existing writer directories from
the [schedule study](README.md), in order `ca9a25ae`, `953278e9` and
`b4f92edc`'s candidate. Each reader continued all 42 profiles in both
formats, comparing decoded state, diagnostics and the entire next state.
The timed loads used the same files from the first writer. In each
profile and format there were three warmups and 21 measured loads into
fresh destinations. Model construction and the subsequent value check
were outside the timed operation. Every load reproduced the saved state.

```sh
julia +1.13.5 --startup-file=no --threads=1 --project=. benchmark/measurements/empic_schedule_2026_12_27/endpoint.jl P29 BASE NOW
```

Windows, Intel Core Ultra 7 265K, main thread pinned to logical CPU 5,
one Julia, FFTW and BLAS thread each, FFTW.jl 1.10.0 and SpectralOperators
0.1.10. The [before](endpoint-before.txt) and [after](endpoint-after.txt)
logs retain all samples, hashes, allocation and process peaks. The Git
blobs of `src/io/empic_collection_checkpoint.jl` were `73ecd845` and
`575a8ed7`. Both used `bf923cc5` for `src/models/empic_collection.jl`.
The shared checkout changed in unrelated areas between runs.

| Owner, population distribution | Raw load median ms, before → after | Archive load median ms, before → after |
| --- | ---: | ---: |
| EMPIC1D, two | 8.6980 → 8.4861 | 9.2707 → 9.9139 |
| EMPIC1D, eight | 12.4633 → 12.6037 | 13.9235 → 13.6803 |
| EMPIC1D, uneven | 13.0821 → 11.9302 | 14.1733 → 13.8107 |
| EMPIC, two | 14.0997 → 12.6242 | 16.2112 → 14.1163 |
| EMPIC, eight | 19.4187 → 17.5727 | 20.0068 → 19.7464 |
| EMPIC, uneven | 18.1448 → 20.1785 | 18.8891 → 18.4355 |

All twelve median time ratios were below the 1.5 screen. The largest
was 1.1121 rounded up. Median allocated bytes changed by less than 0.4%
in every comparison. Peak resident bytes including compilation reached
693,776,384 and 659,959,808. The added charge check uses two temporary
mesh arrays and one deposition per initialized persistent restore.
These numbers cover a single 64-cell line with 8,192 markers on a shared
host. They cannot establish a speedup or bound the cost of a larger mesh.
