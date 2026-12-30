# Equal substeps can skip a representable time

At zero origin take three substeps of the rounded full duration divided by
three. A full duration of 1.5 ends at 1.5. Its immediate successor ends two
spacings above 1.5 in either binary32 or binary64. No intermediate full
duration exists. The gap survives three further additions of 1/8.
An edited first opening at the skipped time passes a range check. An
edited second closing one spacing above 1.875 can even pass a replay
of the last interval from that impossible opening.

[The independent calculation](clock_oracle.py) uses rational nearest-even
distances for the witnesses. Run `python clock_oracle.py` to repeat the
seeded examples and local scans of adjacent inputs. Each precision
included 1,314 accepted and 312 excluded clocks. See [clock.json](clock.json).
The search is monotone in the positive IEEE encoding of the first full
interval, including its rounded division. The CUDA path has an opening
time. The distributed path must also replay the second interval from
each candidate. The check concerns those two intervals only.

## Reproduction and observations

The base checkout was `dd66efb3`. The three implementation and three
test files match `140b71ca`. The earlier tests used the clock portions of
the new files against the original implementation. The saved failure
extracts omit stacks and large array dumps. Julia 1.13.6 used one
thread per process, one BLAS thread, bounds checking and `-O1`.

| Scope | Original | With the change |
| --- | --- | --- |
| CPU, `integrators/implicit_clock.jl` | | [192 passed](r761cpu.txt) |
| RTX PRO 4000, CUDA.jl 6.4.1 outside MPI | [22 passed, 10 failed on the witness](r761old641.txt) | [1,807 passed on the full substeps file](r761new641.txt) |
| Same card, CUDA.jl 6.6.0 outside MPI | | [1,807 passed](r761new6.txt) |
| Four local MS-MPI ranks, focused clock block | [14 and 12 failures on the two ranks with retained logs before abort](r761prior.txt) | [46, 44, 44, 44 passed](r762clock.txt) |
| Four local MS-MPI ranks, full pencil implicit EM file | | [2,544, 2,192, 2,064, 2,116 passed](r765suite.txt) |

Use `test/runtests.jl` with `integrators/implicit_clock.jl` on CPU and
`device/cuda_implicit_em_substeps.jl` in each CUDA environment.
The distributed file is `test/mpi/pencil_implicit_empic.jl`.
The rank sum includes equivalent assertions on different ranks.
These runs exercise raw restore, diagnostics, refused advances and
publication. They do not establish multi-host execution.
