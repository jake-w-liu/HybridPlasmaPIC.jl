# A single replay per coupled EMPIC checkpoint

The original checkpoint writer recomputed the latest coupled macro
three times. A reader repeated the computation twice. Each replay
used its own allowance for the work. The [counting transform test](../../../test/models/coupled_empic_restart.jl)
counts the actual transforms in raw save and load and archive save and
load, with one rejected interval in the last macro. One replay fits
the allowance and two would exceed it. Each operation now uses one.

## Publication and compatibility

The live writer captures the population references while holding the
model lock. It checks the original arrays and replays once, then checks
the layout and complete contents of the detached copy. A caller
supplying a saved record still triggers independent replay. The
reader checks the supplied graph before copying, replays the private
copy and compares all copied values, including signed zeros, before
reserving destination capacity. The particle objects retain identity.
A lazy population list is resolved before committing. Clearing the
destination owner list cannot empty that captured vector.

The first recorded opening must have the initial two identical charge
arrays and zero currents. Otherwise an accepted trial can overwrite a
corrupted value before replay observes it. In later histories the
counters must allow the actual number of accepted steps, previous
admissions and verifications. Costs for range recovery may depend on
the incoming fields. The exact native seed count only applies in the
native case. The bounded record cannot reconstruct each past trial.
For persistent NGP the initial geometric owner is checked even when
opposite charges cancel. The source time, elapsed time, next interval
and cumulative work have to agree with the last report before another
step can replace it. The file schemas have not changed.

[history.jl](history.jl) starts two populations with different masses
and periods, including particles crossing a periodic face in the first
interval. Each grid has 128 cells, with two or eight particles per cell
per species. The line and box use CIC. The plane also runs TSC and PCS.
[compare.jl](compare.jl) compares both decoded files, the stored fields
and particles, and the next interval. Serialized object tables can
differ even when the states compare exactly.

Run Julia 1.13.5 from the repository root, one Julia, FFTW and BLAS
thread, `--startup-file=no --threads=1,0 -O1 --check-bounds=yes` and
a test environment with FFTW. Use a new process for each command,
with the path to the scripts here. For the original solver use the
same scripts from a separate directory.

```text
history.jl write BASE
history.jl read BASE
history.jl write NEW
history.jl read NEW
history.jl read BASE
compare.jl BASE NEW
history.jl warm BASE
```

The [original writer](cc267writer.txt) and [reader](cc267reader.txt)
used the solver at `bd25f552`. The [single-replay writer](cc278writer.txt)
and [reader](cc278reader.txt) included the simultaneous crossing
checks from `7f4f431a`. The [prior-file reader](cc278prior.txt)
passed 200 checks and the [exact comparison](cc278compare.txt)
passed 41. A [focused test run](cc292tests.txt) passed 2,115 checks
including separate low and high endpoint charges.

## Resource measurements

The [original](cc276baseline.txt) and [single-replay](cc278warm.txt)
measurements time each operation after one warmup with the same file
as input. Each row below is the range over six workloads of changes
in the median of three repetitions. The two heavier plane and box
populations are covered by restart tests outside this timing group.
All 24 allocation and elapsed medians decreased in this comparison.
Concurrent workstation activity affects the elapsed results. Allocation
counts include temporary storage and collection costs, so they can
exceed the peak process size.

| Operation | Allocated bytes saved | Observed time saved |
| --- | ---: | ---: |
| Raw save | 45.9–46.6% | 42.3–53.3% |
| Archive save | 45.6–46.3% | 23.0–51.9% |
| Raw restore | 18.2–19.0% | 17.4–30.5% |
| Archive restore | 18.1–19.0% | 19.0–32.4% |

## Checking the published history

After adding the live population checks and first revision of the NGP
and cost bounds, the [ten workloads](cc296writer.txt) passed all 580
writer checks. The [paired comparison](cc296compare.txt) again passed
41 checks. The last change tests the minimum cost of all older
verifications and checks the last NGP clock before the next step.
On that source, based on `42849e41`, [3,527 focused checks](cc299tests.txt)
and [200 fresh restores](cc299prior.txt) from the original writer passed.

The [final timing run](cc299warm.txt) repeated the six workloads against
the same [original medians](cc276baseline.txt). Each signed time change
is 100 times the new median divided by the old one, minus 100.

| Operation | Allocated bytes saved | Change in elapsed time |
| --- | ---: | ---: |
| Raw save | 45.9–46.6% | −30.4% to −13.5% |
| Archive save | 45.6–46.3% | −25.0% to −8.4% |
| Raw restore | 18.1–19.1% | +2.3% to +23.9% |
| Archive restore | 18.1–19.0% | −10.2% to +11.5% |

Every median allocation decreased. All six raw restores took longer
in this run on the shared workstation. These data do not establish a
restore speedup. They do not address convergence of the time controller.

## Second process pair

The [baseline](cc314baseline.txt) and [candidate](cc314final.txt)
repeated the six workloads in new processes. The same source trees
gave 45.9–46.7% lower raw save allocations, 45.6–46.3% lower archive
save allocations, 18.1–19.1% lower raw restore allocations and
18.1–19.0% lower archive restore allocations. Median save time fell
39.7–41.1% for raw files and 31.2–49.3% for archives. Raw reads were
6.6–27.0% faster this time. Archive reads ranged from 27.4% faster to
6.4% slower. The direction of the read times changed between runs.
The [earlier reader](cc296reader.txt) also passed its 200 checks.
