# Checking prescribed schedules in a heated annulus

The [comparison plan](contract.md) fixes the pulse, exact work, restart
checks and resource limits. The parent was
`c426b8a89eb16c70797572cec2ed3557394522d0`. The candidate used the
same source tree with the shared schedule checks. The later change
to the zero-duration serial magnetic antenna bypass does not enter
this annulus benchmark. Both processes ran
on a shared Windows Intel Core Ultra 7 265K host with Julia 1.13.5,
FFTW 1.10.0, MPI 0.20.29 and SpectralOperators 0.1.10. Each process
used one Julia thread, one GC thread and one BLAS thread.

## A source that should deliver no energy

With zero gains at 0 and h = 1/1024, set the second entry of the
integral cache of a bound heater to h. Leave the knots intact. The
[original failure](before.txt) at `bcd783c8` used one heater at a time and the radial
chord in the plan with final electron and ion absorption 0.1 and 0.2.
On the resolved map the electron step reported work 1/1024 and zero
accounting defect. Peak pressure differed by 0.000555486 from an
undamaged zero pulse. Both readers retained that pressure and reported
zero work. With an ion heater the largest velocity error was 0.01295.
Both writers succeeded and neither reader accepted the resulting file.
Midpoint deposition reproduced both failures.

The [regression](../../../test/raycon/annulus_heating.jl) now uses a
three-knot zero pulse so that the interior integral can change without
changing the final integral. It checks each channel, both writers and
readers, a zero step, the prior file bytes, recovery and the complete
state after retry. The model binds the exact integral vector along
with the original knots. This adds no field to annular schema 86017.

The same cache supplies the magnetic antenna, neutral feed and
adaptive Yee electron heating. With the second integral changed to 1,
unit neutral feed added 1 over an interval of 1/8, a unit drive had
integral 1 over the same interval, and a zero electron pulse heated a
volume of 6 by 6. Both transports accepted writes and refused the
restores. The [initial observations](adjacent-before.txt) and
[repeated calls](adjacent-after.txt) show that the step now rejects
each change. The serial and distributed antenna use independent
schedules for drive and supply. Cell reservoirs also retain the rate
order. Adaptive Yee checks each source's base profile and local supply
on the current mesh.

The [single-rank program](mpi-self.jl) checked changes to the two
integral vectors and the two copies of their knot data, protection of
the existing manifest, and a retry and restart followed by a second
step. It [passed 27 checks](mpi-self.txt) using `MPI.COMM_SELF`.
The project used PencilArrays 0.19.13 and PencilFFTs 0.15.4.
The [multi-rank regression](../../../test/mpi/pencil_hybrid_state.jl)
changes one rank alone. The single-rank result cannot verify collective
error propagation or qualify distributed performance.

The [focused serial run](serial.txt) passed 3,306 checks. It followed
a correction to the serial antenna zero-step guard and a test variable
that shadowed a neutral fixture. A later storage challenge gave the
electron position and the neutral feed times the same vector. Even
when all the values matched initially, a drift of 1/16 changed the
knots from (0, 1/8) to (1/16, 3/16). Both [the live and the trial
positions](alias-before.txt) could cause this. The additional neutral
storage check rejects the alias before the drift. The [neutral test
rerun](neutral.txt) includes both challenges.

## Work and restart

[measure.jl](measure.jl) drives both receivers with either a three-knot
or a 257-knot triangular pulse. The mean gains over the four steps are
1/4, 3/4, 3/4 and 1/4. Both deposition rules delivered exactly h and 2h
of electron work at steps two and four. The sum of ideal ion work and
pending energy equalled one quarter of each amount. The model's
accounting defect was zero in all checked states.

Both [candidate files](resume.txt) and [parent files](historical.txt)
were read in fresh candidate processes. For both formats, both knot
counts and both policies, the saved state and its continuation agreed
field by field with the uninterrupted runs, including the particles,
distribution of pending energy and the work ledger. Both processes
passed 48 checks. The unchanged raw and archive sizes in bytes were
58,946 and 59,502 for three midpoint knots and 59,462 and 60,018 for
three resolved knots. The longer pulse description added 20,090 bytes
to each file.

## Resources

The final [candidate](candidate.txt) ran before its [parent](parent.txt).
Each passed 132 checks. The CSV rows record knot count, policy, trial,
operation, seconds, allocated bytes and GC seconds. Trial zero warmed
the process. The [56 comparisons](comparison.txt) used five subsequent
trials and include GC. The largest ratio of elapsed medians was 1.374
and the largest median of elapsed ratios was 1.427. Allocation ratios
peaked at 1.307. All were inside the 1.5 limit. Process peak memory was
1,422 MiB for the parent and 1,359 MiB for the candidate.

The table gives medians for the 257-knot resolved pulse. Setup and
checkpoint handling carry most of the extra allocations. A checkpoint
walks the live model, including the extra schedule storage, to check
for shared mutable state.

| Operation | Parent ms | Candidate ms | Parent MB | Candidate MB |
|---|---:|---:|---:|---:|
| Setup | 8.76 | 11.07 | 9.95 | 12.03 |
| Two steps | 38.76 | 42.74 | 31.376 | 31.377 |
| Diagnostic | 7.09 | 7.44 | 6.68 | 6.67 |
| Raw write | 51.83 | 68.71 | 28.14 | 32.03 |
| Raw read | 46.35 | 54.95 | 31.28 | 40.26 |
| Archive write | 105.62 | 111.65 | 28.38 | 32.27 |
| Archive read | 45.13 | 59.74 | 31.39 | 40.37 |

An earlier annulus-only check [missed one elapsed limit](first-comparison.txt).
The 257-knot midpoint pair of steps took 114.53 ms against 37.47 ms
for the parent. Three of five [early candidate trials](first-local.txt)
and two of five [parent trials](first-parent.txt) exceeded 100 ms.
Those runs did not record GC separately. The
shared implementation replaced that version after the adjacent failures
were found. In the final comparison, three parent trials of the short
midpoint diagnostic included GC and no candidate trial did. Its low
time ratio cannot establish a speedup. These measurements cover the
small synthetic schedule on this shared host. They give no full-scale
ray propagation, GPU or distributed cost estimate.

## Reproduction

From the repository root, use separate local Julia environments
`PARENT` and `CANDIDATE` developing the respective source trees. Set
`OPENBLAS_NUM_THREADS=1` and `RAYCON_TIMING_GC=1`. In the commands
below, `DRIVER` denotes this directory's `measure.jl`. Choose new
directories `C` and `D` for the checkpoints.

```text
julia --startup-file=no --threads=1 --gcthreads=1 --project=CANDIDATE DRIVER write D > candidate.txt
julia --startup-file=no --threads=1 --gcthreads=1 --project=PARENT DRIVER write C > parent.txt
julia --startup-file=no --threads=1 --gcthreads=1 --project=CANDIDATE DRIVER compare parent.txt candidate.txt
julia --startup-file=no --threads=1 --gcthreads=1 --project=CANDIDATE DRIVER read D C
julia --startup-file=no --threads=1 --gcthreads=1 --project=CANDIDATE DRIVER read C D
julia --startup-file=no --threads=1 --gcthreads=1 --project=CANDIDATE --check-bounds=yes -O0 test/runtests.jl integrators/ionizing_es_cell_stock.jl integrators/ionizing_es_maxwellian_target.jl models/antenna_hybrid.jl models/adaptive_yee_hybrid_heat.jl models/adaptive_yee_hybrid_restart.jl models/toroidal_annulus_hybrid_restart.jl models/toroidal_annulus_hybrid_wall_restart.jl models/toroidal_annulus_ion_rf.jl electrons/annulus_rf_heating.jl raycon
```

For the single-rank check, add PencilArrays and PencilFFTs to a local
environment with MPI and the candidate. Run `mpi-self.jl` from the
repository root with `--startup-file=no --threads=1 --gcthreads=1
--check-bounds=yes -O0`.

The separate [four-rank regression](four-ranks.txt) used MSMPI on
Windows with Julia 1.13.5, one thread per rank and bounds checks.
It passed 268 checks including collective refusal of an inconsistent
distributed antenna and the restart controls. The checkout was
`4f29c6e1` plus this repair and the implicit Yee coordinate check.

```sh
julia --startup-file=no -t1 --check-bounds=yes test/runtests.jl mpi/pencil_hybrid_state
```
