# Electromagnetic species schedules on one CPU

The production and test changes are at `b4f92edc`. These checks concern the serial part of M052, including the older
synchronous records consumed by a dividing collection. The original P29
qualification is recorded in [the guide](../../../docs/EMPIC_SPECIES_IMPLEMENTATION.md#package-gates).
The new data do not certify collision, source or device composition, MPI,
the coupled controller, full CI or a speed limit.

Windows, Intel Core Ultra 7 265K, Julia 1.13.5, one Julia thread,
one BLAS thread, FFTW.jl 1.10.0 and SpectralOperators 0.1.10.
The [driver](../../empic_schedule_audit.jl) sets one FFTW thread. The
older and current packages use the same resolved manifest apart from the
local package path. The schema 1 checkout also needs Krylov 0.10.14.
All measurements ran locally with `--startup-file=no --threads=1`.
Use the default optimizer for the driver. The bounds tests used `-O0
--check-bounds=yes` with one test process. The logs give the driver SHA-256
for its Windows line endings.

| Package source | Evidence |
| --- | --- |
| P29 at `ca9a25ae9b4af864ff04e7215c41c0ef30dedfee` | [Older writer and timings](p29.txt) |
| Initial checkout `953278e9c2590e450adfaef9ea0b62cd7350a3af` | [Initial writer and timings](base.txt), [7,261 baseline assertions](baseline_tests.txt) |
| Candidate on the shared checkout | [Current writer and timings](now.txt), [8,842 assertions](verify2.txt), [982 neighbors](neighbors.txt), [formatter](format.txt) |

The candidate used these Git blobs, in order, for
`src/models/empic_collection.jl`, `src/models/full_pic.jl` and
`src/io/empic_collection_checkpoint.jl`.

```text
8e86485777e0dda3f22f6b1b6c7dcf7a8aa43d3f
cd16786ff54a7570f7351a6245786fb75f379208
73ecd845a554ec2029acc1e713dc0f49e0264a32
```

## Forged histories and valid files

On a four-cell unit-density pair with initial `Ey = 1/4`, the first
call uses `dt = 1/4` and two field intervals. Changing the stored ion
kick interval from `1/4` to `3/16` passed the old range check and changed
the next ion `vy` by 0.00732708. A separate persistent run with deadlines
`1/8` and `3/16` has three field segments. Replacing the first continuity
residual with 0.5 previously reproduced the false diagnostic, despite zero
residual from the stored operands. Both failures occurred on both owners
and in both precisions. See the [original observations](baseline-witness.txt),
[current rejections](legacy-reader.txt) and [probes](probes.md).

For dividing schedules the prior field count and all kick counts must
be compatible with the same represented divisions. A subsequent setter
may already have changed the proposal. Independent enumeration of 1–256
field intervals in each precision accepted all 1,024 valid histories
and rejected all 125,720 incompatible divisors and 1,024 clocks one
representable value below the minimum. [Counts](history-probe.txt)
and [source](probes.md) are retained. The tests also cover coincident
rounded counts above `2^24`.

On four cells per axis a scaled central difference differentiates each
represented Fourier mode exactly. The new test in
[empic_species.jl](../../../test/models/empic_species.jl) removes the
unrepresented Nyquist corners, retains the DC error and checks
`delta_rho + h*div(J)` within `1e-12` on four moving-charge segments,
including the three without an ion kick. Equivalent dividing and event
runs agree in fields, positions and velocities.

The historical [schema 1 writer](legacy-writer.txt) at
`71c071637c963ff17811a0ebecd8e2d68903715d` and the [new reader](legacy-reader.txt)
ran separately. Both owners restored and advanced from raw and archive
files with 56 passing assertions. To reproduce, use
[checkpoint_migrations.jl](../../checkpoint_migrations.jl) with just
that historical checkout. Here the writer and the two `check_reader`
calls ran separately with the historical files retained in between.

Each newer writer saved the state, diagnostics and the state after another
half macro. The proposal had already changed from two field intervals to
three in the dividing and persistent cases. A pending ion deadline crosses
the save point in the persistent case. A [fresh reader](replays.txt)
checked all 14 profiles per writer, each in a new destination from both
formats. It compared the saved state, diagnostics and next step recursively,
including signed zeros. `DIR` replaces the local temporary directory.

## Wave tests

The [126 observations](waves.txt) use periodic cold plasma, `epsilon0=c=1`,
length 4 on each axis and initial `Ey = 2^(-20) cos(kx)`, `k = pi/2`.
The magnetic field and all velocities start at zero. The fields evolve
with the particles. Owner 0 denotes the planar solver and 1–3 the generic
dimensions, with four cells on transverse axes. The two species have
`(q,m,n) = (-1,1,1)` and either `(1,1,1)` or `(2,8,1/2)`.
The small-amplitude frequency satisfies `omega^2 = k^2 + sum(n*q^2/m)`.
The endpoint at `T=15/16` is on the first monotone lobe. Inverting the
projected `Ey` with `acos` uses no frequency estimate or fit window.

A separate scalar recurrence advances the magnetic half level, the
electric full level and the two velocity half levels in integer eighths
of a macro. It uses the CIC factor
`F = 1 - 4 sin(pi/N)^2 mean(u*(1-u))` for a deposited and gathered
lattice translated by fractions `u` of a cell. The held-out check compares
both projected fields and both species' transverse velocities in the
first cell, in units of the imposed amplitude. Its largest error was
`2.775e-10` rounded up, against `4e-8`. This is a single resolved harmonic.
No nonlinear growth rate is inferred.

| Sweep | Fixed inputs and acceptance rule | Observed |
| --- | --- | --- |
| Time | 8 nodal cells, 15/30/60 macros. Each adjacent order at least 1.8 and finest frequency error at most `5e-4`. | 2.00006–2.00092, largest finest error `1.323e-5` rounded up |
| Mesh | Unequal charges and masses, 120 macros, 8/16/32 cells with midpoint lattices. Orders at least 1.8 and final error at most 0.004. | 1.9575–1.9901 and final error below 0.003116 |
| Sampling | Unequal case, 8 cells, 120 macros, 2/8/32 translations with 12 matched seeds. Require frequency within `5e-5` of the finite-lattice mode and final RMS below half its first value. | RMS approximately 0.03526, 0.00758 and 0.00633 on both paths |

Dividing runs use four field intervals and strides 2 and 4. Persistent
runs have two base intervals and deadlines spaced by 3/8 and 5/8 of a
macro. Time refinement covers both schedules on all four owners. Mesh
and sampling compare planar dividing and generic 1D persistent only.
The random offsets are shared across cells to preserve the mode.
For `m` uniform translations, `u*(1-u)` has mean `1/6` and variance
`1/180`. RMS error in the recovered gain relative to the infinite
translation mean must lie between 0.25 and 2 times
`4 sin(pi/N)^2 / sqrt(180m)`. The 12 seed values at each count are
in the log. These correlated lattices measure sampling of the form
factor, outside the scope of fully independent cell noise.

After the wave runs, [three supplementary alternatives](../../empic_schedule_controls.jl)
omitted the ion current, reversed its sign or swapped the ion masses
between the two plasmas. On all 16 refined modes, each alternative misses
by more than 100 times the physical tolerance. The smallest error was
0.06596597. These [48 contrasts](controls.txt) operate on the measured
frequencies, without changing the original acceptance tests.

## Lifecycle cost

Both 1D owners use a length-4 box, 64 cells, CIC, `c=1`, two field
intervals per macro and `dt=1/64`. Opposite signs start with the same
positions, 4,096 markers and total weight 4 each. Their masses are 1
and 4. The first transverse mode has amplitude 1/64. Each sign is
stored as one population, four equal populations or four populations
of 4,063, 32, 1 and 0 markers. Splitting preserves every marker and
the total weight. The legacy constructors take two populations.
The two collection policies use one fast interval per electron kick
and two per ion kick. A full warm run precedes the measured setup,
one warm step and seven consecutive timed macros. The diagnostic,
checkpoint and archive measurements follow a half macro and the
proposal change. The scalar diagnostic records energies and momentum.
Collection diagnostics also validate and expose their schedule.

The first comparison ran without affinity, initial version first. In
addition to the three step ratios above 1.5 below, the first timing
screen flagged setup on planar dividing-eight, generic dividing-two
and generic persistent-uneven. Diagnostic flags occurred on generic
legacy-two, dividing-two, dividing-eight and persistent-two. The
workstation was shared and processor speeds varied.

The repeat fixed each main thread to logical CPU 3, candidate first.
Each process ran all 14 profiles twice. The [initial](base-repeat.txt)
and [candidate](now-repeat.txt) logs preserve individual times and
allocations, file sizes, the cumulative process peak in bytes including
Julia and compilation, and the run boundary. [Replays](replays-repeat.txt)
passed on both repetitions. Ratios divide the candidate median by
the initial median. Each first ratio uses seven measured steps per
version. Each CPU 3 median pools 14 measured steps per version.

| Case | First ratio | Initial ms | Candidate ms | CPU 3 ratio | Initial bytes | Candidate bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EMPIC1D-legacy-two | 0.73 | 2.026 | 1.891 | 0.93 | 11288 | 11288 |
| EMPIC1D-dividing-two | 0.55 | 2.259 | 2.074 | 0.92 | 53703 | 53719 |
| EMPIC1D-dividing-eight | 1.65 | 2.272 | 2.236 | 0.98 | 90463 | 90455 |
| EMPIC1D-dividing-uneven | 0.95 | 2.218 | 2.384 | 1.07 | 88479 | 88439 |
| EMPIC1D-persistent-two | 1.44 | 4.029 | 3.882 | 0.96 | 1511598 | 1511702 |
| EMPIC1D-persistent-eight | 1.22 | 5.070 | 5.083 | 1.00 | 2097232 | 2097280 |
| EMPIC1D-persistent-uneven | 0.65 | 5.202 | 4.894 | 0.94 | 2083146 | 2083210 |
| EMPIC-legacy-two | 1.61 | 2.263 | 2.272 | 1.00 | 11288 | 11288 |
| EMPIC-dividing-two | 1.89 | 2.598 | 2.598 | 1.00 | 107166 | 107166 |
| EMPIC-dividing-eight | 0.67 | 2.630 | 2.965 | 1.13 | 143710 | 143718 |
| EMPIC-dividing-uneven | 0.89 | 2.640 | 2.796 | 1.06 | 141726 | 141822 |
| EMPIC-persistent-two | 1.14 | 5.748 | 6.232 | 1.08 | 2350490 | 2350506 |
| EMPIC-persistent-eight | 0.88 | 7.382 | 7.035 | 0.95 | 2939078 | 2939030 |
| EMPIC-persistent-uneven | 1.17 | 6.488 | 6.622 | 1.02 | 2926280 | 2926244 |

Across the 12 collection cases, the median of CPU 3 ratios was 1.032
for setup, 1.001 per macro, 0.993 for diagnostics, 0.933 for raw save,
0.973 for raw load, 1.076 for archive save and 0.915 for archive load.
Persistent diagnostics allocated 5,992–6,528 additional bytes per call
on these cases. The initial and candidate process peak values were
692,625,408 and 705,482,752 bytes, then 683,892,736 and 722,186,240
bytes in the longer repeat. The peaks include all earlier profiles in
the process. One-shot IO and diagnostics have only two observations
per version in the repeat. These runs cannot establish a speedup or
attribute a process peak to a kernel.

Raw load for generic dividing-two was the only CPU 3 lifecycle ratio
above 1.5, at **1.675**. The original two observations were 3.3467
and 2.2002 ms, versus 4.5689 and 4.7198 ms. The [follow-up](probes.md#raw-load-follow-up)
used the very same old file in both processes, three warm loads and
21 fresh destinations per version, all checked leaf by leaf. The
[initial](raw-before.txt) and [candidate](raw-after.txt) medians were
3.4093 and 3.5442 ms (1.040), and 1,220,892 and 1,220,844 allocated
bytes. Both the original flag and its separate follow-up are retained.

## Reproduction

Run from the repository root. Use a separate, new output directory per
writer, switching the Julia project to select the package revision.
Use the current project for the reader.

```sh
julia +1.13.5 --startup-file=no --threads=1 --project=. benchmark/empic_schedule_audit.jl waves > waves.txt
julia +1.13.5 --startup-file=no --threads=1 --project=. benchmark/empic_schedule_controls.jl waves.txt
julia +1.13.5 --startup-file=no --threads=1 --project=. benchmark/empic_schedule_audit.jl measure DIR
julia +1.13.5 --startup-file=no --threads=1 --project=. benchmark/empic_schedule_audit.jl replay DIR
```

The [initial harness errors](initial-errors.txt) are retained. One test
restored into its own particle arrays, which the reader correctly rejected.
The corrected test uses independent destination particles. A temporary
reader wrapper initially lacked two relative includes. Both were supplied
from this repository. A first version of the driver spent 502 CPU seconds
compiling before creating its output directory and was stopped. The
reported driver reduces compilation of the harness, with normal package
optimization and a warmup for each profile.

## Recheck after the schedule and restart fixes

The explicit planner counts an endpoint deposit once when the controller
reuses its charge. The previous-step clock must be reachable under
rounded addition. A fresh review then found a gap across persistent
restarts. The [four-cell reproduction](endpoint.md) moved a marker
one cell without changing the stored charge. The corrected reader at
`bcd783c8` refused all 52 inconsistent cases and passed the historical
and measured restore comparisons. No saved value was projected or
migrated.

| Checkout | Wave suite | Three controls per case | Lifecycle | Independent reader |
| --- | --- | --- | --- | --- |
| `3086ee84` | [observations](m052waves.txt) | [16 cases](m052ctrl.txt) | [14 profiles](m052measure.txt) | [own files](m052resume.txt), [eight suites](msvc1new.txt) |
| `bcd783c8` | [observations](mwq7.txt) | [16 cases](mcq7.txt) | [14 profiles](mmq7.txt) | [nine suites](msq7.txt) |

The 126 observations, 18 order reports, six loading studies and 48
control decisions were unchanged after the corrected read. Both
drivers wrote complete raw and archive states. The first reader
ran on the eight suites written on `3086ee84`, now, P29, base, base2,
now2, base3 and now3, in that order. The second reader inserted the
`bcd783c8` suite after the first writer. It compared state, diagnostics
and the next step in 126 profiles × two formats. An [older reader](msvc1old.txt)
at `b4f92edc` also consumed the 14 records written on `3086ee84`.

### Resource outliers

The same-file [service check](services.jl) used one Julia thread on
logical CPU 3. An initial comparison with now flagged legacy-two
save and dividing-two load at 1.609 and 1.735 times the older
measurement. After three warmups, the medians of 21 fresh destinations
per version for EMPIC1D legacy-two save went from 19.242 to 17.392 ms
and dividing-two load from 2.401 to 2.097 ms. Both runs used the same
file from `3086ee84` as input. The [older reader](msvc1old.txt) and
[reader at that revision](msvc1new.txt) give the hashes and samples.

Comparing `3086ee84` with `bcd783c8`, the median of 14 step ratios was
1.014. The largest ratio was 1.784 for EMPIC1D legacy-two and the
dividing-two diagnostic reached 1.769. [Repeated identical trajectories](stepcheck.jl)
on CPU 3 gave median legacy-two step times of 1.890 and 1.926 ms.
The dividing-two diagnostic took 0.245 and 0.258 ms. The
[earlier](mcstep6.txt) and [later](mcstep7.txt) samples check the
saved endpoint and diagnostics after each repetition. These reruns
retain the initial flags and do not establish a speedup.

Use an absent service output directory. Pass the original measure
directories as positional arguments. Reuse the same first input
directory in both projects for service timings.

```sh
julia --startup-file=no -t1 services.jl OUTPUT WRITER1 WRITER2
julia --startup-file=no -t1 stepcheck.jl WRITER1
```

## Integrated check

[All eleven jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51994505323)
at `c426b8a8` include the saved-charge repair from `bcd783c8`.
The tests, formatting check and compiler pass cover the serial
schedule implementations of M052. See the [P29 gates](../../../docs/EMPIC_SPECIES_IMPLEMENTATION.md#package-gates)
for the independent controls. The coupled controller, application to
other models and distributed species have separate acceptance criteria.
