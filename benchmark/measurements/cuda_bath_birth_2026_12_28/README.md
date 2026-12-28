# A velocity bath with finite particle supply

The [Cartesian solver](../../../docs/CUDA_ELECTROSTATIC.md#bath-before-pair-creation)
advances a charged prefix, applies an Ornstein–Uhlenbeck velocity
update to the prefix and publishes pairs at the end of the interval.
Pair supply writes schema 14 and photoionization writes schema 15.
All GPU runs below used Julia 1.13.5 outside MPI with scalar device
indexing disabled on one NVIDIA RTX PRO 4000 Blackwell.

## Which particles receive the bath

The [composition test](../../../test/device/cuda_cartesian_bath_growth.jl)
starts with unequal counts, large IDs and a nonuniform electric field.
After one interval the charge and field must match both isolated runs.
The existing velocities and bath transfer must match a bath-only run.
The saved opening velocities and the new particles must match a
source-only run. A second set starts empty and follows both file
formats through four boundaries, loading into a different population.
Additional checks cover changed witnesses and receipts, coordinated
changes to both copies of a newborn velocity and failed saves. A
subnormal after the second species' bath must leave every issued ID,
clock and previous field unchanged on two consecutive attempts.

[CUDA.jl 6.4.1](sc237641.txt) and [6.6.0](sc2376.txt) each passed
1,290 combined checks, 842 checks of the isolated finite sources and
1,399 checks of the existing bath and scattering orders. These runs
also passed the 520 FFT input and 136 resource checks below.
[Earlier 6.4.1](gb232641.txt) and [6.6.0](gb2326.txt) controls used
the original FFT scaling routine.

## Exposure and transfer

With a cold bath and identical velocities in both species, each pair
stays exactly neutral at every point. A pair created at the end of
step b has speed proportional to exp(−2 (j−b) h) at step j. The
[exposure study](exposure.jl) compares all three velocity components
and total kinetic energy with that solution in high precision over
16 steps with h = 1/8. The rate is 40 pairs per unit time and the
capacity is 37. The final cohort is smaller than the others.

The warm controls start from zero markers, use independent Philox
blocks and Gaussian draws on the host and compare every velocity after
each of nine steps. An exact rational calculation checks the energy
and momentum exchange of the bath from the stored endpoints. Each
source reaches 41 pairs. Newborns must receive exactly zero exposure.
The runs cover 7, 7×5 and 7×5×3 nodes and both storage precisions.

[6.4.1](ex235641.txt) and [6.6.0](ex2356.txt) passed 19,716 assertions
each before the FFT change. Repeating all 19,716 checks on
[6.4.1](ex241641.txt) and [6.6.0](ex2416.txt) after the change gave
the same observations on all 18 rows. The largest cold kinetic discrepancies
were 4.25e−10 in Float32 and 2.97e−19 in Float64. The largest warm
transfer discrepancy was below 1.4e−17 in either precision.

## Reducing the FFT input on the device

The [cost test](cost.jl) uses a 9×7×5 grid. The third step creates
the last 64 or 4,096 pairs. CUPTI records that step and step five.
Steps 6–20 measure synchronized evolution at fixed size. Each result
includes all 15 samples. Both the cold and warm controls require zero
newly allocated device bytes in every measured step after exhaustion.

The [6.4.1 baseline](co236641.txt) and [6.6.0 baseline](co2366.txt)
failed that requirement in all eight cases each. They allocated 8 or
16 bytes per step on 6.4.1 and 24 or 48 on 6.6.0. The Cartesian
solver now uses partial maxima in its existing FFT buffers and two
persistent real scalars. The [range tests](../../../test/device/cuda_cartesian_extent.jl)
compare every scaled input with the host reference. They include
partial blocks, both parity classes, nonfinite values and loss of
nonzero inputs during scaling.

The measured steps used zero additional GPU bytes on both versions.
Downloads fell from 11 calls to 10, totaling 256 bytes with either
precision. During growth the corresponding totals fell from 13 calls
to 12, totaling 304 bytes. Neither path uploaded any data in the
traces. The growing step copied only the prefix of weights, IDs and
tags between device buffers. Growing a population requires additional
storage. The zero allocation result applies after exhaustion.

Warm bath medians on a shared machine follow. The times do not support
a uniform speedup. Both Float32 timings increased on CUDA.jl 6.6.0.
Host allocations increased slightly on 6.4.1 and fell on 6.6.0.

| CUDA.jl | Storage | Markers | Before ms | After ms | CPU bytes before → after |
| --- | --- | ---: | ---: | ---: | ---: |
| 6.4.1 | Float32 | 384 | 1.457 | 1.198 | 66384 → 67632 |
| 6.4.1 | Float32 | 24576 | 1.317 | 1.076 | 67392 → 68624 |
| 6.4.1 | Float64 | 384 | 1.043 | 0.913 | 59712 → 60784 |
| 6.4.1 | Float64 | 24576 | 1.377 | 1.040 | 60688 → 61776 |
| 6.6.0 | Float32 | 384 | 1.269 | 2.864 | 39472 → 36800 |
| 6.6.0 | Float32 | 24576 | 0.968 | 1.328 | 39360 → 37088 |
| 6.6.0 | Float64 | 384 | 1.843 | 0.890 | 35216 → 32800 |
| 6.6.0 | Float64 | 24576 | 1.238 | 1.060 | 36288 → 32688 |

To repeat the baseline, use a disposable copy of the commit adding
these source orders. Restore only `cartesian.jl` and
`cartesian_kernels.jl` in `ext/cuda_electrostatic` from `02822313`
before running the same cost script. The expected eight failures are
recorded explicitly above.

## Fresh-process replay

The [restart script](cross.jl) writes raw and archived snapshots at
steps 0 through 3 for each dimension, precision and source. It also
saves the live state before and after the next step. A different CUDA
project loads each file into unequal populations, checks a zero step
and advances. The expected runtime fields change only in the CUDA.jl
and cuFFT package versions after confirming the writer's versions.
All other fields must agree exactly. Both directions passed in the
original source combination, totaling 192 restorations.

| Writer | Reader | Assertions |
| --- | --- | ---: |
| [6.4.1](gbr234write641.txt) | [6.6.0](gbr234read641.txt) | 192 + 624 |
| [6.6.0](gbr234write6.txt) | [6.4.1](gbr234read6.txt) | 192 + 624 |

Use a local project resolving this checkout with each CUDA version.
Run each script with `julia --startup-file=no --threads=1,0 -O1
--check-bounds=yes --project=PROJECT` and one OpenBLAS thread. Keep
[source.jl](source.jl) beside the scripts. For replay, pass `write
NEW_DIRECTORY` to the first process and `read NEW_DIRECTORY` to
the other. Reverse the roles in a fresh directory.

## Bath history at the first eligible boundary

The first implementation could restore a nonzero previous transfer
when the original population had zero active weight and the first
pair had only just become eligible for a kick. It also allowed the
bath epoch to change after initialization, which made a subsequent
snapshot fail. A finite source now binds the epoch at zero. Restore
checks the initial weights and the first birth time against the
boundary two steps before the saved state. This discriminates the
first eligible bath interval from an earlier interval.

After the correction both [6.4.1](gb245641.txt) and [6.6.0](gb2456.txt)
passed 1,354 composition, 19,716 exposure and 136 resource checks.
The regression cases cover both source policies, active weights and
zero weights, the two file formats, an altered live epoch and
coordinated edits to previous and cumulative transfers. The method
replays the latest interval. It cannot reconstruct the entire
sequence of transfers once multiple intervals have been eligible.

## Validate live transfers before advancing

The file checks alone left a way to carry an invalid transfer forward.
After the first pair appeared, changing both last and total work in
the live state allowed the next step to turn that value into previous
work. After another interval the saved record could pass replay.
The stepper now tracks whether an active species could have had
positive weight before the most recent interval. It computes the
initial flag at initialization, advances it with each accepted phase
and reconstructs it on restore. A zero step checks the same condition.
This adds no new file field and no per-step weight scan.

The [6.4.1](gb256641.txt) and [6.6.0](gb2566.txt) runs each passed
1,422 composition, 19,716 exposure, 136 transfer and 842 isolated
growth assertions. Each of the three revisions below also passed
192 restorations in new processes, with 192 writer and 624 reader
checks in each direction. The 48 raw files and 48 next-step reference
files per writer were byte identical to the first implementation in
each comparison. The archive checks compare decoded state and the
next step.

| Revision | 6.4.1 to 6.6.0 | 6.6.0 to 6.4.1 |
| --- | --- | --- |
| Resident FFT input scaling | [Write](gbr240write641.txt), [read](gbr240read641.txt) | [Write](gbr240write6.txt), [read](gbr240read6.txt) |
| File history checks | [Write](gbr246write641.txt), [read](gbr246read641.txt) | [Write](gbr246write6.txt), [read](gbr246read6.txt) |
| Live history checks | [Write](gbr259write641.txt), [read](gbr259read641.txt) | [Write](gbr259write6.txt), [read](gbr259read6.txt) |

## Thermal variance, marker precision and published transfers

In [the variance experiment](variance.jl), νh is 1.5 times the least
positive Float64 value. Rounding the product to two units changes the
target thermal variance by one third. Each trial starts 16,384 cold
neutral markers and measures the mean of 49,152 squared velocity
components. The analytical reference evaluates the exponential at
high precision using the original factors. The statistic is the
relative variance error times the square root of half the sample size.

| CUDA.jl 6.6.0, one step | [Before](gb291old.txt) | [After](gb291new.txt) |
| --- | ---: | ---: |
| Noise scale | 2.98023224e-8 | 2.58095683e-8 |
| Sample variance divided by target | 1.31881 | 0.98910 |
| Standardized error | +49.98 | −1.71 |
| Checks passed in D1–D3, Float32 and Float64 | 0/12 | 12/12 |

All six configurations reuse the same counter sequence. The initial
failure is retained. For this exposure the new calculation uses exact
products of the represented factors before rounding the square root.
The ordinary rate path and the rejection of exposures rounded to zero
are unchanged. The test suite checks the noise against MPFR for three
masses and five durations. The old source files match `7f4f431a` in
the four affected paths.

The [focused driver](precision.jl) also checks a high-precision marker
weight and drift just above a Float32 midpoint. Both previously rounded
down through Float64. Another case rounded a subnormal weight up to
the first normal value. The Cartesian policies now convert the original
marker inputs directly. On both the specialized D1 and Cartesian paths,
a copy of the accepted scalar bath receipt prevents a changed work or
impulse from becoming past history when the next step retires the
device witness. This check covers live state at each boundary. A
checkpoint still records only the last bath opening.

Run the drivers from the repository root under the CUDA test project
with `--startup-file=no --threads=1,0 -O1 --check-bounds=yes`.
[6.4.1](gb281641.txt) and [6.6.0](gb2816.txt) each passed 24,874
checks. In the eight D3 profiles the growing step downloaded 304 bytes
and the subsequent step downloaded 256. Neither uploaded data. The
15 fixed-size steps per profile allocated zero device bytes. Under
concurrent load the per-profile medians ranged from 0.936 to 2.225 ms.

The [6.4.1 writer](gbr287write641.txt) and [6.6.0 reader](gbr287read6.txt)
and the [6.6.0 writer](gbr287write6.txt) and [6.4.1 reader](gbr287read641.txt)
passed 192 writer and 624 reader checks per direction. These include
192 restorations in total across raw files and archives. Old files
whose rounded configuration differs fail the existing exact comparison.
These runs qualify only the single-device cases above. The shared bath
coefficient routine also serves MPI, which needs separate qualification.
