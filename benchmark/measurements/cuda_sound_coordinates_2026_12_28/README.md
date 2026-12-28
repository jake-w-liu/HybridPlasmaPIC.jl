# Retaining the displacement in a Float32 shape

In the quarter-period ion sound test, the last two failing Float32
density orders increased from 1.625 and 1.434 to 2.092 and 1.735.
The [same 108 checks](sound.jl) passed on [CUDA.jl 6.4.1](g88sound641.txt)
and [6.6.0](g88sound6.txt), including all pressure and velocity checks.
These measurements use eight steps per cell. The [original coarse
failures and linear analysis](../cuda_wave_controls_2026_12_27/README.md#quarter-period-ion-sound-wave)
remain relevant. The temporal and spatial errors have opposite signs.

The [pilot on CUDA.jl 6.6.0](sound88pilot.txt) used a private version
of the Cartesian stepper with four choices for the final two meshes.
The first three alternatives below used the same Float32 fields
and public positions. The last column uses the production solver,
which also carries the midpoint displacement into the field solve.

| γ | Original | Remainder only in drift | Only shape arithmetic widened | Both, pilot | Both, production |
|---:|---:|---:|---:|---:|---:|
| 4/3 | 1.925 | 2.186 | 1.795 | 2.188 | 2.188 |
| 5/3 | 1.625 | 2.080 | 1.579 | 2.092 | 2.092 |
| 3 | 1.434 | 1.672 | 1.525 | 1.735 | 1.735 |

The pass condition is strictly above 1.7. For γ = 3 the final
normalized density error fell from 3.4802 × 10⁻⁵ to 2.6320 × 10⁻⁵.
The smaller margin at this exponent limits extrapolation to other
loads or intervals.

The [production tests](../../../test/device/cuda_cartesian_coordinates.jl)
cover a nearest-node tie, a gather just below the seam, zero intervals,
failed restore, changed counts, scaled polytropic pressure, CGL,
paired conduction and a resistive mixture. The first trial of the
option lost it when constructing a paired closure. That run gave
68 passes, a schema failure and a missing-offset error. Preserving
the option when selecting the face operator gave 80 passes on
[6.4.1](g88test641.txt) and [6.6.0](g88test6.txt).

## Transport and restart

The [measurement plan](contract.md) fixes the free-streaming speed,
step, marker counts, times and transfer limit. At the end of 32 steps,
64 of 4,096 D1 positions and 4,096 of 16,384 D3 positions differed
from the correctly rounded trajectory without the option. All agreed
with the option. Both test cases retained unit density. Both raw
and archived continuations from [6.4.1 to 6.6.0](rt88read6.txt) and
[from 6.6.0 to 6.4.1](rt88read641.txt) reproduced the state and next
step exactly after changing the destination marker count. Only the
CUDA.jl and cuFFT.jl runtime metadata changed.

| CUDA.jl | Grid | Median step ms, original → compensated | Median device bytes allocated per step, both |
|---|---|---:|---:|
| [6.4.1](rt88write641.txt) | 256 | 9.23 → 9.91 | 300 |
| 6.4.1 | 16 × 8 × 8 | 9.26 → 10.84 | 788 |
| [6.6.0](rt88write6.txt) | 256 | 21.92 → 22.11 | 216 |
| 6.6.0 | 16 × 8 × 8 | 22.82 → 22.95 | 264 |

These medians cover 31 steps per case on a shared RTX PRO 4000
Blackwell under Windows. The timings include contention from other
jobs. No extra transfer appeared with the option. D1 downloaded 54
status records and 27 single-precision values. D3 downloaded 51
status records and 21 values. Each uploaded eight bytes. The largest
host transfer was 24 bytes. The other three copies stayed on device.

A newly compensated population needs three Float64 arrays per axis
on device and one per axis on disk. The raw D3 record grew from
731,339 to 1,124,672 bytes. One D3 raw read on 6.4.1 and one archive
read on 6.6.0 cost 1.80 and 1.55 times the unmodified reads.
In 31 alternating reads after a warmup the ratios were
[1.19 raw and 1.30 archive](restore88641.txt) on 6.4.1 and
[1.09 raw and 1.33 archive](restore886.txt) on 6.6.0. The separate
costs include validating and transferring the new arrays.

## Reproduction

Run Julia 1.13.5 outside MPI with one Julia and BLAS thread, scalar
device indexing disabled, `--startup-file=no --threads=1,0 --gcthreads=1`
and a 1100M to 1150M heap hint. Use projects resolving this checkout
and the indicated CUDA version. From this directory run `sound.jl`
in each project. Run `transport.jl write DIR` and `restore.jl DIR` with
the writer's project. In another process use `transport.jl read DIR`
with the other runtime. Repeat with a fresh directory and roles reversed.
Run `test/runtests.jl device/cuda_cartesian_coordinates` from the
repository root for the 80 integration checks.
