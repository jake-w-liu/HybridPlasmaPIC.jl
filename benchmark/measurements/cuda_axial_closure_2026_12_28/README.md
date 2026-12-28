# Axial CGL force and continuation

The [baseline](baseline91.txt) lost the D1 force at the origin on
four nodes with density (1, 2, 1, 1) and principal coefficients (2⁶⁰, 1).
An axial field gives 7π/4. Tilting by 2⁻³⁰ gives approximately 2π.
The calculation uses 256-bit pressures and the odd derivative on
four points. Both serial and specialized device forces returned zero.
The baseline also demonstrates overwrites with unreplayable histories.

The specialized correction in `eae7b90a` recovers the pressure, checks
history before replacement and bounds the explicit RK4 opening time.
The corresponding serial change in `9357d12a` covers every active
direction. With B = (1, 0.125, 2⁻⁶⁰⁰), the first correction in CUDA
rejected a representable state. One term underflows while the sum and
the off-diagonal stresses are normal. The incremental fix retries a
failed individual product with the two-component radius. A lost
combined correction still rejects. Representable individual products
retain the previous arithmetic for policy 2 restarts.

## Measurements

All processes used Julia 1.13.5, SpectralOperators 0.1.10, one Julia
thread, one BLAS thread and a 1100M heap hint. The CUDA processes ran
on the shared RTX PRO 4000 Blackwell outside MPI. Private copies of
the relevant sources began at `1900be94`. Runs overlapped.

* [Old serial writer](cpuold.txt) and [new reader](cpureread.txt)
  passed 36 and 144 checks on 12 schema 4 collisional states plus
  489 adjacent checks. Both raw and archived restores preserved all
  recorded data including RNG. A later corrected force can change
  future dynamics.
* [6.4.1](suite641a.txt) and [6.6.0](suite6c.txt) passed 1,646 and
  1,852 checks before the radius retry. The second includes drag and
  CAM-CL checks added during the review. The latter also records the
  failed tiny tilt probe that led to the retry.
* With the retry, [6.4.1](axischeck641.txt) and [6.6.0](axischeck6b.txt)
  each passed 659 focused checks including earlier policy 2 files,
  pressure, charge drag, CAM-CL and legacy continuation. The serial
  extremes cover 2¹²⁴ and 2¹⁰²⁰, D1–3 and both storage precisions.
  Some tests recur across processes. Counts are per process.
* Acoustic orders measured 1.911–1.998 in space and 1.923–2.002
  in time. Alternating heat modes gave 4.016–4.080. The two-ion
  relative drift has decay exponent 3/16 from accelerations of
  −1/8 and +1/16 times the relative velocity. Observed orders were
  2.041–2.082. Sampled kinetic energy decreased and total ion
  momentum was preserved.

The device stage timings below are paired medians in milliseconds
for 15 pairs before the radius retry. Reported numbers include
synchronization. Axial fields avoid the transverse derivatives.
Small nonzero tilts require an extra derivative. The two 60-step
resource probes retained the device pointers under test.

| CUDA.jl | Tilt | Old | Principal |
| --- | ---: | ---: | ---: |
| 6.4.1 | 0 | 1.512 | 1.188 |
| 6.4.1 | 1/16 | 1.416 | 1.495 |
| 6.4.1 | 3/4 | 1.672 | 2.361 |
| 6.6.0 | 0 | 1.588 | 1.211 |
| 6.6.0 | 1/16 | 1.611 | 1.953 |
| 6.6.0 | 3/4 | 1.746 | 1.796 |

## Reference and setup failures

[Six acoustic comparisons](suite6b.txt) against the
[initial reference](science91-initial-reference.jl) failed. For
centered TSC, set C = 3/4 + cos(dx)/4. A weight modulation gives
initial density amplitude C. Gathering gives acceleration C/4
per unit density, but differentiating the deposited displaced shape
gives −sin(dx)/dx. Thus ω² = C sin(dx)/(4 dx). Velocity amplitude
still includes both C factors. The [corrected reference](science91.jl)
keeps the original thresholds. The [first setup](suite6a.txt)
omitted a test support file. The [isolated runner](axischeck6.txt)
initially omitted Serialization. Both were corrected in the harness.

## Reproduction

Use a writable copy of this folder as the working directory. Place
the old checkout in `orig91` and the checkout under test in `src91`.
Set the Julia project to a pinned environment referencing that
checkout. In separate processes run `julia --startup-file=no cpu91.jl`
with HPIC_DRIVER set first to cpuold and then to cpureread.

For device runs use `julia --startup-file=no load91.jl` with
HPIC_DRIVER selecting one of the following scripts without its .jl
extension. In src91 run probe91 at `1900be94` with CUDA.jl 6.4.1 to
prepare policy 1 records. Run policy91 on `9357d12a` for a policy 2
control. Keep these files while switching src91 to the corrected
checkout. Run suite91 and axischeck91 separately on both builds.
The current suite includes the later regressions and extra probes.
Scratch paths in the logs are abbreviated. Staging scripts were
formatted for publication.
