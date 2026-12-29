# Float32 flights near a rounding boundary

The five [neutral tracers](flight.jl) move independently on a
periodic box of width eight. Every coordinate uses the same
Float32 duration h = 65281 × 2⁻²².

* With velocity 257 the exact increment is 4 + 2⁻²². From zero
  it is a tie and rounds to four. From 2⁻⁷⁰ the endpoint must be
  the next Float32 above four. A single Float64 sum lost the
  opening position and therefore chose the wrong neighbor.
* A flight from four with velocity 2⁻⁶⁴ should leave a positive
  remainder h × 2⁻⁶⁴. It vanished from the old sum.
* Replacing a stationary marker's remainder at four with
  `nextfloat(2.0^-22)` moves the represented pair beyond its
  rounding interval. Adding the words in Float64 rounded it back
  onto the tie. Restore accepted this file and changed the state.

The device now retains the two addition errors when the high and
low words stall, the low word is lost, or the result reaches a
rounding boundary. Other displacements keep their original operation
order for replay. The CPU and CUDA validators compare the magnitude
of the low word to half the spacing on that side of the coordinate,
allowing equality only for an even significand. At the seam a
negative low word is relative to the period.

## Physical NVIDIA checks

All rows ran outside MPI on one RTX PRO 4000 Blackwell with Julia
1.13.5, Windows and driver 596.36. The original 24 failures on
each runtime comprise six positions, twelve remainders, three
missing exceptions and three changed destinations.

| Study | CUDA.jl 6.4.1 | CUDA.jl 6.6.0 |
| --- | ---: | ---: |
| Before, D1–3 | [42/66](r394original641.txt) | [42/66](r394original6.txt) |
| Corrected, D1–3 | [66/66](r394fixed641.txt) | [66/66](r394fixed6.txt) |
| Independent translations | [4/4](r394sweep641.txt) | [4/4](r394sweep6.txt) |
| Electrostatic, hybrid coordinates and implicit EM | [10,741/10,741](r394test641.txt) | [10,741/10,741](r394test6.txt) |
| Earlier proper-velocity histories | [96/96](r394read641.txt) | [96/96](r394read6.txt) |

The [device sweep](sweep.jl) advances 100,000 particles for four
independent translations each, including immediate reversals.
It compares each result against rational arithmetic on the last
stored pair, the velocity, duration and width. Of the 400,000
translations, 199,170 spanned at least one period and 18,858 ended
at zero with a negative remainder. Both versions had zero wrong
coordinates and zero invalid pairs. This tests the arithmetic
helper. Public steppers retain their own range and resolution
checks. No general claim is made about exact low words.

Both readers recovered the state and continued from the 48
ordinary raw and archive files from the [earlier proper-velocity
study](../../cuda_cartesian_proper_2026_12_27/README.md).
A previously accepted invalid remainder or inconsistent endpoint
can fail validation. The schemas have not changed. The [CPU
coordinate tests](r396cpu.txt) passed 63 assertions. The combined
coordinate and annulus candidate passed [26 JET checks](r396jet.txt)
with no package reports.

## Reproduction

Use fresh Julia processes with `--startup-file=no --threads=1,0
-O1 --check-bounds=yes`, one BLAS thread and a project for the
tested checkout and CUDA.jl version. Run from the package root.
The negative control used `c056b93f` with the D1 Fourier projection
from `6f1ed9a2`. The revised device build used `c56fec97` plus the
four source and regression files from this change.

1. Run `flight.jl` on both builds. The control exits with code 1.
   Run `sweep.jl` on the revised build.
2. Run `test/runtests.jl device/cuda_electrostatic_cartesian.jl
   device/cuda_cartesian_coordinates.jl device/cuda_implicit_em.jl`
   on the revised build.
3. Use the earlier [writer](../../cuda_cartesian_proper_2026_12_27/coupled.jl)
   with `write` and a fresh directory on 6.4.1. In a new process
   on each version run the same driver with `read` and that directory.
