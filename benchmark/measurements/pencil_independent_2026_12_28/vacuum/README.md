# Vacuum Maxwell inverse at separated field scales

The packed inverse computes Fourier transforms of E + i r B, with
r = c Bscale / Escale. A strong magnetic mode in quadrature can
erase the electric component at the two opposite frequencies.
The [FFTW control](packaudit.txt) and [solver baseline](baseline.txt)
reproduce the loss on a three-cell wave. An overflowing ratio also
formed infinity times zero for a zero-weight tracer in a uniform
guide field. The step failed before any physical field change.

The [inverse derivation](PROOF.md) separates the even field response
from the two odd cross products. The solver uses separate spectra
when r is outside [√ε, 1/√ε] or the represented wave parameters
are extreme. Three additional local complex arrays belong to that
solve. A further [underflow test](underflow.txt) found that even
for normal r, computing h c k / 2 first can lose a cross term.
The errors were 0.04087 and 0.90690 when the product rounded to
the least subnormal value or to zero. The exceptional mode now
uses exact fractions of the original factors before rounding.

* The [serial repeat](vac126serial.txt) reduced the lost-mode
  absolute error from 1 to 2.63 × 10⁻¹⁹ or less. The tracer
  reached (0.6, −0.8, 0) at both wave speeds with zero reported
  velocity residual.
* The [two-rank test](full_pencils.txt) gave underflow errors
  at most 2.02 × 10⁻¹⁶ in Float64 and zero in Float32. The
  [first tracer test](extremes.txt) asked for agreement within
  256ε while allowing the default √ε solve tolerance. Its Float64
  endpoint missed that requirement. The retained test requests
  an absolute nonlinear tolerance of 64ε and still requires 256ε
  endpoint agreement.
* On 3×5×5 pencils, median rank maxima over 11 warmed applications
  were 26.5 µs and 48,320 bytes for the packed path, 50.3 µs and
  96,608 bytes for separate transforms, and 149.8 µs and 244,056
  bytes for the extreme underflow case. These measurements use
  different parameters and exclude setup. The change buys accuracy
  at additional cost where the packed transform loses information.

## Coupled controls and package checks

The retained Julia files were tested over `3ae52034`. The separate
investigation of the same five files used `342f977d`.
[planes.py](planes.py) constructs one mobile lattice per species
in each x-z plane. The transverse velocities, fields and charge
vary along y. The reference builds the Fourier derivative directly,
uses the longitudinal current correction and solves for the
self-consistent midpoint. The [independent RK4 repeat](new_planes.txt)
changed the trajectory by at most 6.18 × 10⁻¹¹.

The [serial run](vac126serial.txt) passed 404 checks. A
[two-rank repeat](vac126mpi2.txt) passed 446 per rank including
42 traveling-wave checks. The fine time pair gave orders 2.001,
1.950, 2.018 and 1.948 for position, velocity, E and B respectively
on this fixed grid. Maximum normalized traveling-wave errors over
the three speeds were 5.69 × 10⁻⁵ or less in Float32 and 1.00 × 10⁻¹⁵
or less in Float64. The [Julia checks](coupled.jl) include raw
and projected currents, Gauss, both field equations, particle
motion, work, ownership and refused solves.

| Run | Package assertions | [Uniform plasma](../homogeneous/README.md) |
| --- | ---: | ---: |
| [Serial](vac125serial.txt) | 882 | [178](vac125dense.txt) |
| [2 ranks](vac125mpi2.txt) | 1,216 | 54 per rank |
| [4 ranks](vac125mpi4.txt) | 2,230 | 54 per rank |
| [8 ranks](vac125mpi8.txt) | 4,258 | 54 per rank |

The MPI package counts sum the separate rank reports. All runs
used one workstation. Device preconditioners, multiple nodes and
general backward-error bounds remain outside these controls.

## Reproduction

Use a clean working directory. Set Julia, FFTW and BLAS to one
thread per rank. Run Julia 1.13.5 with `--startup-file=no -O1
--check-bounds=yes` and a project containing the checkout, MPI,
PencilArrays, PencilFFTs and FFTW. Use the absolute script paths
in this directory.

1. Run `python planes.py` once. The generated plane files in the
   working directory were identical in both investigations.
2. Run `serial.jl` and then `endtoend.jl` under two MPI ranks.
   The latter covers both the charged planes and vacuum waves.
3. Run `underflow.jl` with two ranks. For the additional cost
   samples follow it in the same processes with
   `include("measure_vacuum.jl")` using the script's absolute path.
   [packaudit.py](packaudit.py) uses the Windows FFTW libraries
   installed in the local Julia artifact directory.
4. Use the selector `models/implicit_em` for `test/runtests.jl`.
   Run the MPI test `mpi/pencil_implicit_empic` with the repository
   test support at 2, 4 and 8 ranks. Repeat the homogeneous controls
   at the same rank counts.
