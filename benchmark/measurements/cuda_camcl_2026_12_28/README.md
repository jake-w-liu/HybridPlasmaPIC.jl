# Resident CAM-CL on the RTX PRO 4000

## Original D1 solver

[The D1 checks](line.jl) ran on Julia 1.13.5 outside MPI, with
`--startup-file=no --threads=1,0 -O1 --check-bounds=yes` and one
OpenBLAS thread. Both [CUDA.jl 6.4.1](lg177641.txt) and
[6.6.0](lg1776.txt) passed 40 checks on the original line solver and
the RK4 control. The later Cartesian implementation expands both files.

1. Particles streaming along a uniform magnetic field with speeds one
   and one sixteenth require no Boris impulse. The batch guard was
   insufficient to certify the mixed population. Checking the individual
   rows recovers the exact stationary fields and velocities.
2. With two subdivisions the represented half subdivision for
   `prevfloat(4floatmin(T))` rounds up to the smallest normal number.
   At the next snapshot the former lower bound excluded this accepted
   initial interval. Replay of the smallest legal duration admits the
   opening and still rejects its predecessor.
3. The pair average of `nextfloat(floatmin(T))` and `-floatmin(T)`
   rounds to zero despite incomplete cancellation. The magnetic output
   rejects that case in both orders of sign. Exact cancellation and a
   mean of two maximum finite values remain representable.
