# A weak force on a heavy streaming population

The spectral implicit solver can meet its absolute velocity tolerance
while a small, representable impulse has the wrong sign. In the shifted
three-plane case below the electric field is negative everywhere.
Correcting only the Maxwell rows left a positive increment of 3.5
Float32 epsilons on nine markers. The reconstructed Boris kick on that
plane was −4 epsilons. The velocity residual of 7.5 epsilons met the
specified absolute tolerance of 128 epsilons.

The solver now checks the proposed correction after the first vacuum
refinement. When the predicted rows already meet tolerance but the
direction vanishes or reverses a nonzero kick on a still unchanged
streaming component, it can try the Boris correction. It keeps that
retry only if the verified linear residual matches or improves upon
the first refinement. Up to three further field corrections use the
same linear budget. All ranks participate in the decision. The original
nonlinear, constraint and work checks still apply.

## Reproduction and acceptance

The [scan](scan.jl) uses three periodic planes with unit spacing,
a neutral pair at each node and one mobile population. The weights
are W, w and W. Mobile speeds are +1, +1, −1 or all three reversed.
The mass is 4,096 W. The total time step is 6 or 12. It tests both
forcing policies, five large weights, four middle weights, three
cyclic shifts, both velocity signs and three mesh sizes. For purely
axial fields it independently gathers the midpoint force and evaluates
the two represented electric half kicks. Cases with a nonzero transverse
magnetic field are classified separately.

[Before](wk197base.txt) and [after](wk197scan.txt), the solver accepted
1,366 of 1,440 cases. The same 53 linear refusals and 21 backtracking
refusals remained. [The comparison](comparison.txt) shows the following
results with unchanged criteria.

| Observable | Before | After |
| --- | ---: | ---: |
| Purely axial cases with opposite signs | 8 | 0 |
| Purely axial cases with all resolved signs correct | 941 | 949 |
| Cases with a transverse field | 417 | 417 |
| All 147 axial velocities stationary with velocity residual ≥2 eps | 23 | 14 |

The last row is a subset of the transverse cases. Fourteen solutions
still retain every axial velocity with a defect of two to six epsilons.
Twelve other stationary solutions have a much smaller defect. The
[28 two-rank controls](wk197mpi.txt) all accelerate in the expected
direction on both pencil orientations. The [serial suite](wk197serial.txt)
passed 1,138 checks. Distributed suites passed [1,651](mpi2.txt),
[3,099](mpi4.txt) and [5,995](mpi8.txt) rank-local checks.

## Impulse and energy have different resolution limits

[An independent three-plane calculation](energy.jl) solves for the
midpoint velocity perturbations d in 256-bit arithmetic. After removing
integer turns, the endpoint displacement is h d. For the negative
displacements in this sample the closing net charge at plane i is
h (wᵢ dᵢ − wᵢ₊₁ dᵢ₊₁). The mean current is the mean of w (u + d).
The three-point spectral inverse derivative fixes the electric field
from these sources. The calculation checks Gauss's law and equality
of the kinetic change and uncorrected particle work. It also recomputes
the kinetic change of the simulated particles with exact rationals.

| Mesh, W, w, h | Smooth kinetic change | Float32 kinetic change | Float32 particle work | Float64 kinetic change |
| --- | ---: | ---: | ---: | ---: |
| 3³, 4,096, 1, 6 | −16.83783 | +2,728.67 | −21.8392 | −16.83783 |
| 7×7×3, 8,192, 2, 12 | −974.0367 | −31.8125 | −984.149 | Linear refusal |
| 7×7×3, 8,192, 1, 12 | −479.1515 | −7.9531 | −484.214 | −479.1516 |

Values are per unit volume with shift one and default forcing.
[The earlier calculation](wk197early.txt) and [its repeat after the
change](wk197energy.txt) print the kinetic change, particle work, raw
grid work, corrected grid work and field energy change, in that order.
One Float32 epsilon of speed on a heavy plane changes the kinetic
energy density by about 2,731 in the cube. Even the corrected velocity
signs leave a kinetic energy change with the wrong sign there.
The 7×7×3 double-precision refusal at w = 2 occurred in both versions.
High-contrast energy transfer remains unqualified.

## Commands

Use the same scripts on both source trees with absolute paths.
The earlier solver matches `d26b547e`. Use a project resolving the
local package, MPI, PencilArrays, PencilFFTs and FFTW. Use Julia
1.13.5, one Julia and BLAS thread per rank and the options below.

    export OPENBLAS_NUM_THREADS=1
    jl() { julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --heap-size-hint=1G --project="$project" "$@"; }
    jl "$d/scan.jl" "$output"
    jl "$d/energy.jl"
    jl test/runtests.jl models/implicit_em

Set `output` to a different file on each run. After the second run,
compare those two paths and test the two-rank layouts.

    python -B "$d/compare.py" "$before" "$after"
    mpiexec -n 2 julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --heap-size-hint=1G --project="$project" "$d/mpi.jl"
