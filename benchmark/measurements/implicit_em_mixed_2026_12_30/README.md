# Moving charges in a three-dimensional implicit field solve

This periodic test uses a 3 × 5 × 5 grid with spacings 1/2, 3/4
and 1. Every starting point has a mobile negative charge, a fixed
positive charge and a mobile double charge. Their weighted sum starts
at zero. The mobile populations cross seams in a nonuniform field
and feel the coupled Lorentz force. The middle population must stay
fixed. The distributed tests also require a change of pencil owner.
CIC, TSC and PCS each run through intervals 3/16, 1/8 and 1/4.
After the second interval each run restores into another instance
and compares histories before and after continuing.

## Separate references

[Dense matrices](mixed.py) and a velocity fixed point give a reference
for each implicit substep. The reference is generated before running
Julia. An [independent check](verify_binary.py) uses a separate
cardinal scatter and Fourier calculation to verify the coupled
equations, both currents, continuity, Gauss, divergence, positions,
velocities and five energy and work terms. The largest defects were
[2.24 × 10⁻¹⁵ over 27 states](r819audit.txt) and
[5.01 × 10⁻¹⁵ or less over 108 states](r827verify_binary.txt)
against a limit of 5.685 × 10⁻¹⁴ or less.

| Execution | One and two substeps | Four and eight substeps | Max state error | Max work error |
| --- | ---: | ---: | ---: | ---: |
| Serial | [637](r819cpu.txt) | [2,527](r827cpu.txt) | 2.77 × 10⁻¹² | 8.14 × 10⁻¹⁴ |
| Two MPI ranks | [650](r819mixed2.txt) | [650](r827two.txt) | 2.76 × 10⁻¹² | 5.40 × 10⁻¹⁴ |
| Four MPI ranks | [1,084](r819mixed4.txt) | [1,084](r827four.txt) | 2.76 × 10⁻¹² | 5.39 × 10⁻¹⁴ |
| CUDA.jl 6.4.1 | [409](r825mixed641.txt) | [409](r827mixed641.txt) | 2.61 × 10⁻¹⁴ | 3.12 × 10⁻¹⁶ |
| CUDA.jl 6.6.0 | [409](r825mixed6.txt) | [409](r827mixed6.txt) | 2.61 × 10⁻¹⁴ | 3.12 × 10⁻¹⁶ |

The columns of counts are passing assertions, summed over ranks for
MPI. The single-threaded serial driver checks every substep. MPI
and GPU calls use internal subcycles and check all 36 published
endpoints per configuration. The limits on state and work are 128
times the nonlinear tolerance of 10⁻¹² on CPU or 64 machine epsilons
on CUDA. Every raw continuity defect exceeded 0.000363 and every
work correction had the reference sign. The corrected continuity
and Gauss errors must be at most 256 machine epsilons. See
[the recomputed maxima](r852compare.txt).

## Temporal order at fixed loading and mesh

The [time-continuous reference](mixed_time.py) advances the same
spatial discretization by RK4, imposing Gauss at every stage.
Halving its interval from 64 to 128 steps changed each output by
less than 1% of the finer implicit error. The [measured orders](r827mixed_time.txt)
use log₂ of successive ratios of final infinity-norm errors.

| Shape | E, 1→2 | B, 1→2 | E, 4→8 | B, 4→8 |
| --- | ---: | ---: | ---: | ---: |
| CIC | 1.5090 | 1.5570 | 1.9641 | 1.9747 |
| TSC | 1.5342 | 1.5510 | 1.9648 | 1.9715 |
| PCS | 1.5473 | 1.5487 | 1.9649 | 1.9709 |

The coarse field orders miss the 1.8 to 2.2 band. The coarse CIC
charge order is only 0.9004. All six finer field orders meet that
band, including the reported reference and solver perturbations.
This study covers Float64 on one machine. It does not measure
spatial convergence, particle noise or inter-node scaling.

## Reproduction

Copy these drivers to a writable directory and run
`python -B mixed.py`, `python -B verify_binary.py`,
`python -B fine_case.py`, `python -B verify_binary.py fine`
and `python -B mixed_time.py fine` with NumPy. These commands
generate the two binary references next to the drivers.
Run `python -B summarize.py` in this folder to check the recorded logs.

Use `julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes mixed.jl cpu 0 0`
and repeat with the last argument `fine`. Set one BLAS thread.
Use `mpi` with MPI, PencilArrays and PencilFFTs under
`mpiexec -n 2` or `mpiexec -n 4`, or `cuda` outside MPI with
a pinned CUDA environment. The tests used Julia 1.13.6 on CPU and
Julia 1.13.5 on one RTX PRO 4000 Blackwell with driver 596.36.
The solver snapshots were based on `675a877f` with the RF impulse
check from `86baf2a2`. The [first GPU launch](r823mixed641.txt)
failed to locate the package before its project copy was ready.
The measurements use fresh processes after that copy finished.
