# Uniform offsets in the CUDA implicit constraint checks

For a point perturbation δ on n odd unit cells the peak divergence
is |δ| π / [n sin(π/n)]. With Ey = 120 and one sample five spacings
lower, [CUDA.jl 6.4.1](cuda641.txt) and [6.6.0](cuda66.txt) admitted
and restored a constraint violation at 1.267 times the default limit.
Centering the initial field alone left [positive-duration errors](obliquestrict.txt).
On a 3 × 5 × 3 vacuum wave, direct differentiation gave 6.793 × 10⁻¹⁴,
the solver reported 4.396 × 10⁻¹⁴ and the limit was 5.684 × 10⁻¹⁴.

At zero duration six otherwise duplicate transform inputs hold the
component minus its first value. All nodes must satisfy the exact
subtraction criterion. On a positive step the existing axis mask also
identifies nearly uniform endpoint components varying along their own
axis. The sign bit of the completed velocity maximum requests the
second check. Its magnitude still gates the velocity. An affected step
requires one extra batched transform pair and one 72-byte status read.
If both checks pass, preserve the earlier report for restart. A failed
centered check rejects the endpoint. Maxwell and continuity have their
own gates. The current transform has not changed.

## Independent physical results

The [6.4.1](allpositive641.txt) and [6.6.0](allpositive66.txt) runs
on the RTX PRO 4000 Blackwell each passed 3,053 spectral integration
assertions, 46 oscillator and seam checks and 14,328 wave assertions.
For each version the combined candidate repeated the following.

* The [first](r429pulse641.txt) and [second](r429pulse6.txt) runtime
  rejected all 508 invalid initial pulses across two axes and two
  precisions.
* Each [oblique](r429oblique641.txt) [wave sweep](r429oblique6.txt)
  covered 1,300 fixed and 1,300 variable steps. Each policy admitted
  732 and refused 568, matching direct differentiation in all trials.
  The correction recovered 378 valid endpoints and rejected five
  previously admissible violations per policy. The 354 valid states
  already within the old gate retained identical reports.

The [older writer](costbase.txt) used CUDA.jl 6.6.0. Separate
[6.6.0](costcandidate.txt) and [6.4.1](crossextra641.txt) processes
read both raw states successfully. The candidate also passed 226
flag and residual-gate assertions and 190 operator checks per build.
The [cost comparison](comparison.txt) uses nine synchronized samples
after three warmups. Host allocation per step on 6.6.0 was unchanged
at 77,535 bytes on the oscillator and rose from 55,375 to 58,447 bytes
on the oblique wave. The largest median time ratio was 1.425 on
oscillator restore. Shared-host timing ranges overlap substantially.

## Reproduction

Use Julia 1.13.5 in a separate physical CUDA project per version,
outside MPI, with scalar indexing off, one Julia and BLAS thread,
startup disabled, -O1 and bounds checks. Run from each source root
using absolute script paths. The independent control was `b89dbc31`.
The combined candidate added the constraint and scoped coordinate
changes to `d0a589bf` with concurrent CPU changes.

* Run [initial.jl](initial.jl) and [oblique.jl](oblique.jl). The
  former asserts rejection and thus fails on the old solver.
  [obliquestrict.jl](obliquestrict.jl) searches for violations after
  only the initial check changed. Run [checkflags.jl](checkflags.jl)
  on the final solver.
* Run [devicecost.jl](devicecost.jl) with `before DIR` on the
  control and `after DIR` on each candidate, using a shared scratch
  directory. The saved driver makes the paths explicit. Run
  [compare.py](compare.py) to reproduce the comparison of 6.6.0 logs.
