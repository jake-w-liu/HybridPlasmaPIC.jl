# Ionization that a surviving primary could not have escaped

An unreacted electron retains its incident velocity. If that
velocity forces a hit, a recorded birth must account for this
primary. The converse fails when an ionizing electron cools below
threshold. Each forced hit needs a distinct pair at the same
position and weight, in storage order. For products the recorded
cooled velocity must also match. With a single gas birth the recoil
determines the incoming momentum.

## Public reader tests

* With a unit volume, step 1/16, inventory 8, cross section 2²⁰,
  binding energy 1/8 and transverse speed 2 the represented
  probability is one. The [control](r397prior.txt) accepted 48
  inconsistent raw and archive histories with zero or too few
  births. These include stationary, moving and two-stream targets,
  scalar and tabulated areas and both scalar types.
* With ballistic products, one donor remains available throughout
  the step and another cools a primary from 5/8 to 3/8. A primary
  elsewhere with speed one cannot account for that birth. The
  [control](r397product.txt) accepted 12 more contradictory records
  in the homogeneous, cell-local and residence models.

All 60 files replaced the destination on the control. On the
[revised readers](r397verify.txt) all 60 raised the expected error
and preserved every saved value. The 120 assertions were followed
by 68 checks of late exhaustion and 7,081 package assertions. A
near-certain gas hit still permits escape at optical depth 37 with
the largest possible Float64 draw.

This check is necessary. Testing the forced rows separately from the
complete sequence cannot establish a common assignment at repeated
sites. A [subsequent change](ordered/README.md) requires a single
assignment for all these constraints. Untagged subnormal rates require certainty under both
interpretations. Legacy records omit some incident velocities and
primary IDs.

## Reproduction

Use Julia 1.13.5, one Julia compute thread, one BLAS thread, one
FFTW thread, `--startup-file=no --threads=1,0 -O1 --check-bounds=yes`
and a 1,300 MB heap hint. Run each script in a fresh process at the
root of the source tree, with a project pointing at that tree.
Run [probe.jl](probe.jl) and [product.jl](product.jl) without
arguments on the control at `c56fec97`. Run [retake.jl](retake.jl)
on the revised code, based on `b7f9d350`. The retake includes
both probes with `check`, the [late exhaustion study](../late.jl)
and the adjacent collision, source, paired EMPIC and electrostatic
tests. The pre-change assertions require the old erroneous acceptance
to reproduce. The post-change assertions require refusal.
