# Midpoint Ampère checks on moving charge pairs

## Periodic Yee edges

Place opposite unit charges at the same point, both moving at 0.5
in the third direction. All fields and current cancel. Change only
the third current component to alternate between +1 and −1 in x.
It has zero divergence, mean and electric work. Its Ampère defect
is 1/4 on a step of length 1/4. The reported defect is exactly zero.

Run `julia --startup-file=no --compiled-modules=existing --threads=1,0 -O1 --check-bounds=yes yee.jl before`
in an environment developed against the prior source. Use `after`
with the fix. These runs used Julia 1.13.6 on Windows with one BLAS
thread. The earlier tree was based on `675a877f` with the RF impulse
check. The patched tree included the adaptive remesh changes from
`ef19ecb5`. The Yee change is isolated to initial-iterate validation.

* [Before](r821before.txt), 248 checks reproduced acceptance of the
  edits and exercised the valid controls. This includes single-orbit
  raw loads. Subcycled raw loads already had separate replay.
* [After](r821after.txt), 328 checks cover 2D and 3D, Float32 and
  Float64, both kinematic laws and one or two subcycles. Diagnostics,
  advance, writing and single-orbit restore reject the edit. A failed
  save preserves the previous file. Both raw and archived unmodified
  states continue with matching orbits and positions.
* The [registered implicit EM and Yee tests](r821yee.txt) passed
  3,696 assertions. Use `test/runtests.jl models/implicit_em.jl models/implicit_yee_em.jl`
  in the test environment.

The bound in the [solver guide](../../../../docs/IMPLICIT_YEE_EM.md)
uses both Faraday rows to account for the difference between the
midpoint and final B. Run `python -B ampere_oracle.py` for the
[independent rational calculation](r827ampere_oracle.txt). Of 96
algebraic cases, 31 require the magnetic term. The calculation also
tests a current canceled by the curl. This is a necessary condition
on periodic initial iterates. It does not reconstruct every orbit.
