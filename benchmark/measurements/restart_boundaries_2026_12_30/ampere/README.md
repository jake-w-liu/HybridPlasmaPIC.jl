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

## Spectral fields and pencils

For a neutral pair moving together, insert a constant unit current
in both raw and corrected arrays in the direction of motion. It does
no work at zero field, leaves the longitudinal correction unchanged
and has zero divergence. With no Newton update and zero fields at
both ends, the electric residual is the maximum absolute corrected
current times the last interval divided by the scale, rounded once.
The edit requires 1/4 or 1/8 here, yet the original report records zero.
Erasing a real nonzero current on a short interval also fails the equality.

Use the same Julia options as above and `spectral.jl cpu before` or
`spectral.jl cpu after`. For pencils use `mpiexec -n 2` before Julia,
a test environment with MPI, PencilArrays and PencilFFTs and
`spectral.jl mpi before` or `spectral.jl mpi after`. The earlier
source is the one used above. The revised source included both
Ampère checks on top of `c39a92d7`. All ranks ran on this workstation.

| Configuration | Reproduced old behavior | Revised checks |
| --- | ---: | ---: |
| Serial 1D–3D | [198](r826prior.txt) | [252](r826after.txt) |
| Two ranks in 3D, per rank | [108](r826mpiprior.txt) | [144](r826mpiafter.txt) |

These cover Float32 and Float64 with CIC, TSC and PCS. The two-rank
runs include one and two fast steps. The [registered serial suites](r826physics.txt)
passed 3,707 checks. The [four-rank implicit test](r826mpitests.txt)
passed 9,008 in aggregate. That test edits a single empty pencil and
requires all ranks to refuse the save, keep the manifest unchanged,
restore and continue. The existing bitwise OR reduction also carries
the field and residual flags. Run `python -B spectral_flags.py` to
[check the combined decisions](r827spectral_flags.txt) independently.

## Electric work at two zero-energy boundaries

A nonzero transverse current is possible when a short step accepts
the opening iterate. With strictly positive energy weights and zero
field energy at both endpoints, the electric midpoint and its
particle gather vanish. Particle, raw and corrected electric work
must each be zero. With no Newton update the velocity and Faraday
residuals must be zero as well.

Run [fieldwork.jl](fieldwork.jl) with `before` on `31d752de`
and `after` on the revised tree using the serial options above.
[Before](r849prior.txt), the previous behavior was reproduced with
21 checks. A scratch archive lacked the guide needed to apply the
patch. On that unchanged source, [12 assertions failed](r849after.txt)
when the new behavior was required, while the [old suite](r849test.txt)
passed. With the source and test changes applied, [21 passed](r850after.txt).
These include a unit particle work edit with canceling defects
and much smaller spurious grid work inside the generic rounding bound.
The [serial implicit EM suite](r850test.txt) passed 2,676 assertions
and [four ranks](r850four.txt) passed 9,032 in aggregate.
