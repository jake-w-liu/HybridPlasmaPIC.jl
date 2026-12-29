# P19 verification on mapped grids

An independent check at `930d6356` and a [local repeat](r619probe.txt)
found three failures outside the earlier wave, manufactured field and
wall controls. The repeat ran on Julia 1.13.5 in a private tree with
the same shear, annulus and ToroidalGrid sources. The [probe](probe.jl)
reports observed outcomes, including invalid admissions. Its zero exit
means that the data collection ran to completion.

## Shear

* On a 3 × 3 × n periodic mesh an exactly constant axial flux has
  zero divergence. Both Float32 and Float64 rejected initialization
  for n = 7, 11, 13, 17, 21, 23 and 31 under the default tolerances.
  A diagnostic run with an absolute allowance showed a constant third
  flux component and a nonzero numerical derivative. Only the default
  settings count toward acceptance.
* A zero-weight tracer sharing its first coordinate with the metric,
  a wave vector or the full wave-number vector overwrote that array
  when initialization wrapped negative coordinates. All six combinations
  were admitted. In a separate control, zeroing the metric after
  initialization changed the first field component in a nearly
  stationary uniform solution on the next accepted step.

## Annulus

The saved endpoint divergence was replaced by its tolerance. Where
a second copy existed in the step report it was changed consistently.
Both precisions admitted the altered value at steps zero and one, and
wrote it to a new archive. In Float64 an exact zero became 1.0481 × 10⁻⁸.
The source allowance and the observed divergence are separate quantities.

## Reproduction

Use the parent sources with a Julia 1.13 project pointing to the checkout
and one BLAS thread. Run from the repository root.

```sh
julia --project="$PROJECT" --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --heap-size-hint=1500M benchmark/measurements/mapped_hybrid_replay_2026_12_29/probe.jl
```

The diagnostic also varies the major radius of a solid torus. At large
aspect ratio Cartesian coordinates in Float32 lose the smaller radial
offsets. The two wall refusals in that sweep are recorded separately
and are outside the three findings above.

## Annular endpoint verification

With only the annular change on `a7732c4a`, the reader compares both
saved scalars to the divergence calculation on the recovered flux.
A copy of the report can agree with a changed residual even when the
actual field gives a different value. No admission threshold changed.
Exact agreement requires a compatible FFT environment.

The [replay driver](annulus.jl) checks both precisions before and after
a step. It tests raw and archive restore, a live step, diagnostics,
preservation of an existing file and successful reuse after repair.
All [60 checks](r627annulus.txt) passed with Julia 1.13.6. The
[two registered restart groups](r627neighbors.txt) passed 312 checks.
These were single-thread checks, including one BLAS thread.

```sh
julia +1.13.6 --project="$PROJECT" --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --heap-size-hint=1500M benchmark/measurements/mapped_hybrid_replay_2026_12_29/annulus.jl
julia +1.13.6 --project="$PROJECT" --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --heap-size-hint=1500M test/runtests.jl models/toroidal_annulus_hybrid_restart models/toroidal_annulus_hybrid_wall_restart
```
