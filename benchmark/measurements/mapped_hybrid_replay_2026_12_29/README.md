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

## Uniform magnetic fields on the shear grid

In a uniform axial field the only nonzero magnetic flux is constant.
In the parent solve, an FFT of that constant could give a small residual
at a nonzero mode. That same mode supplied the entire relative scale.
Tightening or enlarging a relative allowance cannot recover the
mathematical derivative of a constant.

Each magnetic component now subtracts an eligible constant along its
own derivative axis before computing divergence. For curls the constant
can depend on the component axis and is subtracted on transverse planes.
The pressure gradient uses a single constant. In all three operations
the subtraction is exact on the selected inputs. A one-spacing
longitudinal change must still fail the original divergence gate. The
magnetic flux and the physical fields remain available at their original
levels. A trial with only the divergence correction still produced a
false Faraday update in uniform fields, so the tests also follow an
actual step.

The [writer](r629write.txt) at `6ac2efb9` used schema 2 in both
precisions, with its explicit 1024ε absolute allowance to create
the historical seven-cell case. The new reader verifies that report
with the former operators before migrating it. On Julia 1.13.6 the
[driver](shear.jl) passed [240 checks](r629center.txt) with only
the derivative and restart changes. It includes raw and archive
continuation, rejection of an altered old report, 12 axial lengths
and three guide orientations on five additional grids per precision.
All uniform-field checks apart from the migration fixtures use the
default tolerances. The [registered group](r629test.txt) passed
1,637 checks.

A separate Julia 1.13.5 run on the combined changes also reran the
[Hall wave](../../sheared_hall_wave.jl). The [measured orders](a251wave.txt)
were 3.9998–4.0017 in time for fields, velocity and position, and
1.8879 and 1.9407 against the continuum limit. This run preceded a
whitespace change to the field operators.

Run the same script with the two projects from their corresponding
checkout roots and an absolute directory shared by both processes.
The first command uses the current driver and the earlier package.

```sh
julia +1.13.6 --startup-file=no --threads=1,0 --compiled-modules=existing --project="$OLD" -O1 --check-bounds=yes --heap-size-hint=1500M "$DRIVER" old "$FILES"
julia +1.13.6 --startup-file=no --threads=1,0 --compiled-modules=existing --project="$NEW" -O1 --check-bounds=yes --heap-size-hint=1500M "$DRIVER" center "$FILES"
julia +1.13.6 --startup-file=no --threads=1,0 --compiled-modules=existing --project="$NEW" -O1 --check-bounds=yes --heap-size-hint=1500M test/runtests.jl models/sheared_hybrid
```
