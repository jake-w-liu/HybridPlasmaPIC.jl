# Current at a stationary toroidal conductor

The [pre-integration checks](contract.md) use one Julia 1.13.5 CPU thread
on the [Windows workstation](../../../docs/NVIDIA_HANDOFF.md).
The [model guide](../../../docs/TOROIDAL_GRID_HYBRID.md) defines the
physical units, the edge and cell maps and the work identity. Gating
tests and development measurements are listed separately. Local user and
checkout paths in diagnostic traces are abbreviated.

The proposal in the original contract writes PᵀDW. The implemented
transfer and the derivation in the model guide use PᵀWD, applying
the taper to the second difference. These operators do not commute.

## Reproduction

Run from the repository root. The project must resolve to the checkout
being tested. The workstation used temporary environments with FFTW 1.10.0,
MPI 0.20.29 and SpectralOperators 0.1.10. Set one OpenBLAS thread and use
these Julia flags on each process.

```sh
julia --startup-file=no -t1 --heap-size-hint=1G --heap-target-increment=256M --gc-sweep-always-full --project=. benchmark/toroidal_grid_hybrid.jl
```

Use a new output directory for each writer. Keep the parent run at
`5cd17e8a` for the original witness and to produce a genuine schema 1 file.
Save the benchmark output above for each revision. The commands below
abbreviate the heap flags. Use the candidate's copy of [modes.jl](modes.jl)
on both versions, changing the project to select the package being tested.
Use absolute paths for the script and old-run directory across checkouts.
The parent fails the new wall checks. Keep its failures.

```sh
# Parent
julia --startup-file=no -t1 --project=. benchmark/measurements/toroidal_grid_2026_12_27/admission/wall_limit.jl
julia --startup-file=no -t1 --project=. benchmark/toroidal_grid_hybrid.jl old-run save
julia --startup-file=no -t1 --project=. benchmark/measurements/toroidal_grid_pec_2026_12_27/modes.jl

# Candidate
julia --startup-file=no -t1 --project=. benchmark/measurements/toroidal_grid_pec_2026_12_27/modes.jl
julia --startup-file=no -t1 --project=. benchmark/measurements/toroidal_grid_pec_2026_12_27/migrate.jl old-run
julia --startup-file=no -t1 --project=. benchmark/measurements/toroidal_grid_pec_2026_12_27/challenges.jl
julia --startup-file=no -t1 --project=. benchmark/toroidal_grid_hybrid.jl new-run save
julia --startup-file=no -t1 --project=. --check-bounds=yes benchmark/toroidal_grid_hybrid.jl new-run load
julia --startup-file=no -t1 --project=. --check-bounds=yes benchmark/measurements/toroidal_grid_pec_2026_12_27/mixed.jl
julia --startup-file=no -t1 --project=. --check-bounds=yes benchmark/measurements/toroidal_grid_2026_12_27/public.jl
julia --startup-file=no -t1 --project=. --check-bounds=yes benchmark/measurements/toroidal_grid_2026_12_27/admission/check.jl
julia --startup-file=no -t1 --project=. --check-bounds=yes benchmark/measurements/toroidal_grid_pec_2026_12_27/compare.jl
julia --startup-file=no -t1 --project=. -O0 --check-bounds=yes test/runtests.jl meshes/curvilinear models/toroidal_hybrid_pic
julia --startup-file=no -t1 --project=. -O0 --check-bounds=yes test/runtests.jl meshes/curvilinear meshes/toroidal fields/toroidal models/toroidal models/sheared initial_conditions/toroidal io/toroidal
```

[compare.jl](compare.jl) checks the saved parent and final logs by default.
Pass two paths to check new benchmark outputs in that order.

## Development cases

The [parent](parent.txt) and [wall limit](parent-wall.txt) reproduced the
half-order error. The [exploratory samples](development.txt) include
unsuccessful transfers. In the following notation D is the unscaled
second difference with odd PEC continuation and P maps interior edge
loads to cell centres. W is a radial taper. Each change to K had its
transpose in the Ampère current.

- The first two sections tried −PᵀWD/4. The centered form used linear
  interpolation with one-sided linear extrapolation at the last centre.
  The backward form extrapolated from the two inner edges throughout.
  A taper on edges instead multiplies Pᵀ on the left. The powers,
  smooth polynomials and trigonometric functions are development inputs.
- The matrix section kept the same operator order and added quadratic
  extrapolation and a virtual boundary value obtained by continuing the
  second difference. The grid section moved the taper inside D. In this
  section and the power section, `exact` uses r/rₙ and `face` uses r/a.
- For each trial after the first section the first two vectors list
  the successive orders of all-cell current, interior current, axis
  current, relative induction and axis induction. The remaining three
  vectors are their errors at n = 4, 8, 16. The flags refer to these
  development screens only.
- The [first integrated version](unscaled-phi.txt) used a cubic taper
  in normalized enclosed volume. The comparison with the missing φ
  area in the [contract](contract.md) motivated the area correction.
  The [linear extrapolation](linear.txt) then missed two wall-order
  checks in the additional modes. At 8 to 16 radial cells the Aφ wall
  order was 1.459 in both precisions.

The [later trials](transfer-trials.txt) test changes to the variable
being extrapolated, the placement of the taper and the difference
coordinate. Each trial used one construction for both components.
The first ten orders are two groups of five in the order above. The
last four are all-cell and wall RMS orders from 8 to 16 for Aφ and
then Aθ. The final three and two error vectors give the respective
errors. `rel` gives induction error for a linear zero at n = 16.
Even the two rows marked `true` had 19.8% and 30.3% error there.

The [selected transfer](../../../docs/TOROIDAL_GRID_HYBRID.md#tangential-current-at-the-conductor)
uses the measures of the two distinct tangential components. The θ term
uses the area difference and bracketing loads, the φ term a radial
difference and the two inner annuli. These correspond to
`area/plateau/centeredvol` and `standard/plateau/backvol` in the
last section. The common taper is 1 − (1 − s)³ in normalized enclosed
volume s. The [first combined run](area.txt) used a 900M heap hint.
The [final run](final.txt) repeats the parent benchmark with a 1G
hint. The [source fingerprints](sources.txt) identify both transfers.

## Field and current

The old transfer gave all-cell current orders of 0.391 and 0.469.
The scaled wall error at n = 32 was 18.841, within 0.31% of the
calculated 18.899 limit. With the new transfer the all-cell orders
were 1.753 and 1.871, and the n = 16 absolute L² error fell from
4.681 to 0.111. The peak error at the first ring increased from
0.0248 to 0.0471. The model guide gives each original observable.

The two extra potentials in [modes.jl](modes.jl) use
ψ = r²(1 − r²/a²)² on n × (4n − 1) × (4n + 1) meshes.
The following Float64 errors at n = 32 are RMS over either the
entire volume or the outer shell, normalized by that volume.

| Potential | All cells, old → new | Wall shell, old → new |
|---|---:|---:|
| Aφ = ψ cos(2φ)/R | 0.20535 → 0.005009 | 0.82714 → 0.012135 |
| Aθ = ψ/r | 0.79930 → 0.019976 | 3.22096 → 0.031759 |

The [parent](parent-faces.txt) failed all six pairs of current-order
checks. The [linear trial](linear.txt) failed two. The [final profiles](faces.txt)
passed 40/40 checks in Float32 and Float64. These profiles became part
of development. The independent [mixed test](mixed.jl) changes both
the geometry and the harmonic as specified in the [contract](contract.md).
Its [five checks](replay.txt) passed with no further transfer changes.

| RMS | n = 8 | n = 16 | n = 32 | Successive orders |
|---|---:|---:|---:|---:|
| B | 0.008912 | 0.002258 | 0.000566 | 1.981, 1.995 |
| All-cell J | 0.10568 | 0.02877 | 0.007371 | 1.877, 1.965 |
| Wall-shell J | 0.16353 | 0.04794 | 0.012975 | 1.770, 1.885 |

## Coupled induction

The initial axial velocity is 0.25(1 − r²/a²)ᵖ cos(mφ).
The measured quantity is the change in toroidal flux divided by face
area and time, compared to the analytic opening rate on the lower φ
face. These are the n = 16 errors for Δt = 0.001/n². Both revisions
also ran at half that interval. The relative errors there changed by
less than 0.0001 percentage point. Only (3, 0) has a pre-existing
refinement gate. The other profiles test the sensitivity to wall shape.

| (p, m) | Absolute RMS, old → new | Relative, old → new | New relative orders |
|---|---:|---:|---:|
| (1, 0) | 0.000979 → 0.001119 | 0.606% → 0.693% | 1.67, 1.64 |
| (2, 2) | 0.001995 → 0.005265 | 2.145% → 5.663% | 1.30, 1.41 |
| (3, 0) | 0.002224 → 0.002283 | 1.786% → 1.834% | 1.97, 2.07 |
| (4, 2) | 0.001954 → 0.001493 | 2.277% → 1.740% | 1.94, 1.88 |

For m = 2 the original diagnostic evaluated the analytic rate at
the cell centre, half a spacing from the face. This introduced a
phase error. The m = 2 induction entries in [parent-modes.txt](parent-modes.txt),
[linear.txt](linear.txt), [area.txt](area.txt) and [final.txt](final.txt)
are superseded by [parent-faces.txt](parent-faces.txt) and [faces.txt](faces.txt).
The analytic current at the cell centre and both m = 0 rates are
unchanged. The quadratic zero remains a limitation even at the
correct face location.

## Work, continuation and costs

[Virtual work and last-edge impulses](challenges.jl) distinguish
an omitted correction, an incorrect transpose and a wrong ghost sign.
The [bounds-checked run](replay.txt) passed all 11 controls, 30 public
interface checks and 4,122 particle-admission checks.
[Migration](migrate.jl) from genuine parent raw and archive writers
passed [20/20](final.txt), including resaves and continuation.
Fresh-process [schema 2 replay](faces.txt) matched every value in both
formats. The [focused suite](focus.txt) passed 993 checks.
The [neighboring suites](neighbors.txt) passed 9,858 including the
focused cases. The [format check](format_all.txt) used JuliaFormatter 1.0.62.

At n = 8 there are 8,192 cells and as many moving ions.
The table uses five warmed trials per operation. The [47 checks](comparison.txt)
include the predefined time and allocation limits and the stronger
all-cell current order. Both files grew by four bytes. The process
peak through refinement was 990,003,200 bytes before and 916,647,936
after. The larger combined run including the additional profiles reached
1,002,631,168 bytes. Timings include outliers on a shared machine.

| Operation | Median ms, old → new | Median allocated bytes, old → new |
|---|---:|---:|
| Setup | 3.612 → 3.660 | 4,695,147 → 4,696,491 |
| Step | 14.826 → 16.665 | 14,783,625 → 14,790,361 |
| Diagnostics | 2.658 → 2.823 | 2,362,278 → 2,363,574 |
| Raw save | 34.308 → 33.812 | 15,636,456 → 15,643,096 |
| Raw restore | 17.354 → 18.104 | 17,391,185 → 17,397,889 |
| Archive save | 95.589 → 99.100 | 19,717,672 → 19,724,424 |
| Archive restore | 20.784 → 20.886 | 18,773,368 → 18,780,152 |

The median step took 12.4% longer and allocated 6,736 additional bytes.
Long-time behavior, matched-error throughput and other devices remain
unmeasured in this study.
