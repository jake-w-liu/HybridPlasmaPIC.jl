# Representable inlet flux and Hall sheath reflections

Julia 1.13.5, Windows, one thread per process. The [original
selection](parent-summary.txt) used `6ff77d1d` with the new assertions.
Of 6,004 checks, 74 inlet and three sheath assertions failed.

## A particle lost at the inlet

Let u be the smallest positive value in the particle precision and
set both the inward drift and thermal speed to u. The inward Maxwellian
flux per unit density is u(Φ(1) + φ(1)), about 1.083315u. Rounding
each term in the old expression separately erased the full flux.
With unit density, duration and area and marker weight u, this gave
zero births for an integral target of one marker after flux rounding.

If both speeds have magnitude below four times the smallest normal
value, the routine expresses them in units of that normal value and
evaluates the flux in Float64. It restores the units before the final
conversion to storage precision. The cold limit is separate. The
tests compare both signs of drift to a high precision integral and
check injection, weight, carry and the next identifier.

## An impossible blocked energy

Write w for the marker weight and v for the magnitude of its normal
speed. A blocked turn contributes 2mwv to the magnitude of the face
impulse I and mwv²/2 to the blocked energy K. Since v ≤ √(2qV/m),
summing gives 8mK² ≤ qV I², including when other reflections add
impulse at the same face. If all turns are blocked, Cauchy's inequality
gives I² ≤ 8MK with M = mQ/q for blocked charge Q. Equality holds for
a single turn. A zero-weight turn contributes neither energy nor charge.

The [probe](turn.jl) uses m = 1, |q| = 2, |V| = 3 and v = 2.
A single blocked contact must then give K = 2w. The [original](wallex0.txt)
accepted K = 0, w, 3w and 6w for every positive test weight. The
[repaired version](wallex3.txt) refused all 32 corruptions across two
precisions, both charge signs and both positive weights. Zero-weight
turns and all unedited receipts passed.

## Verification and cost

With the fixes on `5f3dd233`, the [bounds-checked tests](front3check.txt)
passed 6,004/6,004, the [serial models and schemas](wallmodels3.txt)
passed 1,994/1,994 and the [four-rank mixed Hall run](wallmp3.txt)
passed 51/51 on each local Microsoft MPI 10.1 rank. An
[earlier implementation](wallex1.txt) on `6ff77d1d` checked the
stored zero before the thermal speed range. Its [bounds](front1check.txt),
[serial](wallmodels.txt) and [MPI](wallmpi.txt) checks also passed.
A separate staging attempt copied an updated inlet without its newer
duration helper into the older checkout and stopped with an undefined
function. The complete `5f3dd233` checkout includes that helper.

The ordinary-flux probe accumulated 32,768 seeded drift values at
thermal speed 0.5. Over eleven warmed trials, median times per input
for Float32 and Float64 were 7.94 and 7.79 ns originally, 9.88 and
9.76 ns in the first repair and 10.08 and 9.17 ns in the final run.
Totals matched and timed allocation stayed zero. The modest additional
cost includes a range test. The shared workstation and different
revisions limit timing comparisons.

With the appropriate project active, run from the checkout root.
For the original result, copy the probe to the parent and use
`baseline` in place of `fixed`. The MPI log uses the repository
four-rank test selection with a separate log for each rank.

```text
julia --startup-file=no -t1 benchmark/measurements/hall_turns_2026_12_27/turn.jl fixed
julia --startup-file=no -t1 --check-bounds=yes test/runtests.jl boundaries/particle_reservoir boundaries/open_hall_ion_wall
julia --startup-file=no -t1 -O0 test/runtests.jl models/open_hall_hybrid models/open_hall_centered_pressure models/open_hall_checkpoint_schema
mpiexec -n 4 julia --startup-file=no -t1 -O0 test/runtests.jl mpi/pencil_mixed_hall_pic.jl
```
