# How the electron power ramp changes the ion impulse

The original [time study](../joint_plan.md) passed 38 of 40 checks.
Both failures used all 1,008 velocity components of each receiver.
A uniform time average of the electron source preserved the work but
changed the pressure force within the step. The [repeated study](r395write.txt)
passed all 40 checks with the original particles, steps, beams, profiles,
geometry, tolerances and order interval (0.7, 1.3). The historical
[failures](../README.md) remain in the record.

| Quantity | Earlier order | Predicted after correction | Measured after correction |
| --- | ---: | ---: | ---: |
| Helium absorption | 0.948979 | | 0.948979 |
| Deuterium absorption | 0.948981 | | 0.948981 |
| Helium velocity | 1.855183 | 0.948929 | 0.948963 |
| Deuterium velocity | 2.001425 | 0.935764 | 0.935845 |
| Pressure field | 0.921320 | | 0.921319 |
| Electron absorption | 0.921246 | | 0.921246 |

## Separate the forces

In the [control](r395base.txt), the two- versus four-step velocity
differences had norms 1.418112 × 10⁻⁸ and 1.397713 × 10⁻⁸. With
electron heating alone both were 1.397706 × 10⁻⁸. Turning on the ion
channel changed these differences by vectors of norms 2.397025 × 10⁻⁹
and 4.533780 × 10⁻¹¹. These vectors were nearly perpendicular to the
electron response. The electron pressure term dominated the full
difference.

The [independent calculation](decomposition.jl) differentiates the
recorded opening maps and gathers their gradients at marker locations.
Its [predictions](r395predict.txt) reproduce the uncorrected electron
differences to within 4.48 × 10⁻⁵ in relative vector norm. Keeping the
same direct ion impulse and correcting the pressure integral gives the
two predicted orders in the table.

## Integrating the ramp

Let A be the pressure rate at unit gain, h the step duration, and
J(s) the exposure delivered by fraction s of the step. For a linear
gain with change Δg the midpoint pressure computed with the step
mean exceeds the ramp value by A Δg h/8. The midpoint weights sum
to 2/3, so the excess integral is A Δg h²/12. Rising and falling
pulses of equal dose should give different impulses.

For a fully supplied live step the two midpoint states now use the
first-half exposure J(1/2). The code recomputes the complete pressure
rate for those states before rounding. Divergence is normalized
once per field evaluation. The four rates saved for the final update
and reservoir accounting keep the full-interval mean. At both
endpoints the correction vanishes. Prescribed heating, wall splitting
and steps cut short by depletion retain their established rules.
The opening plasma is still sampled once per step.

## Reproduction

Use Julia 1.13.5, one Julia compute thread and one BLAS thread with
`--startup-file=no --threads=1,0 -O1 --check-bounds=yes` and a
project for the source under test. Use a fresh process for each
command in that source directory. Use absolute paths to the drivers
in this directory (`ramp`) and its parent (`partial`). Set
`RAYCON_CONTROL` to an export of `c56fec97` and choose separate
new directories for `RAYCON_PRIOR` and `RAYCON_STUDY`.

1. On the control, temporarily set `RAYCON_STUDY` to the prior
   directory for [dual.jl](../dual.jl) with `live`. Restore the
   study directory. Run [run.jl](run.jl) with `baseline` followed
   by [decomposition.jl](decomposition.jl) with `baseline`.
2. On the corrected source run `partial/dual.jl write`,
   `ramp/run.jl corrected` and `ramp/decomposition.jl corrected`.
   Run [reader.jl](reader.jl), which also runs the
   [quadrature controls](faults.jl).
3. The [history probes](history.md) target standalone child times
   and joint density constraints. The candidate added these two
   checks and the pressure change together. [Adversarial restores](r395after.txt)
   and [span boundaries](r395extra.txt) passed 26 and 34 checks
   across the two readers and three receiver preparations.

The study covers a smooth window before wall contact. It gives no
order estimate at a wall release, depletion or discontinuous forcing.

## Controls and continuation

With the [corrected trajectories](r395fixed.txt), the successive
electron-only differences were 7.055 × 10⁻¹², 5.291 × 10⁻¹² and
3.036 × 10⁻¹² for both species. The [independent calculation](r395observe.txt)
agreed to within 1.27 × 10⁻¹⁵ in absolute vector norm. The
[32-step extension](r395follow.txt) passed 95 checks and gave
late fits of 0.98047 and 0.97391 for the full velocity vectors.
Use [followup.jl](../followup.jl) with `follow` to repeat it.

The [writer](r395write.txt) passed another 366 checks. A fresh
[reader](r395read.txt) passed 276 checks on the new histories
and 276 on the [earlier writer](r395prior.txt). Both precisions
continued bitwise from these raw and archive samples. The reader
also passed 1,016 tests of rounding cells, 23 pulse controls and
34 trajectory and timing checks. For rising and falling ramps the
expected impulses relative to a flat pulse are 2/3 and 4/3. Both
errors fell below 2.5 × 10⁻⁵. With the step mean they were 1/3,
with reversed phase 2/3 and with half the correction 1/6. All
versions delivered equal work.

Three alternating warmed pairs of eight steps had a time ratio of
1.0203 by medians and 0.9883 by median paired ratio. Allocation
ratios were 0.99668 and 0.99674. Both methods used the updated
divergence operator and reproduced the corresponding separately
integrated fields and velocities. These shared-machine timings
give no evidence of a consistent speed change.

The [six adjacent test files](r395neighbors.txt) passed 2,032
assertions. Use `test/runtests.jl raycon/annulus_heating
raycon/annulus_feedback electrons/annulus_rf_heating
models/toroidal_annulus_ion_rf models/toroidal_annulus_hybrid.jl
models/toroidal_annulus_hybrid_restart` on the corrected source.

The [physics rerun](r395science.txt) on the same corrected source
passed four damping challenges, 174 electron feedback checks, 847
independent-ray heating checks and 595 marker noise checks. Use
[science.jl](../science.jl) with no arguments. The damping controls
reverse a sign, omit the Landau term and halve the absorption rate.
Only the unmodified independent reference fell within 2 × 10⁻⁷.
