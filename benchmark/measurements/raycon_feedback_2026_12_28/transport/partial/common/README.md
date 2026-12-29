# One opening pressure for two simultaneous receivers

The ion receiver records the exact projected electron pressure.
The electron receiver stores density in SI units and temperature
in keV as two independently rounded Float64 values. Their product
must contain the same pressure, converted with the electron ray's
own units, whenever the projection rows agree. The test uses the
product of the two positive rounding intervals, including an
endpoint only if both values accept a tie. It handles powers of
two, the smallest subnormal and the last finite binade. It does
not infer a pressure for a missing or differently weighted sample.

## A trace cannot always detect the discrepancy

In [pressure.jl](pressure.jl) a short ray starts at 0.62 outside
the blend interval [0.1, 0.5]. It gives an identical trace after
a 10% change to just one pressure. The [control](r364red.txt)
on `d2e475b4` accepted all four malformed records. With the shared
check before replay, [14/14](r364green.txt) passed in Float64
with one ion population and Float32 with one selected from two.
The [additional cases](surface.jl) cover a common quadrature row
in another column, disjoint projections and an inactive receiver.
The [combined run](r367partial.txt) passed 33 checks including
continuation. Both [fresh readers](r364read.txt) passed all 276
checks of the [three-species files](../README.md). The
[package run](r364test.txt) passed 1,072 assertions including
35 new checks.

## Refusing a stale input before replay

The [other malformed record](stale.jl) changes the same moment
inside the active profile. Both revisions refuse it and preserve
the destination. Each trial follows a successful raw restore,
then checks that the archive remains usable. Each revision ran
in its own process on the shared Core Ultra 7 265K.

| Precision | [Control seconds](r364slow.txt) | [Repaired seconds](r364fast.txt) | Allocated bytes per refusal, control → repaired |
| --- | --- | --- | --- |
| Float32 | 95.242, 93.211 | 0.02424, 0.01891 | 67.27 billion → 12.62 million |
| Float64 | 1.768, 1.840 | 0.02335, 0.01995 | 1.15 billion → 15.41–15.68 million |

These costs apply to refusing conflicting histories. They say
nothing about the speed of valid receivers. The original control
tree was `0572a5b8` with the parent split check published at
`d2e475b4`. The new tree used `d2e475b4` with the pressure change.
Use the [same Julia setup and writer directory](../README.md).
Run `pressure.jl` and `stale.jl` on each tree, then `surface.jl`
and `../dual.jl read` on the latter. Run `test/runtests.jl` with
`electrons/annulus_rf_heating models/toroidal_annulus_ion_rf
raycon/annulus_feedback raycon/annulus_heating` to repeat the
package checks.
