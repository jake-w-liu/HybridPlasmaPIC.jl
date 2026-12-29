# Power after a Raycon split

The [4,043 package checks](raytests.txt) on `d2e475b4` passed. The
independent controls below exposed 34 missed refusals. A supplied
history may omit individual tube powers. Each surviving constraint
still applies to electron, single-ion and multiple-ion receivers.

| Input | Result before repair | Required behavior |
| --- | --- | --- |
| [Split list](check.jl) | [24/42](before.txt). An extinguished parent gave a child 0.0001897923 dose and moved the annular share from 0.2240842 to 0.2433362. | Propagate zero incident power through all descendants, even across missing logs. |
| [Parent indices alone](missing_tree.jl) | [12/24](lineage_original.txt). An outside child changed the annular fraction from 1 to ⅓. | At a repeated time use the first sample as incident. A later zero continuation does not erase an earlier powered child. |
| [Zero conversion](edge.jl) | [4/8](converted_original.txt). The converted branch kept heating without tube power logs. | The cumulative dose must stay flat after a zero conversion. |

Edits to the converted amplitude or coupling also admitted
outgoing to incoming ratios 2.322 and 2.228. The current solver's
transmission must equal exp(−π η²), with finite nonnegative η².
The squared converted amplitude must be within eight spacings of
−expm1(−2π η²). The [coefficient sweep](r366combined.txt)
passed 18,019 checks with a maximum of three spacings. The
historical gamma quotient retains its original replay rule.
A finite logarithmic power decrement can transmit even if the
stored transmission underflows. An infinite decrement cannot.

## Reproduction

Use the [Julia environment](../README.md) from the package root.
Run the three drivers separately on the control and
[lineage_verify.jl](lineage_verify.jl) with the repair. The
[initial repair](after.txt) and [lineage extension](lineage_after.txt)
are retained separately. The parent rerun used `801f77c6` with
the [pressure check](../common/README.md) and the full split
repair including the two underflow controls. It passed all 74
challenges, the coefficient sweep and 1,247 package checks.
The [other 729 checks](r366feedback.txt) use `test/runtests.jl
electrons/annulus_rf_heating models/toroidal_annulus_ion_rf
raycon/annulus_feedback`.

The [science driver](../../branches/science.jl) repeated
[1,620 checks](r366science.txt) of damping, annular response,
time and space refinement and radial marker noise. Use the
[three-species writer directory](../README.md) with
`../dual.jl read` and `../followup.jl follow` from separate
processes. All [276 reader checks](r366read.txt) and
[95 mechanism checks](r367follow.txt) passed. The two original
total velocity rate misses remain. This study covers serial CPU
receivers with the stated metadata. Without a parent index or
power history the absent lineage cannot be reconstructed.
