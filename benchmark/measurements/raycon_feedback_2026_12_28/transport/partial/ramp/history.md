# Time bounds on Raycon child launches

A standalone ray packet can supply the parent indices and omit
the conversion list. After removing that list, move a child launch
to σ = 0.033969822258604884 while its parent ends at 0.02. Reduce
the child's log power to −1.83054, below the final parent log power
of −0.83054. Scale the corresponding amplitude and absorption
consistently. This tests the time bound independently of the power
bound. A second control keeps a longer parent geometric ray but
ends the amplitude before the conversion.

The [original reader](r395adverse.txt) accepted the late launch
in the electron, one-ion and joint ion preparations under both
deposition policies. The [revised checks](history.txt) passed
28 assertions on the parent span and six on departure before
the geometric endpoint. An earlier amplitude can stop up to
16 spacings short of the last event. Both the limit and the
adjacent rejection at 17 spacings were exercised. The geometric
end, when present, still bounds the child strictly.

Use Julia 1.13.5 with one Julia compute thread, no interactive
thread, one BLAS thread, bounds checking and `-O1`. Set
`RAYCON_CONTROL` to an export of `c56fec97`. From that source
run [adversarial.jl](adversarial.jl) with `before`. From the
updated source run it with `after` and run [edge.jl](edge.jl).
Use a fresh process with the corresponding project for each.
The baseline was the code of `c56fec97`. The excerpt comes
from the independent A201 integration with all three changes
applied. Its Raycon preparation file passed 409 assertions.
The same driver also includes the common-density experiment.

## One projected electron density

At a shared quadrature row, let x denote the density before final
rounding to Float64 in SI units. The ion charge moments bound x
after nodal rounding. The electron sample places x inside the
rounding cell of its density. The exact scaled pressure divided by
x must round to its temperature. Checking the three intervals
together is essential. A single point of contact is admissible
only if both round-to-nearest, ties-to-even operations recover the
recorded values.

The same [adversarial driver](adversarial.jl) measures the following
offsets from the recorded density in units of its Float64 spacing.

| Grid | Ion populations | Upper bound from charge | Lower bound from pressure and temperature |
| --- | ---: | ---: | ---: |
| Float64 | 1 | −0.122066 | +0.255869 |
| Float32 | 2 | −0.311169 | −0.122338 |

In both rows the charge ceiling is below the thermal minimum.
The [earlier loaders](r395adverse.txt) restored all four damaged
raw and archive histories into a destination at step two, replacing
it with step one. The [revised loaders](history.txt) rejected each
one before publication and preserved the destination in 26 checks.
These bounds are necessary for a shared opening. The checkpoint
does not contain enough information to reconstruct every nodal
density.
