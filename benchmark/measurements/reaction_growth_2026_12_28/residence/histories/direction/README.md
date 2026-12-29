# Direction and cost of recoil in cold ionization

The [incident moment check](../beam/README.md) allows positive
velocity variance. Consider the closing velocity v of a primary
and a cold target U. The incoming velocity was v + δ. Cooling
cannot reverse any component relative to U. The target frame
energy loss per unit mass is

    |δ|²/2 + (v − U)⋅δ.

Each term of the dot product is nonnegative. If every possible
closing velocity lies to the same side of every used target in a
component, its recoil has a prescribed sign. The absolute recoil
times the minimum gap bounds the cost in that component from
below. After these costs the loss must still cover `|R|²/(2m)`,
where R is total recoil and m the reacting mass. Equality forces
a common change R/m. Every reacting row must then realize each
component minimum with that change. Its cooling and probability
can be checked even when the incident velocities differ.

## Witnesses

[The original run](r533before.txt) accepted all 168 damaged
files despite reversed, transverse or excessive recoil demands.
Each test checks positive variance by exact arithmetic. Two and
three initial rows, seven policies, both particle precisions and
both raw and archive paths are represented. [The corrected run](r533after.txt)
passed 1,260 checks, including rejection at write and read,
preservation of the previous file and destination, and release
of both stepper locks. The [registered selection](r533suite.txt)
passed 7,312 checks. It includes an attainable equality with two
target streams and distinct transverse velocities. These bounds
do not reconstruct every possible distribution of losses.

Use the one-thread Julia 1.13.5 setup and selectors in the
[incident study](../beam/README.md). Run [reversal.jl](reversal.jl)
by absolute path with `old DIRECTORY` using the ionization code
at `5bd0d3c3`, then `new DIRECTORY` with the correction and the
same directory. Each run used a private checkout.
