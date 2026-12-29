# Earlier Maxwellian exhaust must carry energy

For an initial mass of 40 and thermal energy of 4, a unit exposure
drains mass 20 and heat 2. Two quiet intervals preserve those totals.
The [earlier solver](r524before.txt) could save and restore heat 0,
1, 3 or 2 + 2⁻¹¹⁰ instead. The resulting distribution changes the
next possible reaction even though the mass and momentum still agree.

The [file checks](mtest.jl) cover two precisions, stationary and
drifting targets, supply from an empty reservoir, steady and
scheduled feeds. With both writers and readers, the four energy
edits produced 96 bad records. The [revised replay](r524after.txt)
refused all of them. Each failure protected the prior file or
destination and released the busy flag. The good files continued
with the same next state. The run passed 756 receipt and file
checks, 126 mixed feed and reaction checks and [3,600 rounding
checks](errtest.jl). The [package selection](r524suite.txt)
passed 7,286 assertions.

The reader removes common drift energy and bounds the earlier
heat using total exposure, supply and debit. Earlier intervals are
unavailable after the second step. These bounds cannot identify
every possible history. The [model guide](../../../../../../docs/IONIZING_ELECTROSTATIC.md)
gives the bounds and rounding assumptions.

Use the [beam test environment and package selectors](../beam/README.md).
From the checkout at `182400ab` run mtest.jl by absolute path
with arguments `old DIRECTORY`. With this change run [postm.jl](postm.jl)
with `new DIRECTORY` using the same new directory. The recorded
private sources also include independent work on other model families.
