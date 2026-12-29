# One temperature scale for two live RF launches

Equal spatial projection does not ensure the two receivers see the
same physical plasma. With fixed density and ion mass, changing the
reference magnetic field leaves the inertial length unchanged. It
changes the pressure unit in proportion to the square of the field.

[Before the check](r528priorsi.txt), doubling the reference magnetic
field only in the electron launch gave 10.00142039843 keV for the
electrons and 2.50035509961 keV for the ion launch. Both sampled
the same pressure and density. The inconsistent state could be
advanced, saved and reloaded. [After the check](r528si.txt) the
constructor refused the inconsistent pair. The common-unit run
retained 2.50035509961 keV for both and restarted successfully.
This applies when both the electron and ion traces are live.

Run [units.jl](units.jl) by absolute path with the [receiver suite
settings](../README.md), passing `before` at `8bc2449b` and
`after` on this change. The [Julia 1.13.6 annular suite](../r520annulus.txt)
passed all 2,891 assertions, including identical geometry under
different field normalizations.
