# Large absolute powers and small converted deposits

The available power between two samples is exp(x) − exp(y) for
opening and closing log powers x and y. At x = 710 the first term
overflows Float64. Two separately finite deposits of 1.2 × 10³⁰⁸
also overflow on addition. Together they exceed the loss to y = 0
by 7.43%. The deposits of 10³⁰⁸ each in the control fit. On a
converted ray a different problem arose. Half a unit already
deposited by the first species made the rounding allowance large
enough to hide a deposit of 10⁻¹⁶ by the second, although the loss
was only about 1.57 × 10⁻²⁰.

The [same physical tests](recorded.jl) gave [three failed cases](r452before.txt)
before the repair. Each affected both deposition rules and all three
preparations. The [repeated run](r454fixed.txt) refused all 18 extra
overclaims while preserving the 18 valid controls and the 12 earlier
refusals. The validator compares fractions at the high end of the
range. Each channel's uncertainty now applies only to its own increase.

The [independent 320-bit reference](range.jl) checked one to 64 active
species, prior depositions through 10³⁰⁸ and log powers −700 to 720.
[All 801 admissible and 792 excessive totals](r459range.txt) were
classified correctly. The [package suites](r454test.txt) passed 951
checks. The [earlier split and range checks](r457verify.txt) and
[1,620 physics checks](r457science.txt) passed as well.

Run both drivers by absolute path with Julia 1.13.5, one Julia,
BLAS and FFTW thread, startup disabled, bounds checks and -O1.
Use a project pointing at the package under test and containing
FFTW. The recorded driver takes `before` on `151cf777` and `fixed`
on the revised code. Both apply the same tests. The earlier split
driver needs the initial uncorrected tree at `2f34b620`. An initial
repeat used a control that already refused four overclaims and
failed its old-behavior discriminator. The recorded repeat restores
the original control.
