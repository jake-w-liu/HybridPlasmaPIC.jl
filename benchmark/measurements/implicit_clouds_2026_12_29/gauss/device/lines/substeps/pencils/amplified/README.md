# Amplification of endpoint rounding and tiny curl samples

The first [endpoint comparison](../README.md) used nearly constant
lines and small wave speeds. Two new cases check how the Maxwell
coefficients amplify errors before publication.

* A transverse line with a larger spread can still admit exact
  subtraction of a common level. For a positive or negative line
  spanning at most a factor of two, subtracting its maximum is exact.
  This exposes the discarded half spacing of the endpoint sum even
  when the spread exceeds the square root of machine epsilon.
* If a magnetic component has one quantum on a three-point line of
  length 48 and zero elsewhere, its derivative may round to zero.
  The other two samples should feel an electric increment of magnitude
  2π c² times that quantum divided by 48√3 for a unit step. At
  c = 2⁷² in Float32 and 2⁵³⁷ in Float64 this gives 0.00236 and
  0.07557 respectively. Both exceed the absolute limit of 64 eps(T).

[The sweep](waves.jl) differentiates the reported physical endpoint
means at 256 bits without reading the solver's curl or midpoint. There
are 834 signed wave trials and 288 signed weak-field trials. Rejection
can occur earlier in the solve. Only published steps enter the error
counts. The weak-field test checks the electric row. For the waves
both transverse field rows are checked on the first axial line.

| Stage | Waves accepted | Outside tolerance | Weak fields accepted | Outside tolerance |
| --- | ---: | ---: | ---: | ---: |
| [Earlier solver](r567before.txt) | 464 | 18 | 210 | 108 |
| [Wider exact shift](r567shift.txt) | 446 | 0 | 210 | 108 |
| [Shift and rescaling](r567scaled.txt) | 446 | 0 | 102 | 0 |
| [Final repeat](r572waves.txt) | 446 | 0 | 102 | 0 |

For the second correction the solver checks whether the exponent of
the time increment, plus twice the wave-speed exponent for Ampère, raises
the smallest normal binade to at least the binade of squared machine
epsilon. When both shifted inputs of a curl component also fit below
the square root of the smallest normal value, the final transform uses
a common binary scale, 2⁶² or 2⁵¹⁰. Both partials and all participating
ranks agree on that scale. The factor is removed in the row coefficient
before comparison. The current and the physical fields are unchanged.
The original solver acceptance and tolerances remain mandatory.

[Serial tests](r572tests.txt) passed 2,715 assertions. The
[two-rank suite](r572r2.txt) passed 4,816 registered assertions plus
336 [magnetized wave checks](../../magnetized/README.md).
The regression tests require rollback and acceptance of a smaller
step, and independently probe the half-spacing derivative on a line
with relative variation near 1/1024.

Run from the checkout root with Julia 1.13.5, the package's test
environment, `--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`
and an absolute path to `waves.jl`. Use `before` for the CPU solver
at e725d6f3, `shift` for the intermediate build with just the
factor-of-two shift, and `scaled` for this build. The candidate
uses the source through 1b9345de with this correction. Use
`test/runtests.jl models/implicit_em` and the MS-MPI pencil test
harness for the registered tests. [verify.py](verify.py) checks the
logs and regenerates the [summary](summary.txt).

## Distributed repetition

The same candidate passed the [four-rank](r572r4.txt) and
[eight-rank](r572r8.txt) suites. Including the two-rank results, MS-MPI
on one workstation passed 29,240 registered assertions and 2,352
rotating-wave checks. The eight-rank case tiles the pulse as in the
[preceding reference](../README.md).

The [independent 256-bit probe](../direct.jl) also ran with
`HPIC_CURL_STAGE=candidate` on two ranks. Of its [2,688 cases](r572directr2.txt),
1,692 passed and 866 reached the final comparison and exceeded the
limit. Every one of these 2,558 decisions agreed with the independent
calculation. The other 130 stopped earlier and are excluded from the
decision count. The parallel subset had 724 acceptances, 374 final
refusals and 54 earlier stops. D2 and the serial D3 controls account
for the rest. The counts include each scientific case once.
