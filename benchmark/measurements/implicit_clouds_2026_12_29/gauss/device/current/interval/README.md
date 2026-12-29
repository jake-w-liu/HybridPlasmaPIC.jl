# Distinguishing transform roundoff from failed charge conservation

The [original centered current check](../README.md) required the
uncentered continuity residual to pass first. That check could also
reject a valid step. On nine cells of width 1/32, the uniform stream
at speed 18 travels 64 turns while a weak incident charge of 6,248 ε
moves one cell. The [device trace](probe.txt) shows uncentered
continuity of 310.972 ε. Direct odd-grid differentiation of the stored
current gives 117.047 ε. The same absolute limit is 256 ε throughout.

For each nearly uniform component the constant can be removed exactly
before taking the derivative. The centered result must now pass, even
when the original transform fails. An already valid original receipt
survives unchanged. A centered violation still rejects the step,
including the earlier 128-turn case.

## Complete decision table

[Independent differentiation](independent.jl) checks accepted and
rejected states. It forms a 256-bit odd trigonometric differentiation
matrix, checks the initial density, transported charge and zero
transverse components, and computes the Ampère row as a rational number.
The implementation's uncentered result is used only to count the
recovered cases.

| CUDA.jl | Accepted | Recovered | Constraint rejection | Maxwell rejection | Incorrect decisions |
|---|---:|---:|---:|---:|---:|
| [6.4.1](r471direct641.txt) | 1,134 | 446 | 1,626 | 120 | 0 |
| [6.6.0](independent.txt) | 1,134 | 446 | 1,626 | 120 | 0 |

The earlier [classification check](independent-exact-only.txt) failed
on the rejection category. The exact Ampère error on 120 endpoints
was at most 64 ε, but the additional rounded Maxwell gate reached
128 ε. Each of these endpoints independently violated Gauss or
continuity by at least 1,498 ε. The final comparison retains the
exact binary decision assertion and also checks the first rejection
category including the rounded Maxwell test.

The [6.4.1 sweep](r466sweep641.txt) also repeated the earlier 2,880
cases using binary64 differentiation of the accepted states.
A second [driver](probe.jl) checks 1,305 current configurations,
including transitions around the smaller flight. It passed on
[6.4.1](r466stream641.txt) and [6.6.0](verify.txt). On 6.6.0 the
41 dedicated tests also cover both signs, interval policies,
rejection without publication and raw restart.

[Independent inversion](modes.py) of 1,536 constrained complex
Maxwell systems in D1–3 gave a [maximum entry difference](modes.txt)
of 8.03 × 10⁻¹⁵ and work error below 1.69 × 10⁻¹⁴. These algebraic
checks complement the physical device runs.

## Electrostatic spacing product

On eight cells of width 17/16, alternating TSC sheets produce densities
±(1 + 8 ε). The rounded product of spacing and density agrees with the
jump in Ex. The exact product differs by ε/2, about 1.11 × 10⁻¹⁶,
well above 2.0625 × 10⁻²⁰. The earlier solver reported zero and even
restarted the state. Both physical versions rejected this tolerance
and preserved a legal step at 10⁻¹⁵. The solver now shares the
directed balance check with implicit Yee. The [6.6.0 run](verify.txt)
also passed 61 electrostatic origin assertions and 1,928 implicit
Yee work assertions.

## Integrated implicit device checks

On the RTX PRO 4000, the combined CUDA sources through `ca71292d`
passed 8,032 implicit assertions each on [6.4.1](r466implicit641.txt)
and [6.6.0](r466implicit6.txt). The independent [6.6.0 probe](r466stream6.txt)
matched all 1,305 decisions. The [6.6.0 sweep](r466sweep6.txt) agreed with
[6.4.1](r466sweep641.txt) on 1,134 successful steps, 1,626 constraint
refusals and 120 Maxwell refusals. The largest accepted ratio was
256 machine epsilons. The refusals are outcomes of the parameter scan,
not assertion failures.

## Reproduction

Use the [earlier CUDA procedure](../README.md) with this
revision. Run probe.jl and independent.jl by absolute path. The earlier
probe was exploratory and stopped after ten disagreements. The current
one asserts all decisions. Run the [earlier scan](../scan.jl) with
`after`. For the registered files use `test/runtests.jl device/cuda_implicit_`.
The first private run used the CUDA sources at `62f61cc1` plus the
two balance corrections and the initial single-precision Yee work.
The integrated run also includes the explicit Yee owner check. Use
Python 3 and NumPy for the independent modal solve and [spacing product](reference.py).
