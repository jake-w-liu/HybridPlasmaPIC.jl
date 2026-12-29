# Deposited energy and recorded tube power

In the [control](r416old.txt) an undamped unit launch could claim 1.25
in one channel and 0.25 in another and still retain all its power.
A damped trace could move its final deposit to the second sample.
Electron and ion preparation accepted both changes with either
deposition policy. Renormalization hid the inconsistency.

For a trace with a conversion list (including an empty list), every
sample k with absolute log powers L now satisfies the following bound.
Here s starts the segment after the last split.

```text
sum_j [D_j(k) − D_j(s)] ≤ exp(L(s)) × [−expm1(L(k) − L(s))]
```

The check rounds logs outward, allows for cumulative rounding and
uses two factors when launch power would overflow. Subtraction leaves
prior deposits intact. The bound permits unobserved losses. It cannot
reconstruct missing logs or certify the allocation between channels.
Standalone profiles without a conversion list retain their own scale.
[probe.jl](probe.jl) passed [64 checks](r416fixed.txt), including
genuine damped and undamped traces from −740 to 709 in log amplitude.

## Earlier tests

* The [late-absorption input](../spans/lineage.jl) added all remaining
  power on top of the last interval's existing dose. Direct 256-bit
  subtraction gives an excess of 0.00020796100926701057. [Six calls
  failed](r416verify-excerpt.txt). They now explicitly reject that
  input and accept the same late absorption when the new final dose
  replaces the old interval.
* The [grandchild](../limits/lineage.jl) inherited a positive dose
  and constant power. [Seven checks errored](r418verify-excerpt.txt).
  All six paths reject the original input and accept both a lossless
  child and a child with proportionally damped power and dose.
* A [missing control directory](r419verify-excerpt.txt) interrupted the
  cost driver. The [complete run](r421verify.txt) passed 5,123 package
  and 236 auxiliary checks. The genuine two-ray tree took 1.78 ms and
  allocated 98,304 bytes over 1,024 checks. Original fixtures and
  results remain available at `58ac6c6d`.

[Fresh reads](r421history.txt) passed 276 current and 288 earlier
trajectory checks and all 40 coupled time checks. The [science
drivers](r421science.txt) passed 1,620 damping, feedback, independent
ray and marker-noise checks. [JET 0.13.7](r422jet.txt) reported zero
package errors and 86 reports in dependencies and Base on the combined
CPU candidate with the distributed divergence and thermal changes.
The pressure response at depletion and short pulses needs separate study.

## Reproduction

Use Julia 1.13.5, `--startup-file=no --threads=1,0 -O1 --check-bounds=yes`,
one BLAS thread and a test project pointing to the working checkout.
Run the probe by absolute path with argument `before` on `b9ddb6db`
and `fixed` on `58ac6c6d` with this change. Set the paths as in the
[prior driver](../spans/README.md), using `f5a31ee4` for
`RAYCON_CONTROL`. Retain the earlier and corrected raw and archive
outputs in `RAYCON_PRIOR` and `RAYCON_STUDY` respectively. Run
[verify.jl](../spans/verify.jl), [histories.jl](../spans/histories.jl)
and [science.jl](../science.jl) in separate processes.
