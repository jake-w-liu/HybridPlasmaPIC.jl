# Periodic CUDA Yee current correction

Pass `current_correction=:longitudinal` to
[`cuda_yee_em_stepper`](CUDA_YEE_ELECTROMAGNETIC.md) to correct the represented
longitudinal impulse after charge deposition and before each Ampère update.
The default `:none` uses the original trajectory impulse. All three particle
shapes, the relativistic mover and synchronized fine steps support the option.

For nodal charges and raw face impulses, the device evaluates

```text
r[i] = dx * (rho_new[i] - rho_old[i]) + I[i] - I[i-1]
a[i] = sum(r[j] - mean(r) for j in 1:i)
I_corrected[i] = I[i] + (mean(a) - a[i])
```

The inclusive prefix uses the periodic predecessor at node one. The difference
of adjacent prefixes equals the compatible defect, including at the seam.
The constant shift retains the deposited mean face impulse, which fixes the
otherwise undetermined uniform current. Both transverse components remain
unchanged. An exactly zero represented defect bypasses the scan.

The periodic inverse cannot remove a net charge change. The implementation
checks the mean defect before correction, then checks the change of the mean
current and every original continuity row, including the constant mode.
For field type `T`, the absolute limit in impulse units is
`sqrt(eps(T))` times the largest
of the raw impulse norm and the two density norms multiplied by `dx`.
The defect and prefix always use Float64. The corrected face rounds to `T`
before the final continuity and mean checks.
This is a numerical admission threshold. The diagnostics below measure the
actual errors. Unsupported native arithmetic or a failed bound rejects the
candidate before publication. The prefix and face arrays remain on the
device. Reductions return scalar control values to the host.

`cuda_yee_em_host_diagnostics` reports the worst raw and corrected continuity
errors in density units, the largest face correction, the worst shift in mean
impulse and the signed work of the correction. The work is the sum over fine
steps of `dx * sum((I_corrected - I) * (Ex_old + Ex_new)) / 2`. The ordinary
Maxwell work account already includes this term.

Corrected raw and archived checkpoints add 12 to the corresponding original
schema number. The [Float32 schemas](CUDA_YEE_ELECTROMAGNETIC.md#float32-particles-and-fields)
are 61–66 and 85–90 with correction. Float64 schemas 13–18 use batch Boris, 19–24 use relativistic
Boris and 37–42 use the [per-particle certificate](CUDA_YEE_ELECTROMAGNETIC.md#per-particle-boris-certificate).
They retain the uncorrected longitudinal impulse for every accepted
fine interval, with empty history at initialization. Restore recomputes the
projection from these impulses and the stored charge endpoints and compares
the actual Maxwell inputs bitwise. A different device reduction order can
prevent replay. [Physical GPU checks](../test/device/support/cuda_yee_certificate.jl)
include projected trajectories under all three shapes. Broader resource
qualification remains open.
