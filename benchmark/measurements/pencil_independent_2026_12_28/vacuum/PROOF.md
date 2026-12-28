# Maxwell inverse on normalized rows

For a physical Fourier mode, set t = h c k / 2, T x = t × x, and r = c Bscale / Escale. The normalized Jacobian of the particle-free midpoint equations maps (e,b) to

    g = e − i r T b
    f = b + i T e / r.

Adding i r times the magnetic row produces (I−T)(e+i r b). Since T² = t tᵀ − |t|² I and T t = 0, multiplication by I+T+t tᵀ gives (1+|t|²) I. For independent electric and magnetic spectra the inverse is therefore

    e = [g + t(t·g) + i r T f] / (1+|t|²)
    b = [f + t(t·f) − i T g/r] / (1+|t|²).

Using s = 1/hypot(1,t...) and u = s t gives s²g + u(u·g) + i s r (u×f) and s²f + u(u·f) − i (s/r)(u×g). These are the two calls to the shared separate-block function. In the exceptional case, all represented factors are converted to exact rational values and the first form is evaluated, then rounded once per real and imaginary output. This also covers the unrepresentable ratio. k=0 is the identity. Odd grid axes have only one derivative-null slot at index 1.

## Reproductions

* The original packed real-space signal is g + i r f. Along x let g_y = [1, −1/2, −1/2] and f_y = [0, 1, −1]. Their plus/minus frequency coefficients are 3/2 ± √3 r. At r = 2^57 in Float64 or 2^28 in Float32 both 3/2 contributions are lost in rounding. The FFTW results in packaudit.txt come from both installed FFTW libraries. In probe_vacuum.jl the step is so small that the y components are unchanged in working precision. Nevertheless, at the baseline every g_y entry is lost. The regression helper also uses a larger h to give a measurable z component with each sign.
* A zero-weight particle in uniform Bz is a pure velocity solve with identically zero Maxwell updates. With hBz = 1 and q/m = 1 its endpoint satisfies v₁x − 1 = v₁y/2 and v₁y = −(1+v₁x)/2, hence (0.6, −0.8, 0). At c=Bz=2^512, Bscale=2^512 and Escale=1, the ratio 2^1024 converts to infinity. The packed branch sent infinity times a zero magnetic source into the FFT, giving nonfinite Krylov directions on the first iteration. The published step stayed at zero. The corrected step agrees with the c=1 control and has zero reported velocity residual on the 3³ reproduction.
* If r is representable but t is not normal, forming t first may change a finite cross block. With E_y = cos(kx)/h and B=0, the inverse yields B_z = (k/2) sin(kx)/(1+t²). For c=2^−990 and h=2^−84 or 2^−100, t rounds to the least subnormal or zero even though c is normal. The intermediate implementation missed this component by 0.0408743 or 0.9068997, respectively. Swapping h and c, setting Bscale = 1/c_original and exciting −cos(kx)/h_original² in the magnetic y input gives the corresponding electric test. The last patch checks all nonzero t at construction and selects the exact representation per affected mode. See underflow.txt and full_pencils.txt.

## Bounds

The split heuristic uses sqrt(eps) and its reciprocal, reflecting the finite-difference perturbation scale. It prevents an extreme normalization multiplier from consuming half the significand on like-sized block inputs. It cannot certify arbitrary relative amplitudes inside the normalized unknowns. It preserves the ordinary packed route for balanced scales. Both branches still require finite FFT operands and representable final coefficients. The underflow fallback addresses the represented wave parameters and scaling factors. Cancellation inside a general FFT without a guaranteed backward error bound remains outside the proof.
