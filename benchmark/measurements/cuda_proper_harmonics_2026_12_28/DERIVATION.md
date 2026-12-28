# Independent controls for the Cartesian proper-velocity wave

The domain is periodic with side 8, h = 8/m, wave number k = π/4, θ = k h, and active diagonal e = (1, …, 1, 0, …, 0) with D ones. Let a be the spatial label and φ = k Σ a_d. The electrons have unit number density and mass, charge −1 and light speed 1, with fixed charge density +1. The initial proper velocity is U + q₀ e with |U| = 1/2 and q₀ = A cos φ at A = 1/16. The perturbation stands in the particle labels to first order. The parallel background stream advects the Eulerian wave.

## Continuum and physical time

Before sheet crossing, every component of the electric field along the active axes equals ξ − ⟨ξ⟩, where ξ is a sheet's displacement averaged over its active axes. Integrating Gauss between adjacent material sheets yields the displacement difference, and zero net particle force fixes the additive constant. The mean is over the uniformly spaced material labels. Let P(q) = (ū + q)/γ, ū = Σ U_d/D on the active axes and γ² = 5/4 + 2 D ū q + D q². Then

    q' = ⟨ξ⟩ − ξ,    q'' = ⟨P(q)⟩ − P(q),    q'(0) = 0,
    x'_d = (U_d + q)/γ     for d ≤ D.

The second derivative form permits a check of the independent displacement quadrature against q'. The control integrates it by the 3/8 Runge–Kutta rule. Phase and time quadratures double together, with a bound of 10⁻¹² on the absolute reference difference. For all q, 0 < P'(q) = [5/4 − D ū²]/γ³ ≤ 1. Differentiating the scalar equation with respect to the initial label gives y'' = −P'(q)y for y = ∂φ q and |y(0)| ≤ A, y'(0) = 0. The integral inequality gives |y(t)| ≤ A cosh(t), |∂φ ξ| ≤ A sinh(t). The phase map derivative at all times t ≤ 1 is bounded below by 1 − 3 k A sinh(1) > 0.82. No sheet crossing invalidates this reference.

The original time test holds the CIC mesh fixed at m = 8 and samples 4, 8, 16 intervals. The original mesh test holds 128 intervals fixed and uses TSC at 8, 16, 32 cells per side. All reach t = 1 exactly in Float32 and Float64, since the intervals and all partial sums are dyadic with short significands. The additional fixed-mesh runs with 256 and 512 steps use this same physical time. The snapshot-replayed duration and the independent device runs' public clocks are checked separately.

## Direct nonlinear TSC force

Translations of the initial lattice preserving j = Σ I_d mod m preserve the solution at exact arithmetic. The only resolved positive harmonics are diagonal, indexed by ℓ = 1, …, m/2−1. The odd derivative removes the joint Nyquist harmonic. For z = 1/2 + x_d/h, write n = round(z), r = z−n and b = 1−cos(ℓθ). An exact one-axis Fourier coefficient of the TSC stencil is

    W(z,ℓ) = exp(−iℓθn)[1 − b(1/4+r²) − i r sin(ℓθ)].

Include the label factor B_jℓ = exp(−iℓθj) ∏_d W(z_jd,ℓ). Then Mℓ = Σ_j B_jℓ/m and the grid charge coefficient is −Mℓ. The field multiplier is −i/(D ℓ k), and the force is minus the gathered electric field. Including the conjugate mode gives

    q'_j = Σ_ℓ 2 Im(Mℓ conj(B_jℓ)) / (D ℓ k).

The control advances this force using one joined kick per interval and a final half kick. The exact opening has zero force. This uses neither the real-space plane matrices of planes.jl nor the device stencil and FFT. Matched deposition and interpolation give zero total force because Σ_j Mℓ conj(B_jℓ) is real.

## Analytic first variation

At a uniform stream, γ₀ = √(5/4), λ = P'(0) = γ₀⁻³ for parallel and γ₀⁻¹ for transverse. Each active displacement derivative with respect to q is λ in either case. The continuum response of position, physical velocity and proper velocity, in units of A and multiplying cos φ, is

    [√λ sin(√λ t), λ cos(√λ t), cos(√λ t)].

On the discrete mesh define B = ∏_d W(1/2 + U_d t/(γ₀ h), 1). The first-order charge is the derivative of −B under the common displacement. The zeroth-order field is zero, so only the unperturbed gather factor enters. For perturbations in the convention Re(z exp(iφ)), position X and proper velocity p obey

    X' = λ p,    p' = −F(t) X,    F(t) = i conj(B) Σ_d ∂_d B / (D θ).

The linearized Verlet recurrence is X ← X + λ Δt p, then p ← p − Δt F(t_new) X, with the final kick halved and zero initial force. For transverse D1 and D2 all active z = 1/2 and F = sinc(2/m) cos(π/m)^(2D−2), using Julia's normalized sinc. At N steps, α = 2 asin(Δt √(λ F)/2) gives p_N = cos(N α), X_N = λ Δt sin(N α)/sin α. This closed form checks the recurrence. Wrong-sign, unit longitudinal derivative, and exact plane-wave interpolation replacing TSC form separate discriminators for the GPU perturbation experiments.

For each axis, with b = 1−cos θ,

    |W|² = 1 − b/2 + b²(r²−1/4)²,
    i conj(W) W' = sin θ [1 − b(1/4−r²)] + 2 i r b² (r²−1/4).

Consequently Re F = 1 − θ²[D/4+1/24−mean_d(r_d²)/2] + O(θ⁴), Im F = O(θ³). The O(θ²) coefficient depends on where the streaming particles sit in the cell. The first pair also samples different maxima. For a real sinusoid the largest sampled magnitude is cos(π/m) for odd D on even m and 1 for even D. For a complex coefficient use max_j |Re(z exp(iφ_j))| directly. The reported diagnostic compares this value with the continuous-phase envelope |z|. It leaves the original maximum-over-particles criterion intact.

## Statistical check at fixed mesh

Independently choose a uniform point in each cell for each marker. At the first diagonal harmonic, the expectation of W over the cell equals exp(−iθ/2) sinc(1/m)⁴. Integrating the TSC polynomial above gives E|W|² = g = 1 − b/2 + b²/30. Independent axes and markers, cancellation of the mean by the lattice and normalization by total marker count yield

    E|ρ₁|² = [g^D − sinc(1/m)^(8D)] / (m^D × ppc).

This exact t = 0 result is separate from the measured t = 1 scatter. The latter uses the sample standard deviation about the complex sample mean. Its slope across 1, 4 and 16 markers per cell is the least-squares slope on the three equally log-spaced counts, with sign reversed. Uncertainty is a paired leave-one-seed-out jackknife standard error. A second seed block is held out. At both endpoints the resolved mode independently obeys E₁ = −i ρ₁/(D k) on the device grid.
