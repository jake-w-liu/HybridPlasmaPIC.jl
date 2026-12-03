"""Frozen, longitudinal, linear Vlasov–Poisson response in electron-plasma units."""
module TPSLinearIV

using FFTW: fft!, plan_fft!, plan_ifft!

_positive(x) = isfinite(x) && x > 0

# Admit the padded ComplexF64 byte count before scanning or allocating data.
const _FFT_ELEMENT_LIMIT = typemax(Int) ÷ sizeof(ComplexF64)
const _FFT_PADDING_LIMIT = 1 << (8sizeof(Int) - leading_zeros(_FFT_ELEMENT_LIMIT) - 1)

function _fft_sample_count(samples::Integer)
    samples > 0 || throw(ArgumentError("FFT sample count must be positive"))
    samples <= _FFT_PADDING_LIMIT ||
        throw(OverflowError("padded ComplexF64 FFT workspace exceeds Int byte range"))
    return Int(samples)
end

function _fft_padding(samples::Integer)
    n = _fft_sample_count(samples)
    return 1 << (8sizeof(Int) - leading_zeros(n - 1))
end

function _grid(K::Float64, dt::Float64, n::Int)
    _positive(K) &&
        _positive(dt) &&
        n >= 2 &&
        _positive((n - 1) * dt) &&
        _positive(K * dt) &&
        _positive(K * ((n - 1) * dt)) || throw(
        ArgumentError(
            "K, dt and the duration must be finite and positive; need at least two samples",
        ),
    )
    return nothing
end

"""Fourier transform of a normalized common-width Gaussian mixture at `K*j*dt`, `j=0:n-1`."""
function gaussian_characteristic(centers, weights, sigma::Float64, K::Float64, dt::Float64, n::Int)
    _grid(K, dt, n)
    _positive(sigma) || throw(ArgumentError("Gaussian width must be finite and positive"))
    axes(centers) == axes(weights) &&
        !isempty(centers) &&
        all(isfinite, centers) &&
        all(w -> isfinite(w) && w >= 0, weights) || throw(ArgumentError("invalid Gaussian mixture"))
    mass = sum(weights)
    isapprox(mass, 1; rtol = 1e-12) || throw(ArgumentError("mixture weights must sum to one"))
    out = zeros(ComplexF64, n)
    out[1] = 1
    for j = 1:(n-1)
        phase = K * (j * dt)
        envelope = exp(-0.5 * (sigma * phase)^2)
        iszero(envelope) && break # underflow; all later Gaussian factors are smaller
        s = 0.0im
        for l in eachindex(centers, weights)
            s += weights[l] * cis(-phase * centers[l])
        end
        out[j+1] = (envelope / mass) * s
    end
    return out
end

"""
Sample the **response-weighted** beam marginal H(w) on its supplied compact
support; return ∫H(w) exp(-iKwt)dw on `0:dt:(n-1)dt` and velocity-grid diagnostics.
No density renormalization. The support must lie inside the velocity Nyquist range.
Increase `padding` to refine Δv independently of `dt` and keep the velocity-grid
recurrence outside the observation window. H is not the beam number distribution.
"""
function beam_characteristic(marginal, support, K::Float64, dt::Float64, n::Int; padding::Int = 4)
    _grid(K, dt, n)
    padding >= 2 || throw(ArgumentError("beam FFT padding must be at least two"))
    lo, hi = support
    nyquist = pi / (K * dt)
    isfinite(nyquist) && -nyquist < lo < hi < nyquist ||
        throw(ArgumentError("beam support must lie inside ±π/(K*dt); reduce dt"))
    size = _fft_padding(Base.checked_mul(n, padding))
    dv = nyquist * (2 / size)
    _positive(dv) || throw(ArgumentError("beam velocity spacing outside Float64 range"))
    first_j, last_j = ceil(Int, lo / dv), floor(Int, hi / dv)
    last_j > first_j || throw(ArgumentError("beam support is unresolved; increase padding"))
    work = zeros(ComplexF64, size)
    for j = first_j:last_j
        w = j * dv
        value = marginal(w)
        isfinite(value) && value >= 0 ||
            throw(ArgumentError("invalid beam response weight at w=$w"))
        work[mod(j, size)+1] = dv * value
    end
    fft!(work)
    response = work[1:n]
    all(isfinite, response) && real(first(response)) > 0 ||
        throw(ArgumentError("beam transform has nonfinite values or zero mass"))
    return (; response, dv, fft_length = size, recurrence_time = size * dt)
end

# Sum the contribution of a solved left block to its unsolved right sibling.
# A length-2h cyclic convolution suffices: the aliased tail falls entirely in
# the discarded left half. Reuse each size's kernel transform, plans and scratch.
function _march!(field, coeff, diag, levels, lo, width)
    last = min(length(field), lo + width - 1)
    if width <= 64
        @inbounds for j = lo:last
            j == 1 || (field[j] /= diag)
            for k = (j+1):last
                field[k] -= coeff[k-j+1] * field[j]
            end
        end
        return
    end
    half = width ÷ 2
    _march!(field, coeff, diag, levels, lo, half)
    mid = lo + half
    mid > last && return
    level = levels[trailing_zeros(width)-6]
    work = level.work
    copyto!(work, 1, field, lo, half)
    fill!(@view(work[(half+1):width]), 0)
    level.forward * work
    work .*= level.spectrum
    level.inverse * work
    @inbounds for k = mid:last
        field[k] -= work[k-lo+1]
    end
    _march!(field, coeff, diag, levels, mid, half)
    return
end

"""
    volterra_field(kernel, free, dt)

Solve E(t) + ∫₀ᵗ G(t−s)E(s)ds = F(t) by causal trapezoidal block marching.
Samples start at t=0 and share a uniform step. Both half endpoints are included,
also when G(0) or F(0) is nonzero. Only previously solved times enter each step;
there is no exponential ansatz, frequency input or periodic time wraparound.
"""
function volterra_field(kernel::AbstractVector, free::AbstractVector, dt::Float64)
    Base.require_one_based_indexing(kernel, free)
    samples = length(free)
    length(kernel) == samples > 0 && _positive(dt) ||
        throw(ArgumentError("kernel and forcing must share a nonempty grid with finite dt > 0"))
    n = _fft_sample_count(samples)
    top = _fft_padding(n)
    all(isfinite, kernel) && all(isfinite, free) || throw(ArgumentError("nonfinite Volterra data"))
    coeff = ComplexF64.(dt .* kernel)
    all(isfinite, coeff) || throw(ArgumentError("nonfinite Volterra coefficients"))
    diag = 1 + coeff[1] / 2
    iszero(diag) && n > 1 && throw(ArgumentError("singular trapezoidal Volterra diagonal"))
    first_field = ComplexF64(first(free))
    isfinite(first_field) || throw(ArgumentError("initial field outside ComplexF64 range"))
    n == 1 && return [first_field]
    field = Vector{ComplexF64}(undef, n)
    # No quadrature or division at t=0: even a nearly singular subsequent
    # diagonal must not change the specified initial condition.
    field[1] = first_field
    for i = 2:n
        field[i] = free[i] + (coeff[i] / 2) * field[1]
    end
    coeff[1] = 0
    levels = map(7:trailing_zeros(top)) do level
        width = 1 << level
        work = zeros(ComplexF64, width)
        spectrum = copy(work)
        copyto!(spectrum, 1, coeff, 1, min(width, length(coeff)))
        fft!(spectrum)
        (; work, spectrum, forward = plan_fft!(work), inverse = plan_ifft!(work))
    end
    _march!(field, coeff, diag, levels, 1, top)
    all(isfinite, field) || throw(ArgumentError("nonfinite field in Volterra evolution"))
    return field
end

"""Pointwise trapezoidal equation defect at selected time indices, evaluated by direct summation."""
function sampled_defect(kernel, free, field, dt, indices)
    length(kernel) == length(free) == length(field) > 0 && _positive(dt) ||
        throw(ArgumentError("invalid grid for Volterra defect"))
    Base.require_one_based_indexing(kernel, free, field)
    isempty(indices) && throw(ArgumentError("no defect indices supplied"))
    scale = max(maximum(abs, free), maximum(abs, field))
    maxdefect = maximum(indices) do i
        checkbounds(field, i)
        r = field[i] - free[i]
        if i > 1
            acc = (kernel[i] * field[1] + kernel[1] * field[i]) / 2
            correction = zero(acc)
            for j = 2:(i-1)
                y = kernel[i-j+1] * field[j] - correction
                tmp = acc + y
                correction = (tmp - acc) - y
                acc = tmp
            end
            r += dt * acc
        end
        abs(r)
    end
    return iszero(scale) ? maxdefect : maxdefect / scale
end

"""Linear field seeded by equal absolute electron and ion density Fourier coefficients, without an initial beam perturbation."""
function neutral_seed_field(electron, ion, beam, ne, ni, mass_ratio, K, dt; amplitude = 1e-12)
    n = _fft_sample_count(length(electron))
    _grid(K, dt, n)
    n == length(ion) == length(beam) || throw(DimensionMismatch("characteristic grids differ"))
    all(_positive, (ne, ni, mass_ratio)) && isfinite(amplitude) && !iszero(amplitude) || throw(
        ArgumentError("densities and mass ratio must be positive and seed finite and nonzero"),
    )
    first(electron) == first(ion) == 1 ||
        throw(ArgumentError("ambient characteristic functions must be normalized"))
    t = range(; start = 0.0, step = dt, length = n)
    kernel = t .* (ne .* electron .+ (ni / mass_ratio) .* ion .+ beam)
    free = (amplitude / (im * K)) .* (ion .- electron)
    field = volterra_field(kernel, free, dt)
    indices = unique([1, 2, max(2, n ÷ 5), max(2, n ÷ 2), max(2, 4 * (n ÷ 5)), n])
    defect = sampled_defect(kernel, free, field, dt, indices)
    return (; field, defect)
end

end
