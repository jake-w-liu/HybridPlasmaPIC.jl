using FFTW: fft!, ifft!
using LinearAlgebra: dot, norm

export causal_pulse, decay_fit

# First n Taylor coefficients of 1/a by Newton doubling. These are causal
# power series, not a periodic DFT approximation to an infinite-time response.
# In each cyclic product, wrapped coefficients can only enter the discarded
# low half. The retained high half solves a*b=1 mod z^(2m).
function _series_inverse(a::Vector{ComplexF64})
    n = length(a)
    b = zeros(ComplexF64, n)
    b[1] = inv(a[1])
    m = 1
    while m < n
        stop = min(2m, n)
        u, v = zeros(ComplexF64, 2m), zeros(ComplexF64, 2m)
        copyto!(u, 1, a, 1, stop)
        copyto!(v, 1, b, 1, m)
        fft!(u)
        fft!(v)
        u .*= v
        ifft!(u)
        fill!(view(u, 1:m), 0)
        fft!(u)
        u .*= v
        ifft!(u)
        @views b[m+1:stop] .= .-u[m+1:stop]
        m *= 2
    end
    return b
end

function _series_product(a::Vector{ComplexF64}, b::Vector{ComplexF64})
    n = length(a)
    n == length(b) || throw(DimensionMismatch("pulse series must have equal lengths"))
    n > 0 || throw(ArgumentError("empty pulse series"))
    count = _fft_padding(Base.checked_add(n, n - 1))
    u, v = zeros(ComplexF64, count), zeros(ComplexF64, count)
    copyto!(u, 1, a, 1, n)
    copyto!(v, 1, b, 1, n)
    fft!(u)
    fft!(v)
    u .*= v
    ifft!(u)
    return u[1:n]
end

"""
    causal_pulse(f, k; dt=0.05, tmax=220, nq=320, carrier=0.805, width=8)

Causal response to a Gaussian pulse centered at 6 widths. For each quadrature
q, trapezoidal ballistic memory gives (1+L_q)φ_q = s + L_q φ_q(0)/2,
with L_q(0)=0 and s+⟨φ_q⟩=drive. Eliminate φ_q using finite causal series
inversion; FFTs accelerate polynomial products only. The surface poles and the
frequency-domain dielectric are *not* inputs. Refine both dt and nq externally.
"""
function causal_pulse(
    f::MatchedFamily,
    k::Real;
    dt::Real = 0.05,
    tmax::Real = 220.0,
    nq::Int = 320,
    carrier::Real = 0.805,
    width::Real = 8.0,
)
    kv = ES._finite_k(k)
    !iszero(kv) && all(x -> isfinite(x) && x > 0, (dt, tmax, carrier, width)) ||
        throw(ArgumentError("need nonzero k and positive finite pulse/grid parameters"))
    nstep = round(Int, tmax / dt)
    nstep >= 2 && isapprox(nstep * dt, tmax; rtol = 8eps(Float64), atol = 0) ||
        throw(ArgumentError("tmax must span a whole number of time steps"))
    t = collect(range(0.0; step = Float64(dt), length = nstep + 1))
    drive = @. exp(-0.5 * ((t - 6width) / width)^2 + im * carrier * t)
    rule = ES._rule(nq)
    pops = ES._populations(f)
    ballast = [@. (dt * w) * t * cis(kv * u * t) for (w, u, _) in pops]
    g = zeros(ComplexF64, length(t))
    L = similar(g)
    for (x, weight) in zip(rule.x, rule.w)
        q = abs(kv) * tanpi(x / 2)
        fill!(L, 0)
        for (j, (_, _, sx)) in enumerate(pops)
            s2 = (q * sx)^2 + kv^2 * (1 - f.U^2)
            @. L += ballast[j] * exp(-0.5 * s2 * t^2)
        end
        L[1] += 1
        g .+= weight .* _series_inverse(L)
    end
    # s(0)=φ_q(0)=drive(0)/2. Half-weight at the *initial* endpoint
    # contributes −drive(0)/4*(1-g); the current-time kernel is zero.
    source = drive .+ (drive[1] / 4) .* g
    source[1] -= drive[1] / 4
    g[1] += 1
    s = _series_product(source, _series_inverse(g))
    all(isfinite, s) || error("nonfinite causal pulse")
    return (; t, drive, signal = s)
end

"""
    decay_fit(t, signal, start, stop)

Complex least squares on the measured post-pulse signal: amplitude times
exp[(iω_r−Γ)(t−start)]. This is a diagnostic of the *generated* response;
the signal is never constructed from a fitted decay or an archived pole.
"""
function decay_fit(t, signal, start::Real, stop::Real)
    length(t) == length(signal) &&
        !isempty(t) &&
        isfinite(start) &&
        isfinite(stop) &&
        first(t) <= start < stop <= last(t) || throw(ArgumentError("invalid decay window"))
    all(isfinite, t) && all(isfinite, signal) && all(diff(t) .> 0) ||
        throw(ArgumentError("need finite data on an increasing grid"))
    keep = findall(x -> start <= x <= stop, t)
    length(keep) >= 4 || throw(ArgumentError("too few decay samples"))
    x, y = t[keep] .- start, signal[keep]
    dt = x[2] - x[1]
    all(h -> isapprox(h, dt; rtol = 1e-10), diff(x)) ||
        throw(ArgumentError("need uniform decay samples"))
    scale = norm(y)
    previous = view(y, 1:length(y)-1)
    # Least-squares one-step progression is pole-independent and doesn't need
    # the first and last samples of the fit window to be nonzero.
    step = dot(previous, view(y, 2:length(y))) / sum(abs2, previous)
    isfinite(scale) && scale > 0 && isfinite(step) && abs(step) > 0 ||
        throw(ArgumentError("uninformative signal"))
    lambda = log(complex(step)) / dt
    for i = 1:30
        v = exp.(lambda .* x)
        A = dot(v, y) / sum(abs2, v)
        r = y .- A .* v
        dv = (A .* x) .* v
        # Eliminate the complex amplitude variation from the Gauss–Newton step.
        dv .-= (dot(v, dv) / sum(abs2, v)) .* v
        dlambda = dot(dv, r) / sum(abs2, dv)
        isfinite(dlambda) || error("singular decay fit")
        if abs(dlambda) <= 1e-13
            return (
                frequency = imag(lambda),
                damping = -real(lambda),
                relative_fit_error = norm(r) / scale,
            )
        end
        lambda += dlambda
    end
    error("decay fit did not converge")
end
