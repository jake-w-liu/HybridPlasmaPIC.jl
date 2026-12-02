module OnsetMeasurement

# Shared single-mode fit used by the package's production wave-history validation.
include(joinpath(@__DIR__, "..", "..", "..", "validation", "mode_history.jl"))

function _biquad!(x, gain, a1, a2)
    # Unit-DC-gain section with steady initial state for constant input.
    z1 = (1 - gain) * first(x)
    z2 = (gain - a2) * first(x)
    for i in eachindex(x)
        v = x[i]
        y = gain * v + z1
        z1 = 2gain * v - a1 * y + z2
        z2 = gain * v - a2 * y
        x[i] = y
    end
    return x
end

"""Zero-phase fourth-order digital Butterworth measurement filter (odd end extension)."""
function measure_lowpass(series, dt::Float64, cutoff::Float64)
    Base.require_one_based_indexing(series)
    isfinite(dt) && dt > 0 && isfinite(cutoff) && 0 < cutoff * dt < Float64(pi) ||
        throw(ArgumentError("angular filter cutoff must be strictly between zero and Nyquist"))
    all(isfinite, series) || throw(ArgumentError("nonfinite field sample"))
    # 3 * (2*nsections + 1), the odd-reflection length for this filter.
    pad = 15
    length(series) > pad || throw(ArgumentError("need more than $pad samples to filter"))
    z =
        ComplexF64.(
            vcat(
                2first(series) .- series[(pad+1):-1:2],
                series,
                2last(series) .- series[(end-1):-1:(end-pad)],
            )
        )
    k = tan(cutoff * dt / 2)
    for _ = 1:2
        for invQ in (2cos(pi / 8), 2cos(3pi / 8))
            norm = 1 / (1 + k * invQ + k^2)
            _biquad!(z, k^2 * norm, 2 * (k^2 - 1) * norm, (1 - k * invQ + k^2) * norm)
        end
        reverse!(z)
    end
    all(isfinite, z) || throw(ArgumentError("nonfinite filtered field"))
    return z[(1+pad):(end-pad)]
end

function fit_window(filtered, dt::Float64, lower::Float64, upper::Float64)
    0 <= lower < upper <= 1 ||
        throw(ArgumentError("fit-window fractions must satisfy 0 ≤ lower < upper ≤ 1"))
    # Compare actual sample times, as in the paper's strict-interior window.
    times = range(; start = 0.0, step = dt, length = length(filtered))
    lo = searchsortedlast(times, lower * last(times)) + 1
    hi = searchsortedfirst(times, upper * last(times)) - 1
    return _fit_mode_history(@view(filtered[lo:hi]), dt)
end

end
