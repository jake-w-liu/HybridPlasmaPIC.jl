# Analysis consumes completed time samples only. No pole/eigenvector arguments.
using FFTW: fft
function _samples(t, fields, n, d, dt, p)
    length(t) == size(fields, 2) &&
        length(t) >= 3 &&
        all(isfinite, t) &&
        all(isfinite, fields) &&
        isfinite(dt) &&
        dt > 0 || throw(ArgumentError("invalid time history"))
    sample = t[2] - t[1]
    sample > 0 && all(x -> isapprox(x, sample; rtol = 2e-12, atol = 0), diff(t)) ||
        throw(ArgumentError("snapshots must be strictly increasing and uniformly spaced"))
    return sample, fold(fields, n, d, p)
end
function _slope(x, y)
    dx = x .- sum(x) / length(x)
    return dot(dx, y .- sum(y) / length(y)) / sum(abs2, dx)
end

"""Unseeded exact DMD on one parity's six-field source snapshots. Rank is cut
at 1e-12 of the leading singular value. Return positive-frequency components
sorted by their fitted final amplitude, before any comparison to a pole."""
function pulse_dmd(t, fields, n, d, dt, p; window = 300.0, ranks = (20, 40, 60, 80))
    sample, F = _samples(t, fields, n, d, dt, p)
    isfinite(window) && window > 0 && !isempty(ranks) && all(r -> r isa Int && r > 0, ranks) ||
        throw(ArgumentError("invalid DMD window/rank"))
    keep = findall(>=(last(t) - window), t)
    length(keep) >= 4 || throw(ArgumentError("short DMD window"))
    x = F[:, keep]
    ts = t[keep] .- t[first(keep)]
    amp = [norm(c) for c in eachcol(x)]
    all(>(0), amp) || throw(ArgumentError("zero sector field in DMD window"))
    trend = _slope(ts, log.(amp))
    x .*= transpose(exp.(-trend .* ts))
    decomp = svd(x[:, 1:end-1])
    sing = decomp.S
    limit = count(>(1e-12 * sing[1]), sing)
    function solve(requested)
        r = min(requested, limit)
        u = view(decomp.U, :, 1:r)
        cross = (view(x, :, 2:size(x, 2)) * view(decomp.V, :, 1:r)) ./ transpose(sing[1:r])
        e = eigen(u' * cross)
        phi = cross * e.vectors
        projected = u * e.vectors
        observed = log.(complex.(e.values)) ./ sample .+ trend
        mapped = (2 / dt) .* tanh.(observed .* (dt / 2))
        init = pinv(phi; rtol = 1e-10) * view(x, :, 1)
        logamp = [
            log(abs(init[j]) * norm(view(phi, :, j))) + real(observed[j]) * last(ts) for
            j in eachindex(init)
        ]
        order = filter(
            j -> imag(mapped[j]) > 0 && isfinite(mapped[j]) && isfinite(logamp[j]),
            sortperm(logamp; rev = true),
        )
        best = maximum(logamp)
        residual = [
            norm(view(phi, :, j) .- e.values[j] .* view(projected, :, j)) / norm(view(phi, :, j)) for j in order
        ]
        return (;
            requested,
            rank = r,
            relative_singular = sing[r] / sing[1],
            mapped = mapped[order],
            observed = observed[order],
            amplitude = exp.(logamp[order] .- best),
            modes = phi[:, order],
            residual,
        )
    end
    return (; times = (t[first(keep)], last(t)), trend, singular = sing, fits = solve.(ranks))
end

"""Hann-window electric amplitude (both frequency signs), normalized by the
initial magnetic norm of the same parity; mapped band, not an all-mode claim."""
function band_amplitudes(t, fields, n, d, dt, p; lo = 0.8, hi = 1.05, window = 128.0, stride = 20.0)
    sample, F = _samples(t, fields, n, d, dt, p)
    width = round(Int, window / sample)
    width += isodd(width)
    0 < lo < hi && 4 <= width <= length(t) && stride >= sample ||
        throw(ArgumentError("invalid band window"))
    m = n * d ÷ 2
    normb = norm(view(F, 3m+1:6m, 1))
    normb > 0 || throw(ArgumentError("no initial magnetic pulse"))
    w = 0.5 .- 0.5 .* cospi.(2 .* (0:width-1) ./ (width - 1))
    ω = 2π .* min.(0:width-1, width:-1:1) ./ (width * sample)
    shift = 2 / dt
    mask = findall(x -> shift * atan(lo / shift) <= x <= shift * atan(hi / shift), ω)
    length(mask) >= 4 || throw(ArgumentError("too few Fourier bins in target band"))
    centers = Float64[]
    amplitudes = Float64[]
    for i = 1:round(Int, stride / sample):length(t)-width+1
        band = fft(view(F, 1:3m, i:i+width-1) .* transpose(w), 2)
        push!(centers, (t[i] + t[i+width-1]) / 2)
        push!(amplitudes, sqrt(sum(abs2, view(band, :, mask)) / (width * sum(abs2, w))) / normb)
    end
    return (; centers, amplitudes, normb)
end
