# CPU reference for the 3x3 transverse pulse in gauss/device/lines/curl/curl.jl.
# No device state is read, stepped or modified.
using HybridPlasmaPIC, Test

function derivatives(a, k)
    return ntuple(2) do d
        shift = ntuple(j -> Int(j == d), 2)
        (circshift(a, -1 .* shift) .- circshift(a, shift)) .* (k[d] / sqrt(big(3)))
    end
end

function equations(seed, e, b, h, c, k)
    dx, dy = derivatives((e .+ seed) ./ 2, k)
    bxx, bxy = derivatives(b[1], k)
    byx, byy = derivatives(b[2], k)
    faraday = max(maximum(abs, b[1] .+ h .* dy), maximum(abs, b[2] .- h .* dx))
    ampere = maximum(abs, (e .- seed) .- (h * c^2 / 2) .* (byx .- bxy))
    return max(faraday, ampere), maximum(abs, bxx .+ byy)
end

# On a three-node axis the mean and the single nonzero |k| have
# projectors P and I-P. The two projectors commute across axes.
function exact_midpoint(seed, c, h, k)
    means(d) = ntuple(j -> j == d ? 3 : 1, 2)
    a = map(x -> (x * c * h / 2)^2, k)
    x, y = ntuple(d -> repeat(sum(seed; dims = d) ./ 3, means(d)...), 2)
    dc = sum(seed) / 9
    mid =
        dc .+ (x .- dc) ./ (1 + a[2]) .+ (y .- dc) ./ (1 + a[1]) .+
        (seed .- x .- y .+ dc) ./ (1 + sum(a))
    dx, dy = derivatives(mid, k)
    return 2 .* mid .- seed, (-h .* dy, h .* dx)
end

function pulse(T)
    level = T(eps(T) / eps(Float64))
    c = BigFloat(T === Float32 ? 0x1p-20 : 0x1p-32)
    tiny = trials = 0
    low, high = Inf, 0.0
    maxwell = divb = ideal = difference = zero(BigFloat)
    for axis = 1:2,
        location = 1:3,
        sign in (-1, 1),
        divisor in (64, 16, 8, 4, 2, 1),
        h in (1, 2, 4, 8, 16, 32)

        L = ntuple(d -> T(3 * (d == axis ? 0x1p58 : 0x1p-7)), 2)
        e0 = zeros(T, 3, 3)
        a = axis == 1 ? e0 : transpose(e0)
        a[:, 1] .= sign * eps(T) / divisor
        a[location, :] .= level
        seed = BigFloat.(e0)
        k = map(z -> 2big(pi) / z, L)
        wave = HybridPlasmaPIC.SpectralOperators._fourier_metadata((3, 3), L).kvec
        stored = map(v -> BigFloat(v[2]), wave)
        # The first Faraday update has one exactly zero line. Every
        # other response, including its midpoint, must be normal.
        dx, dy = derivatives(seed, stored)
        proposal = (T.(-h .* dy), T.(h .* dx))
        for field in proposal
            @assert all(v -> iszero(v) || (isfinite(v) && abs(v / 2) >= floatmin(T)), field)
        end
        b = map(x -> BigFloat.(x), proposal)
        for freq in (stored, k)
            e1, b1 = exact_midpoint(seed, c, h, freq)
            ideal = max(ideal, equations(seed, e1, b1, h, c, freq)...)
            # At the level there is no direct transverse difference.
            # The full coupled solution has a small cross-axis response.
            line = axis == 1 ? b1[1][location, 2:3] : b1[2][2:3, location]
            @assert line[1] == -line[2] && !iszero(line[1])
            if freq === stored
                z = abs(line[1])
                low, high = min(low, Float64(z)), max(high, Float64(z))
                tiny += iszero(T(z))
            end
            err, div = equations(seed, seed, b, h, c, freq)
            maxwell = max(maxwell, err / eps(T))
            divb = max(divb, div / eps(T))
            difference = max(
                difference,
                maximum(abs, seed .- e1),
                maximum(abs, b[1] .- b1[1]),
                maximum(abs, b[2] .- b1[2]),
            )
        end
        trials += 1
    end
    println((;
        T,
        trials,
        tiny,
        low,
        high,
        maxwell = Float64(maxwell),
        divb = Float64(divb),
        exact = Float64(ideal),
        deviation = Float64(difference),
    ))
    @test trials == 432
    @test tiny == (T === Float32 ? trials : 0)
    @test ideal < big"1e-80"
    @test maxwell < 64
    @test divb < 256
end

@testset "Host vacuum proposals on both orientations" begin
    setprecision(BigFloat, 384) do
        pulse(Float32)
        pulse(Float64)
    end
end
