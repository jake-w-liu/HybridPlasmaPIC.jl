# The rows of a heat map through the faces of the cells.
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const LIMIT = (; electron_mass = 0.01, alpha = 0.3)
const CLOSURES = (
    single = FaceFluxLimitedConductingElectrons(5 / 3; kappa = 0.1, LIMIT...),
    joint = JointFaceFluxLimitedConductingElectrons(
        5 / 3;
        kappa_parallel = 0.1,
        kappa_perpendicular = 0.01,
        magnetic_scale = 0.6,
        reference_temperature = 0.8,
        LIMIT...,
    ),
)

# A row that keeps an exact quotient of every cell needs numbers of many thousand bits.
@testset "Two rows conserve heat, raise entropy and stay short, $name" for name in keys(CLOSURES)
    closure, rng, g = CLOSURES[name], Xoshiro(23), FourierGrid((5, 4), (1.0, 0.7))
    draw(least) = least .+ rand(rng, g.n...)
    density, B = draw(0.5), ntuple(_ -> draw(-0.5), 3)
    work, spacing = H._conduction_storage(g, closure), map(Q, g.dx)
    cap = Q(closure.α)^2 / Q(closure.electron_mass)
    # Nine tenths of the largest step that the model accepts.
    decay = Float64(H._face_conduction_decay(closure, minimum(density), g))
    scale = Q(0.9 * (closure.γ - 1) / 2decay)
    entropy(p) = sum(@. density * log(BigFloat(p / Q(density))))
    bits(x) = ndigits(numerator(x); base = 2) + ndigits(denominator(x); base = 2)
    pressure = draw(0.1)
    for _ = 1:2
        out = zeros(Q, g.n)
        fraction = H._face_conduction_euler!(
            out,
            pressure,
            density,
            work,
            spacing,
            closure,
            B,
            cap,
            scale,
            Float64,
        )
        @test 0 < fraction < 1
        @test sum(out) == sum(Q, pressure)
        @test all(>(0), out)
        @test entropy(out) > entropy(pressure)
        @test maximum(bits, out) < 3000
        pressure = out
    end
end

# The documented laws in ordinary numbers. `ahead(a, d, s)` is the array `a` in the next cell along
# the axis d for s = 1, and in the one before it for s = -1.
ahead(a, d, s) = circshift(a, ntuple(k -> k == d ? -s : 0, 2))
saturated(c, p, T) = @. c.α * p * sqrt(T / c.electron_mass)

function expected_step(c::FaceFluxLimitedConductingElectrons, p, n, B, dx, h)
    T, out = p ./ n, copy(p)
    cap = saturated(c, p, T)
    for d = 1:2
        other = ahead(T, d, 1)
        flux, limit = c.κ .* (T .- other) ./ dx[d], ifelse.(T .> other, cap, ahead(cap, d, 1))
        flux = @. flux * limit / (limit + abs(flux))
        out .+= h / dx[d] .* (ahead(flux, d, -1) .- flux)
    end
    return out
end

function expected_step(c::JointFaceFluxLimitedConductingElectrons, p, n, B, dx, h)
    T, square = p ./ n, sum(b -> b .^ 2, B)
    difference, cap = c.κ_parallel - c.κ_perpendicular, saturated(c, p, T)
    growth = @. min((T / c.reference_temperature)^(5 / 2), 1)
    function tensor(i, j)
        across = @. ((i == j) * square - B[i] * B[j]) / (square + c.magnetic_scale^2)
        return growth .* (c.κ_parallel * (i == j) .- difference .* across)
    end
    # The heat that both axes bring to each cell from its neighbors on one side.
    entering = map((-1, 1)) do s
        other = map(d -> ahead(T, d, s), (1, 2))
        mean = map(T2 -> (@. 2 * T * T2 / (T + T2)), other)
        slope = map((m, T2, width) -> (@. m * s * (1 / T - 1 / T2) / width), mean, other, dx)
        return map(d -> s / 2 .* mean[d] .* sum(e -> tensor(d, e) .* slope[e], 1:2), (1, 2))
    end
    # A cell gives heat to its neighbor or takes it from there.
    demand = map((1, 2)) do d
        return sum(zip((-1, 1), entering)) do (s, q)
            max.(-q[d], 0) .+ ahead(max.(q[d], 0), d, -s)
        end
    end
    outflow = sqrt.(demand[1] .^ 2 .+ demand[2] .^ 2)
    room = @. p / (2h * (demand[1] / dx[1] + demand[2] / dx[2]))
    limiter, out = min.(cap ./ (cap .+ outflow), room), copy(p)
    for (s, q) in zip((-1, 1), entering)
        donors = map(d -> ifelse.(q[d] .> 0, ahead(limiter, d, s), limiter), (1, 2))
        for d = 1:2
            heat = h / dx[d] .* min.(donors...) .* q[d]
            out .+= heat .- ahead(heat, d, -s)
        end
    end
    change = out ./ p .- 1
    gain, loss = sum(n .* change), sum(n .* change .^ 2)
    return gain < loss ? p .+ gain / loss .* (out .- p) : out
end

@testset "A step follows the documented law for any density and field, $name" for name in
                                                                                  keys(CLOSURES)
    closure, rng, g = CLOSURES[name], Xoshiro(29), FourierGrid((5, 4), (1.0, 0.7))
    draw(least) = least .+ rand(rng, g.n...)
    work, cap = H._conduction_storage(g, closure), Q(closure.α)^2 / Q(closure.electron_mass)
    # In the long step the pressure limits the outflow of some cells of the joint law, and its
    # entropy limits the whole step.
    for h in (1e-3, 1.0)
        pressure, density, B = draw(0.1), draw(0.5), ntuple(_ -> draw(-0.5), 3)
        out, spacing = zeros(Q, g.n), map(Q, g.dx)
        state = (pressure, density, work, spacing, closure, B)
        H._face_conduction_euler!(out, state..., cap, Q(h), Float64)
        expected = expected_step(closure, pressure, density, B, g.dx, h)
        @test maximum(abs, out - expected) <= 1e-13
        @test maximum(abs, expected - pressure) >= 1e-3
    end
end

# Hot and cold cells alternate. A hot cell loses 2 through each face with one conductivity. With
# separate ones and the field along x, its outflow is (4, 3). The caps are 1, and an outflow q
# takes the part q / (1 + q) of its cap.
@testset "The largest part of a cap is reported exactly, $name" for (name, closure, part) in (
    (
        "single",
        FaceFluxLimitedConductingElectrons(2.0; kappa = 1.0, electron_mass = 1.0, alpha = 1.0),
        2 // 3,
    ),
    (
        "joint",
        JointFaceFluxLimitedConductingElectrons(
            2.0;
            kappa_parallel = 1.0,
            kappa_perpendicular = 0.5,
            electron_mass = 1.0,
            alpha = 1.0,
        ),
        5 // 6,
    ),
)
    g = FourierGrid((2, 2), (1.0, 1.0))
    fraction = H._face_conduction_euler!(
        zeros(Q, 2, 2),
        [1.0 0.0; 0.0 1.0],
        ones(2, 2),
        H._conduction_storage(g, closure),
        map(Q, g.dx),
        closure,
        (ones(2, 2), zeros(2, 2), zeros(2, 2)),
        Q(closure.α)^2 / Q(closure.electron_mass),
        Q(1 // 512),
        Float64,
    )
    @test fraction == part^2
end

# The temperature is 1 in one cell and 0 elsewhere, and the reference temperature is 4. The
# conductivity along the field is therefore 1/32. Both faces of the hot cell together would lose
# 1/16. The cap is 1, so that 16/17 of this is left.
@testset "A hot cell warms the cold cells beside it and no others" begin
    g, scale, out = FourierGrid((5,), (5.0,)), Q(1 // 512), zeros(Q, 5)
    closure = JointFaceFluxLimitedConductingElectrons(
        2.0;
        kappa_parallel = 1.0,
        kappa_perpendicular = 0.5,
        reference_temperature = 4.0,
        electron_mass = 1.0,
        alpha = 1.0,
    )
    fraction = H._face_conduction_euler!(
        out,
        [1.0, 0.0, 0.0, 0.0, 0.0],
        ones(5),
        H._conduction_storage(g, closure),
        map(Q, g.dx),
        closure,
        (ones(5), zeros(5), zeros(5)),
        Q(1),
        scale,
        Float64,
    )
    @test fraction == 1 // 17^2
    # Each flux is rounded down to 128 bits.
    @test maximum(abs, out - scale * [1 / scale - 1 // 17, 1 // 34, 0, 0, 1 // 34]) <= Q(2)^-120
    @test iszero(out[3:4]) && sum(out) == 1
end

@testset "A strong transverse field suppresses heat across a cold front" begin
    g, scale, out = FourierGrid((5,), (5.0,)), Q(1 // 512), zeros(Q, 5)
    # The projection along B differs from one by less than 128-bit precision.
    closure = JointFaceFluxLimitedConductingElectrons(
        2.0;
        kappa_parallel = 1.0,
        kappa_perpendicular = 0.0,
        magnetic_scale = 2.0^-80,
        electron_mass = 1.0,
        alpha = 1.0,
    )
    fraction = H._face_conduction_euler!(
        out,
        [1.0, 0.0, 0.0, 0.0, 0.0],
        ones(5),
        H._conduction_storage(g, closure),
        map(Q, g.dx),
        closure,
        (zeros(5), ones(5), zeros(5)),
        Q(1),
        scale,
        Float64,
    )
    # Each cold neighbor receives one face flux. Both faces share the unit cap.
    square = Q(closure.magnetic_scale)^2
    conductivity = square / (1 + square)
    flux = conductivity / (1 + 2conductivity)
    @test out[2] == out[5] > 0
    @test abs(out[2] / (scale * flux) - 1) <= Q(2)^-120
    @test abs(fraction / (2flux)^2 - 1) <= Q(2)^-120
    @test iszero(out[3:4]) && sum(out) == 1
end
