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
