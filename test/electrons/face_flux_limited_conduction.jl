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
