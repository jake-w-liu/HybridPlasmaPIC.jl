# The pressure equation of adiabatic electrons as a building block of its own. The steps of the
# hybrid model test the same equation with heat sources in test/integrators.
using HybridPlasmaPIC, Test, Main.TestSupport

@testset "An Euler step carries the pressure along and compresses it" begin
    for T in (Float32, Float64)
        # Waves of the wavenumbers one and two on 6 and 5 points have exact derivatives.
        g = FourierGrid((6, 5), (T(2pi), T(pi)))
        x = [2pi * (i - 1) / 6 for i = 1:6, j = 1:5]
        y = [pi * (j - 1) / 5 for i = 1:6, j = 1:5]
        gamma, dt = 1.4, 1 / 8
        p = @. 2 + cos(x) / 2 + sin(2y) / 4
        u, v = (@. 1 + sin(x) / 4), (@. cos(2y) / 2 - 1)
        advection = @. -u * sin(x) / 2 + v * cos(2y) / 2
        divergence = @. cos(x) / 4 - sin(2y)
        expected = @. p - dt * (advection + gamma * p * divergence)
        pe, velocity = T.(p), (T.(u), T.(v), fill(T(3), 6, 5))
        @test advance_electron_pressure!(pe, velocity, dt, gamma, g) === pe
        @test all(<=(1), abs.(pe - expected) ./ 64eps(T))
        before = copy(pe)
        @test advance_electron_pressure!(pe, velocity, 0, gamma, g) == before
        advance(; pe = pe, velocity = velocity, dt = dt, gamma = gamma) =
            () -> advance_electron_pressure!(pe, velocity, dt, gamma, g)
        check_inputs(
            "requires nonnegative dt" => advance(; dt = -1),
            "nonzero dt must survive" => advance(; dt = big"1e-400"),
            "γe must be finite and positive" => advance(; gamma = 0),
            "pe size (6, 4) does not match" => advance(; pe = pe[:, 1:4]),
            "ue[3] size (5, 5) does not match" =>
                advance(; velocity = (velocity[1], velocity[2], velocity[3][1:5, :])),
        )
        @test pe == before
    end
end
