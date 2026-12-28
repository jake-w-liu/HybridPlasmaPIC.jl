function specialdirections(T)
    M = ldexp(one(T), precision(T) + 4)
    for (i, (v, u)) in enumerate((
            ((one(T), T(2), T(7)), (M, M, T(7))),
            ((one(T), T(2), T(7)), (T(1), T(2), M)),
            ((T(3), T(1 / 8), T(1)), (-M, T(1), T(7))),
        )),
        (mass, target) in ((1, 1), (1, 3), (7, 1)),
        turn = -1:7

        g = FourierGrid((2,), (one(T),))
        p = first(together(g, spread(1); speed = 0))
        p = Fixtures.particles(T, collect(v); m = mass)
        rng = Fixtures.Draws(
            fill(:normal => 0, 3)...,
            :uniform => 0.5,
            :uniform => (turn < 0 ? 0 : 0.5),
            :uniform => (turn < 0 ? 0.321 : turn / 8),
        )
        collide_neutral_mcc!(p, 1; nσ = 1, T_n = 0, m_n = target, u_n = u, rng)
        z = turn < 0 ? -1 : 0
        axis = turn < 0 ? (0, 0, z) : (sign(cospi(turn / 4)), sign(sinpi(turn / 4)), 0)
        direction = map(BigFloat, axis)
        unit = sqrt(sum(abs2, direction))
        rel = map(-, map(BigFloat, v), map(BigFloat, u))
        speed = sqrt(sum(abs2, rel))
        ref = map(v, u, direction) do vi, ui, di
            T((mass * BigFloat(vi) + target * (BigFloat(ui) + speed * di / unit)) / (mass + target))
        end
        @test map(only, p.v) == ref
    end
end
@testset "Discrete directions compared with independent 256-bit kinematics" begin
    for T in (Float32, Float64)
        specialdirections(T)
    end
end
