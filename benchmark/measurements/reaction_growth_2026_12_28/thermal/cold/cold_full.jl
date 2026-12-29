include("cold.jl")
function tiny(T, moving, stock, speed, area)
    g = FourierGrid((4,), (one(T),))
    u = T(moving ? 1 : 0)
    ps = [ParticleSet{1,T}(2; q = -1, m = 1), ParticleSet{1,T}(2; q = 1, m = 4)]
    for (s, p) in enumerate(ps)
        p.weight .= T(1 / 4)
        p.id .= 2 * (s - 1) .+ (1:2)
        p.x[1] .= T[1/4, 3/4]
    end
    ps[1].v[2] .= T(speed) + u
    rng = Xoshiro(0, 0, 1, 0)
    oracle = copy(rng)
    @test iszero(rand(oracle, T)) && iszero(rand(oracle, T))
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = T(stock),
        cross_section = area,
        E_iz = 0,
        neutral_velocity = (zero(T), u, zero(T)),
        rng,
    )
    return init!(st, ps), ps
end
@testset "Two untagged subnormal draws" begin
    mktempdir() do dir
        for T in (Float32, Float64), moving in (false, true)
            tinyarea = nextfloat(zero(T))
            for (stock, speed) in (
                (3 // 4, 5 // 8),
                (5 // 4, 7 // 16),
                (3 // 4, 3 // 8),
                (5 // 4, 3 // 8),
                (1 // 1, 3 // 4),
            )
                accepted = max(stock, 1) * speed > 1 // 2
                full = tiny(T, moving, stock, speed, one(T))
                step!(full..., one(T))
                ck = merge(H._checkpoint_state(full...), (cross_section = tinyarea,))
                @test ck.last.events == 2 && iszero(ck.last.kinetic_loss)
                direct = tiny(T, moving, stock, speed, tinyarea)
                step!(direct..., one(T))
                @test direct[1].last.events == (stock * speed > 1 // 2 ? 2 : 0)
                for archived in (false, true)
                    dst = tiny(T, moving, stock, speed, tinyarea)
                    @test decide(dst..., joinpath(dir, "tiny"), ck, archived) == accepted
                    if accepted
                        @test isequal(H._checkpoint_state(dst...), ck)
                        step!(dst..., zero(T))
                        @test isequal(H._checkpoint_state(dst...), ck)
                        save_checkpoint(joinpath(dir, "again"), dst...)
                        dst2 = tiny(T, moving, stock, speed, tinyarea)
                        load_checkpoint!(dst2..., joinpath(dir, "again"))
                        @test isequal(H._checkpoint_state(dst2...), ck)
                    end
                end
            end
        end
    end
end
