include("base.jl")
using Random
@testset "Binade pruning has the exact rational result" begin
    rng = Xoshiro(188)
    T = Float32
    sample() = reinterpret(T, rand(rng, UInt32(0):UInt32(0x7f7fffff)))
    draw() = rand(rng, Bool) ? sample() : -sample()
    for i = 1:2500
        h = max(nextfloat(zero(T)), sample())
        e, j, x = draw(), draw(), draw()
        scale = max(abs(x), one(T))
        tol = sample()
        w = (;
            h,
            tolerance = tol,
            electric_scale = scale,
            old = (; E = ([x],)),
            endpoint = (; E = ([e],), J = ([j],)),
        )
        d = gcd(Q(eps(e)), Q(h) * Q(eps(j)))
        possible = abs(Q(x) - round(Q(x) / d) * d) <= Q(tol) * Q(scale)
        @test H._implicit_em_axial_binades(w) == possible
    end
end
@testset "Restricted linear budgets keep the previous interval" begin
    for force in (false, true), sgn in (-1, 1)
        low = high = lost = won = 0
        for max_linear = 1:24
            T = Float32
            sk, ps, dt = varying(T, (3,), 12, 1, 0, :slow, 12, force, 14)
            for p in ps
                p.q *= sgn
            end
            st = ImplicitEMPICStepper(
                sk.g,
                CIC(),
                ps;
                mobile = [false, true, true],
                c = 2,
                reduce_turns = true,
                component_forcing = force,
                nonlinear_atol = 128eps(T),
                nonlinear_rtol = 0,
                max_linear,
                max_jv_shrink = 0,
            )
            init!(st, ps)
            before = state(st, ps)
            a = advance(st, ps, dt)
            if a != :ok
                @test isempty(differences(before, state(st, ps)))
                low += 1
                continue
            end
            high += 1
            old = state(st, ps)
            b = advance(st, ps, dt / 16)
            @test !st.busy
            if b != :ok
                lost += 1
                @test isempty(differences(old, state(st, ps)))
                @test step!(st, ps, zero(T)) === st
                @test isempty(
                    differences(
                        contents(implicit_em_diagnostics(st, ps).last_report),
                        contents(st.last_report),
                    ),
                )
                continue
            end
            won += 1
            r = implicit_em_diagnostics(st, ps).last_report
            @test r.delta_kinetic < 0 && r.particle_work < 0
            @test r.energy_change == sum(r.defects)
            @test r.linear_iterations <= r.newton_iterations * max_linear
            @test r.residual_evaluations ==
                  2 + 2r.newton_iterations + r.linear_iterations + r.backtracks
        end
        @show force sgn low high lost won
        @test won > 0 && lost > 0
    end
end
