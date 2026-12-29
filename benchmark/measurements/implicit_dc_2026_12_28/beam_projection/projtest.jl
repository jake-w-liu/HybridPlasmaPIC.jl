@testset "A projected axial miss can require an earlier beam correction" begin
    # The nearest raw Ampere targets pass, but their projected
    # fields can still fail. Delaying a shift until the next Newton
    # update can make only the worse signed kick pass the linear test.
    T = Float32
    Q = Rational{BigInt}
    for sign in (-1, 1), forcing in (false, true)
        function build()
            m = T(2)^28
            ps = [
                ParticleSet{1,T}(3; q = sign * q, m = mass) for
                (q, mass) in ((-1, m), (1, m), (1, 4m))
            ]
            for (s, p) in enumerate(ps)
                p.x[1] .= (0, 1, 2)
                p.weight .= (8192, 1 / 2, 8192) .* (1, 1023 / 1024, 1 / 1024)[s]
                s > 1 && (p.v[1] .= (1, 1, -1))
            end
            st = ImplicitEMPICStepper(
                FourierGrid((3,), (T(3),)),
                CIC(),
                ps;
                mobile = [false, true, true],
                c = 2,
                reduce_turns = true,
                nonlinear_rtol = 0,
                nonlinear_atol = 128eps(T),
                max_jv_shrink = 0,
                component_forcing = forcing,
            )
            init!(st, ps)
            return st, ps
        end
        function advance!(st, ps)
            iszero(st.step[]) && return step!(st, ps, T(12))
            opening = copy(st.fields.E[1])
            h = T(12 / 64)
            step!(st, ps, h)
            r = st.last_report
            target = Q.(opening) .- Q(h) .* Q.(st.fields.J[1])
            err = maximum(a -> maximum(abs, Q.(a) .- target), (st.work.z[19:21], st.fields.E[1]))
            @test err <= Q(r.tolerance) * Q(r.scales[2])
            @test r.electric_residual == T(err / Q(r.scales[2]))
            @test r.velocity_residual <= eps(T)
            @test r.delta_kinetic < 0 && r.particle_work < 0
            @test abs(r.delta_kinetic - r.particle_work) <= abs(r.particle_work) / 8
            @test r.energy_change == sum(r.defects)
            @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
            @test r.linear_iterations <= r.newton_iterations * st.controls.max_linear
            @test r.residual_evaluations ==
                  2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
        end
        check_restart(build, advance!)
    end
end
