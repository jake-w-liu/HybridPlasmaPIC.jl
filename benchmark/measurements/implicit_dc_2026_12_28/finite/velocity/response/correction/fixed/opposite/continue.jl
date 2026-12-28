using Test, HybridPlasmaPIC, Serialization, LinearAlgebra, FFTW
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
using Main.TestSupport: contents, differences
const H = HybridPlasmaPIC
const action, dir = ARGS
@assert action in ("before", "write", "read")
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
mkpath(dir)
@testset "Unequal intervals in a fresh process" begin
    T = Float32
    # Both mobile streams start at nodes with four nominal turns.
    # On the shorter interval even the nearest axial field can fail at
    # the unmodified kick and at its neighbor toward zero mean current.
    for sign in (-1, 1), forcing in (false, true)
        function build()
            m = T(2)^26
            ps = [
                ParticleSet{1,T}(3; q = sign * q, m = mass) for
                (q, mass) in ((-1, m), (1, m), (1, 4m))
            ]
            for (s, p) in enumerate(ps)
                p.x[1] .= (0, 1, 2)
                p.weight .= (1, 16384, 16384) .* (1, 3 / 4, 1 / 4)[s]
                s > 1 && (p.v[1] .= (1, -1, 1))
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
            velocity = map(p -> copy(p.v[1]), ps[2:3])
            h = T(12 / 64)
            step!(st, ps, h)
            r = st.last_report
            Q = Rational{BigInt}
            target = Q.(opening) .- Q(h) .* Q.(st.fields.J[1])
            limit = Q(r.tolerance) * Q(r.scales[2])
            for field in (st.work.z[19:21], st.fields.E[1])
                @test maximum(abs, Q.(field) .- target) <= limit
            end
            for (v, p) in zip(velocity, ps[2:3])
                @test p.v[1][2] > v[2] && p.v[1][3] < v[3]
            end
            @test r.velocity_residual <= eps(T)
            @test r.delta_kinetic < 0 && r.particle_work < 0
            @test abs(r.delta_kinetic - r.particle_work) <= abs(r.particle_work) / 100
            @test r.energy_change == sum(r.defects)
            @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
            @test r.linear_iterations <= r.newton_iterations * st.controls.max_linear
            @test r.residual_evaluations ==
                  2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
        end

        prefix = joinpath(dir, string(sign, "-", forcing))
        if action != "read"
            st, ps = build()
            advance!(st, ps)
            tag = prefix * action
            save_checkpoint(tag * ".raw", st, ps)
            archive_run(tag * ".archive", st, ps; rng_seed = 48)
            @test st.step[] == 1
            if action == "write"
                advance!(st, ps)
                serialize(prefix * ".end", H._checkpoint_state(st, ps))
            end
        else
            expected = deserialize(prefix * ".end")
            for tag in ("before", "write"),
                (reader, suffix) in ((load_checkpoint!, ".raw"), (load_archive!, ".archive"))

                st, ps = build()
                reader(st, ps, prefix * tag * suffix)
                @test st.step[] == 1
                advance!(st, ps)
                @test isempty(
                    differences(contents(H._checkpoint_state(st, ps)), contents(expected)),
                )
            end
        end
    end
end
