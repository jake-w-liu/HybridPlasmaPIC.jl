using HybridPlasmaPIC, Test, Serialization, LinearAlgebra, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
function model(T, n, mask)
    g = FourierGrid(n, T.(n))
    ps = [ParticleSet{length(n),T}(3; q, m = 1) for q in (1, -1)]
    large = T(2)^(precision(T) + 5)
    for p in ps
        p.x[1] .= (0, 1, 2)
        p.weight .= (large, 1, large)
    end
    ps[1].v[3] .= (1, 1, -1)
    st = ImplicitEMPICStepper(
        g,
        CIC(),
        ps;
        mobile = [true, iszero(mask & 1)],
        reduce_turns = !iszero(mask & 2),
        component_forcing = !iszero(mask & 4),
        nonlinear_atol = 1 / 4,
        nonlinear_rtol = 0,
    )
    st.fields.E[3][2] = 1
    init!(st, ps)
    return st, ps, inv(8large)
end
@testset "historical complete turns and corrected work" begin
    prior = get(ENV, "HPIC_WRITE_PLANES", "0") == "1"
    println("source ", pathof(HybridPlasmaPIC))
    for T in (Float32, Float64), n in ((3,), (3, 5)), mask = 0:7
        st, ps, h = model(T, n, mask)
        stem = joinpath(@__DIR__, "hist-$(T)-$(length(n))-$(mask)")
        if prior
            step!(st, ps, h)
            r = implicit_em_diagnostics(st).last_report
            @test r.newton_iterations == 0
            @test r.raw_work == r.particle_work == h
            @test r.current_work != r.raw_work
            mask == 1 && println(
                "prior ",
                T,
                " ",
                n,
                " raw/h ",
                r.raw_work / h,
                " projected/h ",
                r.current_work / h,
            )
            save_checkpoint(stem * ".chk", st, ps)
            archive_run(stem * ".run", st, ps; rng_seed = 9)
        else
            ref = deserialize(stem * ".chk")
            @test ref.schema == mask + 1
            for (loader, suffix) in ((load_checkpoint!, ".chk"), (load_archive!, ".run"))
                loader(st, ps, stem * suffix)
                r = implicit_em_diagnostics(st).last_report
                @test r.raw_work == r.particle_work == h
                @test r.current_work == ref.last_report.current_work != r.raw_work
                @test st.fields.J == ref.fields.J && st.fields.Jraw == ref.fields.Jraw
                @test step!(st, ps, h) === st
                @test st.fields.J == st.fields.Jraw
                @test st.last_report.current_work == st.last_report.raw_work == h
                @test step!(st, ps, zero(T)) === st
            end
        end
    end
end
