using Serialization
include(joinpath(@__DIR__, "src/test/device/support/cuda_implicit_yee_em.jl"))
function p18s(case, empty = false)
    if case in (:periodic, :winding)
        ps = case === :winding ? winding_sample() : signed_case()
        empty && (ps = [ParticleSet{1,Float64}(0; q = p.q, m = p.m) for p in ps])
        st =
            case === :winding ? winding_model(ps; variable = true, proper = true, nodal = true) :
            coupled(ps; response_frequency = 1.0, variable_dt = true)
        return init!(st)
    end
    p = ParticleSet{1,Float64}(empty ? 0 : 2; q = -1, m = 2)
    if !empty
        p.x[1] .= [0.015625, 3.9375]
        p.v[1] .= [-0.3125, 0.625]
        p.v[2] .= [0.25, -0.125]
        p.weight .= 0.0625
    end
    return cuda_yee_pec_em_stepper(
        (8,),
        (4.0,),
        resident(p);
        dt = 1 / 8,
        c = 2.0,
        relativistic = true,
        left_electric = 0.125,
        implicit = (atol = 1e-13, rtol = 1e-13, max_iterations = 64),
        subcycles = 2,
        variable_dt = true,
    )
end
function continue93(action, dir)
    @testset "fresh cross-version raw and archive continuation" begin
        mkpath(dir)
        for case in (:periodic, :winding, :pec)
            snap = case === :pec ? cuda_yee_em_host_snapshot : snapshot
            st = p18s(case)
            for (j, h) in enumerate((1 / 8, 1 / 16, 1 / 32))
                prefix = joinpath(dir, string(case, j))
                if action == "write"
                    serialize(prefix * ".host", snap(st))
                    save_checkpoint(prefix, st)
                    archive_run(prefix * ".arc", st; rng_seed = 93)
                    step!(st; dt = h)
                    serialize(prefix * ".next", snap(st))
                else
                    @assert action == "read"
                    s = deserialize(prefix * ".host")
                    t = deserialize(prefix * ".next")
                    @test s.step == j - 1
                    @test s.runtime.cuda != string(pkgversion(CUDA))
                    for (restore, path) in
                        ((load_checkpoint!, prefix), (load_archive!, prefix * ".arc"))
                        dest = p18s(case, true)
                        if case === :pec
                            restore(dest, path; resize = true)
                        else
                            restore(dest, path)
                        end
                        got = snap(dest)
                        @test isequal((; got..., runtime = s.runtime), s)
                        got = snap(step!(dest; dt = h))
                        @test isequal((; got..., runtime = t.runtime), t)
                    end
                end
            end
            println((; case, action))
            flush(stdout)
        end
    end
end
continue93(ARGS[1], joinpath(@__DIR__, ARGS[2]))
