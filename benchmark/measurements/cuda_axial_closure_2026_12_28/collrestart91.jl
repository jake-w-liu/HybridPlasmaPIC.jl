function coll91(T, ratio, tilt)
    g = FourierGrid((4,), (T(4),))
    law = CGLElectrons{T}(T(ratio), one(T))
    model = HybridModel(law; nfloor = 1e-5)
    inner = HybridStepper(g, model, CIC(), 0)
    foreach(fill!, inner.fields.B, (one(T), T(tilt), zero(T)))
    ps = ParticleSet{1,T}(4; q = 1.0, m = 1.0)
    ps.x[1] .= 0:3
    ps.weight .= (1, 2, 1, 1)
    pops = [ps]
    st = CollisionalHybridStepper(
        inner,
        pops;
        dt = 1 / 128,
        rng = Xoshiro(5),
        coulomb_log = 1.5,
        epsilon0 = 0.5,
        weight_to_number = 0.25,
        u_floor = 0.01,
    )
    return init!(st, pops), pops
end
function bytes91(r)
    io = IOBuffer()
    serialize(io, r)
    take!(io)
end
@testset "serial schema-4 historical CGL" begin
    for T in (Float32, Float64), (ratio, tilt) in ((0.25, 0.0), (0.25, 0.1), (0x1p60, 0.0))
        st, pops = coll91(T, ratio, tilt)
        for k = 0:1
            path = joinpath(@__DIR__, "coll-original-$T-$ratio-$tilt-$k")
            if WRITER91
                k == 1 && step!(st, pops, 1 / 128; NB = 2)
                save_checkpoint(path, st, pops)
                archive_run(path * ".arc", st, pops; rng_seed = 5)
                saved = deserialize(path)
                @test saved.schema === 4
                @test saved.cgl_policy_version === 1
                @test isequal(saved, H91.load_run(path * ".arc").state)
                println(
                    "wrote ",
                    T,
                    " ratio=",
                    ratio,
                    " tilt=",
                    tilt,
                    " step ",
                    k,
                    " E=",
                    saved.fields.E[1][1],
                )
            else
                old = deserialize(path)
                @test old.schema === 4 && old.cgl_policy_version === 1
                function check_state(snapshot)
                    @test isequal(snapshot.fields, old.fields)
                    @test isequal(snapshot.inner, old.inner)
                    @test isequal(snapshot.rng, old.rng)
                    @test isequal(snapshot, old)
                    @test bytes91(snapshot) == bytes91(old)
                end
                load_checkpoint!(st, pops, path)
                check_state(H91._checkpoint_state(st, pops))
                other, others = coll91(T, ratio, tilt)
                load_archive!(other, others, path * ".arc")
                check_state(H91._checkpoint_state(other, others))
                step!(st, pops, 1 / 128; NB = 2)
                step!(other, others, 1 / 128; NB = 2)
                @test isequal(H91._checkpoint_state(st, pops), H91._checkpoint_state(other, others))
                println(
                    "reloaded ",
                    T,
                    " ratio=",
                    ratio,
                    " tilt=",
                    tilt,
                    " step ",
                    k,
                    " continued E=",
                    st.inner.fields.E[1][1],
                )
            end
            flush(stdout)
        end
    end
end
