using HybridPlasmaPIC, Serialization, Test
function history_model(T)
    g = ToroidalGrid(3.25, 1.25, 5, 5, 7; T)
    p = ParticleSet{3,T}(4; q = 1.5, m = 0.7)
    for i = 1:4
        pos = to_cartesian(g, T(0.175i + 0.04), T(0.65i), T(0.5i))
        for d = 1:3
            p.x[d][i] = pos[d]
            p.v[d][i] = T(0.2sin(i + d))
        end
    end
    p.weight .= T.((0.75, 0.27, 1.3, 0.125))
    return ToroidalHybridPIC(g, p; toroidal_field = T(0.8), background_charge_density = T(0.75))
end
function history(T)
    raw = "history-$T.raw"
    archive = "history-$T.archive"
    st = history_model(T)
    if HybridPlasmaPIC._TG_SCHEMA == 3
        step!(st, T(1 / 128))
        save_checkpoint(raw, st)
        archive_run(archive, st)
        @test deserialize(raw).schema === 3
        println("wrote authentic schema 3 for $T")
    else
        target = history_model(T)
        load_checkpoint!(st, raw)
        load_archive!(target, archive)
        @test isequal(st.state, target.state)
        @test isequal(st.state, deserialize(raw).state)
        save_checkpoint("republished-$T.raw", st)
        @test isequal(deserialize("republished-$T.raw"), deserialize(raw))
        step!(st, T(1 / 128))
        step!(target, T(1 / 128))
        @test isequal(st.state, target.state)
        save_checkpoint("new-$T.raw", st)
        @test deserialize("new-$T.raw").schema === 4
        println(
            "verified authentic schema 3 replay, immediate save and schema 4 continuation for $T",
        )
    end
end
for T in (Float32, Float64)
    history(T)
end
