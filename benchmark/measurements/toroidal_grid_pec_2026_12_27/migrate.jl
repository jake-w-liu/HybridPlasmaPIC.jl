# Supply a directory from the unmodified parent's toroidal_grid_hybrid.jl save.
using HybridPlasmaPIC, Serialization, Test

function from_state(s)
    cfg = s.configuration
    major, dr, counts = cfg.grid
    g = ToroidalGrid(major, dr * counts[1], counts...)
    p = ParticleSet{3,Float64}(length(cfg.weight); q = cfg.q, m = cfg.m)
    p.weight .= cfg.weight
    p.id .= cfg.id
    p.tag .= cfg.tag
    for j in eachindex(p.weight), d = 1:3
        p.x[d][j] = s.state.x[j][d]
        p.v[d][j] = s.state.v[j][d]
    end
    return ToroidalHybridPIC(
        g,
        p;
        cfg.toroidal_field,
        cfg.permeability,
        cfg.background_charge_density,
        s.state.potential,
    )
end

@testset "Migrate the previous writer and continue on the new field law" begin
    dir = only(ARGS)
    old = deserialize(joinpath(dir, "raw"))
    @test old.schema === 1 && old.step == 1
    h = old.last_dt / 2
    independent = from_state(old)
    initial = toroidal_hybrid_snapshot(independent)
    step!(independent, h)
    @test !isequal(independent.state, deserialize(joinpath(dir, "expected")).state)
    for (name, load!) in (("raw", load_checkpoint!), ("archive", load_archive!))
        st = from_state(old)
        step!(st, h / 3)
        load!(st, joinpath(dir, name))
        @test isequal(st.state, old.state)
        @test isequal(st.opening, old.opening)
        @test isequal(toroidal_hybrid_snapshot(st).current, initial.current)
        mktempdir() do folder
            raw, archive = joinpath(folder, "raw"), joinpath(folder, "archive")
            save_checkpoint(raw, st)
            archive_run(archive, st)
            @test isequal(deserialize(raw), old)
            @test isequal(load_run(archive).state, old)
            step!(st, h)
            @test isequal(st.state, independent.state)
            save_checkpoint(raw, st)
            archive_run(archive, st)
            record = deserialize(raw)
            @test record.schema === 2 && record.step == 2
            @test isequal(record.opening, old.state)
            @test isequal(record, load_run(archive).state)
            println(
                name,
                " passed schema 1 validation, resave, corrected continuation and schema 2",
            )
        end
    end
end
