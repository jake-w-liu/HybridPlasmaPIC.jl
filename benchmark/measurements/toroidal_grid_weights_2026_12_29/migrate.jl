# Run the historical writer in a separate process with its original source.
# Pass the resulting benchmark/toroidal_grid_hybrid.jl save directory here.
using HybridPlasmaPIC, Serialization, Test

function independent(s)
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

@testset "Previous writer, verify the old opening and continue with current weights" begin
    dir = only(ARGS)
    old = deserialize(joinpath(dir, "raw"))
    @test old.schema in (1, 2) && old.step == 1
    h = old.last_dt / 2
    reference = independent(old)
    expected = toroidal_hybrid_snapshot(reference)
    step!(reference, h)
    @test !isequal(reference.state, deserialize(joinpath(dir, "expected")).state)
    for (name, load!) in (("raw", load_checkpoint!), ("archive", load_archive!))
        st = independent(old)
        step!(st, h / 3)
        load!(st, joinpath(dir, name))
        @test isequal(st.state, old.state)
        @test isequal(st.opening, old.opening)
        actual = toroidal_hybrid_snapshot(st)
        @test isequal(actual.density, expected.density)
        @test isequal(actual.ion_current, expected.ion_current)
        @test isequal(actual.electric, expected.electric)
        mktempdir() do folder
            raw, archive = joinpath(folder, "raw"), joinpath(folder, "archive")
            save_checkpoint(raw, st)
            archive_run(archive, st)
            @test isequal(deserialize(raw), old)
            @test isequal(load_run(archive).state, old)
            step!(st, h)
            @test isequal(st.state, reference.state)
            save_checkpoint(raw, st)
            archive_run(archive, st)
            record = deserialize(raw)
            @test record.schema === 3 && record.step == 2
            @test isequal(record.opening, old.state)
            @test isequal(record, load_run(archive).state)
            println(name, " passed schema ", old.schema, " replay, resave and migration to 3")
        end
    end
end
