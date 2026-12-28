include("setup.jl")
using Serialization
@assert length(ARGS) == 2 && ARGS[1] in ("write", "read")
const old = first(ARGS) == "write"
const root = mkpath(last(ARGS))
function build(case)
    n = case === :subnormal ? 1 : case === :impact ? 512 : 4096
    e, i = ps = [ParticleSet{1,Float64}(n; q, m = q < 0 ? 1 : 4) for q in (-1, 1)]
    i.id .+= n
    e.weight .= i.weight .= case === :subnormal ? 0.125 : 1 / n
    e.x[1] .= i.x[1] .= 0.25
    e.v[2] .= case === :subnormal ? inv(2eps()) : 1.0
    g = FourierGrid((2,), (1.0,))
    recoil = (neutral_mass = 5, electron_fraction = 0.5)
    defaults = (neutral_inventory = 8, cross_section = 0.25, E_iz = 3 / 8, rng = Xoshiro(8))
    opts = if case === :subnormal
        (;
            defaults...,
            neutral_inventory = 11 / 8,
            cross_section = nextfloat(0.0),
            impact_recoil = recoil,
        )
    elseif case === :impact
        (; defaults..., impact_recoil = recoil)
    elseif case === :moving
        (; defaults..., neutral_velocity = (0.0, -0.25, 0.0))
    elseif case === :elastic
        (;
            defaults...,
            elastic_neutral = (
                inventory = 32,
                cross_section = 1 / 8,
                mass = 4,
                velocity = (0.0, -0.25, 0.0),
                thermal_energy = 64.0,
                rng = Xoshiro(3),
            ),
        )
    else
        defaults
    end
    st = init!(IonizingElectrostaticPIC(g, ps; opts...), ps)
    return st, ps, case === :subnormal ? inv(floatmin(Float64)) : 1 / 16
end
function trial(case)
    path = joinpath(root, string(case, ".bin"))
    archive = joinpath(root, string(case, ".archive"))
    st, ps, h = build(case)
    step!(st, ps, h)
    if old
        save_checkpoint(path, st, ps)
        archive_run(archive, st, ps; rng_seed = 8)
    end
    println((; case, old, events = st.last.events))
    for (loader, file) in ((load_checkpoint!, path), (load_archive!, archive))
        restored, species, _ = build(case)
        if case === :subnormal && !old
            loader(restored, species, file)
            @test H._checkpoint_state(restored, species).source_policy ===
                  :finite_mass_jacobi_impact_post_drift
            @test iszero(restored.last.events)
            continue
        end
        loader(restored, species, file)
        @test isequal(H._checkpoint_state(st, ps), H._checkpoint_state(restored, species))
        if case !== :subnormal
            step!(restored, species, h)
            following = H._checkpoint_state(restored, species)
            if old
                serialize(file * ".next", following)
            else
                @test isequal(following, deserialize(file * ".next"))
            end
        end
    end
    if case !== :subnormal
        counts = Int[]
        bytes = Int[]
        times = Float64[]
        for k = 1:4
            o, s, h = build(case)
            stats = @timed step!(o, s, h)
            push!(counts, o.last.events)
            push!(bytes, stats.bytes)
            push!(times, stats.time)
        end
        println((; case, old, counts, bytes, times))
    end
    flush(stdout)
end
@testset "Checkpoint compatibility and continuation" begin
    for c in (:cold, :moving, :impact, :elastic, :subnormal)
        trial(c)
    end
end
