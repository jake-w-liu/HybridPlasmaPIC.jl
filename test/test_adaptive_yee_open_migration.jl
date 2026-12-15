module AdaptiveYeeOpenMigration
using HybridPlasmaPIC, Test, Serialization
const H = HybridPlasmaPIC

function fixture(inflow)
    mesh = CartesianAMRHierarchy((3, 3, 3), (3.0, 3.0, 3.0); periodic = (false, true, true))
    species = [ParticleSet{3,Float64}(1; q) for q in (1.0, -1.0)]
    for (i, ps) in enumerate(species)
        ps.id[1] = i
        ps.weight[1] = 1
        for x in ps.x
            x[1] = 1.5
        end
    end
    return AdaptiveYeeEMPIC(
        AdaptiveYeeCoupling(mesh),
        species;
        particle_boundary = :open,
        thermal_inflow = inflow,
    )
end

@testset "Adaptive open Yee schemas 9 and 10 retain surviving launches" begin
    # Equal and opposite launches preserve neutrality. Thermal carry stays
    # below one marker over this interval, so no random birth is required.
    source = (
        population = 1,
        axis = 1,
        side = :lower,
        flux = 1 / 8,
        weight = 1 / 16,
        temperature = (0.01, 0.02, 0.02),
    )
    thermal = (seed = 42, sources = (source,))
    launch = (
        position = (0.0, 1.25, 1.375),
        velocity = (0.25, 0.0, 0.0),
        weight = 1 / 16,
    )
    emissions = ntuple(i -> merge(launch, (population = i,)), 2)
    meta = H.capture_metadata(; rng_seed = 0)
    for (version, mover, inflow) in (
        (9, :synchronized_boris_whitney_rt0_opening_emission_v9, nothing),
        (10, :synchronized_boris_whitney_rt0_thermal_inflow_v10, thermal),
    )
        model = fixture(inflow)
        step!(model, 1 / 128; emissions)
        current = H._aep_checkpoint_snapshot(model)
        @test current.schema_version == version + 2
        @test all(ps -> length(ps.id) == 2, current.particles)
        old = merge(current, (schema_version = version, mover = mover))
        mktempdir() do dir
            raw, archive = joinpath(dir, "open.chk"), joinpath(dir, "open.run")
            serialize(raw, old)
            H.save_run(archive, old, meta)
            for (load!, file) in ((load_checkpoint!, raw), (load_archive!, archive))
                target = fixture(inflow)
                load!(target, file)
                restored = H._aep_checkpoint_snapshot(target)
                @test restored.schema_version == current.schema_version
                @test restored.mover == current.mover
                @test isequal(restored.particles, current.particles)
                @test restored.emission.last_id == current.emission.last_id
            end
            serialize(raw, merge(old, (mover = current.mover,)))
            @test_throws ArgumentError load_checkpoint!(model, raw)
            @test H._aep_checkpoint_snapshot(model).particles == current.particles
        end
    end
end
end
