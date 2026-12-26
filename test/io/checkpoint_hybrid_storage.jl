using HybridPlasmaPIC, Test, Main.TestSupport

@testset "Hybrid restore separates particles from field and recoil storage" begin
    for factory in (HybridStepper, CAMCLStepper), count in (2, 4)
        model = HybridModel(IsothermalElectrons(1 / 8); η = 1 / 32)
        fresh() = factory(FourierGrid((4,), (2.0,)), model, CIC(), 4)
        ions = [ParticleSet{1,Float64}(count; q = s) for s = 1:2]
        for (s, p) in enumerate(ions)
            p.x[1] .= (0:count-1) .* (2 / count) .+ s / 16
        end
        source = fresh()
        fill!(source.fields.B[1], 1 / 4)
        particles = count == 2 ? first(ions) : ions
        (factory === HybridStepper ? init! : init_camcl!)(source, particles)
        in_directory() do dir
            raw, run = joinpath(dir, "raw"), joinpath(dir, "run")
            save_checkpoint(raw, source, particles)
            archive_run(run, source, particles; rng_seed = 42)
            for (load, path) in ((load_checkpoint!, raw), (load_archive!, run))
                dest = fresh()
                p = ParticleSet{1,Float64}(4)
                rows = count == 2 ? p : [p, ParticleSet{1,Float64}(4)]
                buffers = [dest.fields.B[1], dest.g.kvec[1], dest.vpred[1]]
                factory === CAMCLStepper && push!(buffers, dest.Blead[1])
                for a in buffers
                    p.x = (a,)
                    before = copy(a)
                    @test_throws "must not alias" load(dest, rows, path)
                    @test isequal(a, before)
                    @test length(p.weight) == 4
                end
                p.x = (zeros(4),)
                load(dest, rows, path)
                @test p.x == first(ions).x
                @test dest.fields.B == source.fields.B
                if count == 4
                    p.x = (dest.friction.recoil[1][1],)
                    @test_throws "must not alias" load(dest, rows, path)
                    @test_throws "must not alias" save_checkpoint(raw, dest, rows)
                end
            end
        end
    end
end
