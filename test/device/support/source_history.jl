# Both sources exhaust their stock on the first step at dt=1/16. A saved
# third step has a legal last batch and enough earlier intervals for two
# births at one per step, but neither source can issue them on that schedule.
function source_history(build)
    kinds = (:pair_supply, :photoionization)
    @testset "An earlier $kind batch exceeds the restart limit" for kind in kinds
        function fresh(limit)
            common = (capacity = 2, weight = 1 / 8, seed = 5, birth_limit = limit)
            if kind == :pair_supply
                return build(; pair_supply = (; common..., rate = 32))
            end
            settings = (; common..., hazard = 1024, photon_energy = 1, binding_energy = 1)
            return build(; photoionization = settings)
        end
        target = fresh(1)
        before = snapshot(target)
        @test_throws ArgumentError step!(target)
        @test isequal(snapshot(target), before)
        writer = fresh(2)
        foreach(_ -> step!(writer), 1:3)
        saved = snapshot(writer)
        @test all(ps -> length(ps.weight) == 2, saved.species)
        mktempdir() do dir
            path = joinpath(dir, "source.jls")
            serialize(path, (; saved..., configuration = target.configuration))
            @test_throws "earlier" load_checkpoint!(target, path)
            @test isequal(snapshot(target), before)
            serialize(path, saved)
            reader = fresh(2)
            load_checkpoint!(reader, path)
            @test isequal(snapshot(reader), saved)
            step!(reader)
            @test snapshot(reader).step == 4
        end
    end
end
