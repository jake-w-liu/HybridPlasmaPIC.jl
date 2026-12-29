let src = read(joinpath(@__DIR__, "residence.jl"), String)
    Base.include_string(@__MODULE__, first(split(src, "function check(T")), "residence.jl")
end
snapshot(run) = deepcopy(H._checkpoint_state(run...))
function compare(T, durations, section, cell, valid)
    reference = model(T, 3, section, cell)
    limited = model(T, 2, section, cell)
    for sim in (reference, limited)
        step!(sim..., 1 / 2)
    end
    accepted = true
    for h in durations
        if accepted
            initial = snapshot(limited)
            try
                step!(limited..., h)
            catch ex
                @test ex isa ArgumentError
                @test occursin("segment budget exhausted", sprint(showerror, ex))
                @test isequal(initial, snapshot(limited))
                @test !first(limited).busy[]
                accepted = false
            end
        end
        step!(reference..., h)
    end
    @test accepted == valid
    mktempdir(@__DIR__) do dir
        raw = joinpath(dir, "raw.ser")
        arc = joinpath(dir, "arc.ser")
        save_checkpoint(raw, reference...)
        archive_run(arc, reference...; rng_seed = 3)
        packet = H.load_run(arc)
        @test isequal(deserialize(raw), packet.state)
        for (reader, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            good = model(T, 3, section, cell)
            reader(good..., path)
            @test isequal(snapshot(good), snapshot(reference))
        end
        corrupt = merge(packet.state, (residence_budget = 2,))
        serialize(raw, corrupt)
        H.save_run(arc, corrupt, packet.meta)
        @test isequal(H.load_run(arc).state, corrupt)
        bad = 0
        for (reader, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            target = model(T, 2, section, cell)
            initial = snapshot(target)
            ok = try
                reader(target..., path)
                true
            catch ex
                @test ex isa ArgumentError
                @test occursin("segment budget exhausted", sprint(showerror, ex))
                @test isequal(initial, snapshot(target))
                @test !first(target).busy[]
                false
            end
            if ok && valid
                @test isequal(snapshot(target), snapshot(limited))
            end
            bad += ok != valid
        end
        println((; T, durations, section, cell, valid, bad))
        return bad
    end
end
@testset "Public readers must apply the same residence budget as the solver" begin
    problems = 0
    for T in (Float32, Float64),
        (durations, section, cell, valid) in (
            ((1 / 2,), 1 / 1024, 4, false),
            ((1 / 2, 1 / 16), 1 / 1024, 4, false),
            ((1 / 2,), 2^20, 3, false),
            ((1 / 2,), 0, 4, true),
            ((1 / 4,), 1 / 1024, 4, true),
            ((1 / 8, 1 / 2), 1 / 1024, 4, true),
            (ntuple(_ -> 11 / 32, 3), 1 / 1024, 4, false),
            (ntuple(_ -> 5 / 16, 6), 1 / 1024, 4, true),
        )

        problems += compare(T, durations, section, cell, valid)
    end
    @show problems Sys.maxrss()
    @test iszero(problems)
end
