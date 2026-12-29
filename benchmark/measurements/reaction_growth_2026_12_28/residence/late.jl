using HybridPlasmaPIC, Random, Test, Serialization
const H = HybridPlasmaPIC
function pair(T, budget; x1 = 1 / 64, x2 = 13 / 64, v1 = 7 / 16, v2 = 11 / 16, section = 1 / 1024)
    g = FourierGrid((4,), (one(T),))
    ps = [ParticleSet{1,T}(3; q = sign * 2.0^-60, m = sign < 0 ? 1 : 4) for sign in (-1, 1)]
    ps[2].id .+= 3
    for p in ps
        p.weight .= (2, 2, 1)
        p.x[1] .= (x1, x2, p.q < 0 ? 7 / 8 : 5 / 8)
        p.v[1] .= (v1, v2, 0)
    end
    recombination =
        (; rate = 2^20, policy = :unequal_weight, rng = Xoshiro(8), neutral_transport = :ballistic)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 0,
        E_iz = 1,
        cross_section = section,
        rng = Xoshiro(3),
        recombination,
        reuse_products = :ballistic_residence,
        residence_budget = budget,
    )
    return (init!(st, ps), ps)
end
snapshot(run) = deepcopy(H._checkpoint_state(run...))
function check(T, n, B, failure; kwargs...)
    reference = pair(T, 12; kwargs...)
    target = pair(T, B; kwargs...)
    failed = 0
    visits = Int[]
    for i = 0:n
        if i > 0
            st = first(reference)
            batch = H._ionizing_es_residence_open(
                st,
                st.product_stock,
                first(last(reference)),
                T(1 / 4),
            )
            push!(visits, sum(length, values(batch.cells.stays)))
        end
        step!(reference..., 1 / 4)
        @test first(reference).total.events == 0
        @test first(reference).recombination.total.events == 2
        if iszero(failed)
            before = snapshot(target)
            try
                step!(target..., 1 / 4)
            catch ex
                @test ex isa ArgumentError
                @test occursin("segment budget exhausted", sprint(showerror, ex))
                @test isequal(snapshot(target), before)
                @test !first(target).busy[]
                failed = i
            end
        end
    end
    @test failed == failure
    bad = 0
    mktempdir() do dir
        raw = joinpath(dir, "state")
        archive = joinpath(dir, "archive")
        save_checkpoint(raw, reference...)
        archive_run(archive, reference...; rng_seed = 3)
        packet = H.load_run(archive)
        @test isequal(deserialize(raw), packet.state)
        changed = merge(packet.state, (residence_budget = B,))
        serialize(raw, changed)
        H.save_run(archive, changed, packet.meta)
        for (reader, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            restore = pair(T, B; kwargs...)
            before = snapshot(restore)
            ok = try
                reader(restore..., path)
                true
            catch ex
                @test ex isa ArgumentError
                @test occursin("segment budget exhausted", sprint(showerror, ex))
                @test isequal(snapshot(restore), before)
                @test !first(restore).busy[]
                false
            end
            if ok && iszero(failure)
                @test isequal(snapshot(restore), snapshot(target))
            end
            bad += ok != iszero(failure)
        end
    end
    @show T n B visits failed bad
    return bad
end
@testset "Late simultaneous crossings" begin
    bad = 0
    for T in (Float32, Float64)
        bad += check(T, 5, 3, 4)
        bad += check(T, 3, 3, 0)
        bad += check(T, 5, 4, 0)
        bad += check(T, 5, 2, 0; section = 0)
    end
    @test iszero(bad)
end
