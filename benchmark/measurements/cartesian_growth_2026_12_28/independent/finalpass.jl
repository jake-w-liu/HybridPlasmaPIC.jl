module FinalPass
include("support.jl")
@testset "Archive and raw replay before any births with a new ID origin" begin
    n, T, shape = (4, 5), Float32, CIC()
    for law in ((; pair_supply = pairlaw), (; photoionization = photolaw))
        rows = seed_rows(n, T; counts = (2, 1), origin = UInt64(1) << 48)
        st = init!(setup(n, T, shape; rows, law...))
        opening = snapshot(st)
        mktempdir() do dir
            raw = joinpath(dir, "pre.raw")
            arc = joinpath(dir, "pre.arc")
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 7)
            @test load_archive(arc).meta.backend == "CUDA"
            closing = snapshot(step!(st))
            for (load!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                other = init!(setup(n, T, shape; law...))
                step!(other)
                load!(other, path)
                @test isequal(snapshot(other), opening)
                @test other.pair_origin == UInt64(3) + (UInt64(1) << 48)
                for field in (:weight, :id, :tag)
                    leaf = getproperty(first(other.species), field)
                    backup = copy(leaf)
                    fill!(leaf, zero(eltype(leaf)))
                    @test_throws ArgumentError step!(other)
                    copyto!(leaf, backup)
                    @test isequal(snapshot(other), opening)
                end
                p = other.pair_supply
                other.pair_supply = (; p..., initial_max_id = UInt64(1))
                @test_throws ArgumentError step!(other)
                load!(other, path)
                @test isequal(snapshot(other), opening)
                @test isequal(snapshot(step!(other)), closing)
            end
        end
    end
end
@testset "Exact extremes in the cold recoil law" begin
    n = (4, 5)
    for (T, e) in ((Float32, 60), (Float64, 500))
        masses = (ldexp(one(T), -e), ldexp(one(T), e))
        for E in (1.0, nextfloat(1.0), 2.0)
            rows = seed_rows(n, T; masses)
            cfg = (; photolaw..., photon_energy = E)
            st = init!(setup(n, T, CIC(); rows, photoionization = cfg))
            phase = step!(st).pair_supply
            r = diagnose(st).photoionization
            s = snapshot(st)
            @test phase.born == cfg.capacity
            @test r.total_transfer.recoil_energy_rounding >= 0
            @test r.total_transfer.kinetic_energy == diagnose(st).kinetic_energy
            @test r.total_transfer.kinetic_energy + r.total_transfer.recoil_energy_rounding ==
                  (Q(E) - 1) * cfg.capacity * Q(cfg.weight)
            p2 = 2 * (Q(E) - 1) * prod(Q, masses) / sum(Q, masses)
            for (i, v) in enumerate(s.configuration.photoionization.speeds)
                @test Q(masses[i])^2 * Q(v)^2 <= p2
                @test iszero(v) == (E == 1)
                @test all(u -> all(x -> iszero(x) || abs(x) == v, u), s.species[i].v)
            end
        end
    end
end
@testset "Other Cartesian choices still publish" begin
    n, T, shape = (4, 5), Float32, CIC()
    for (schema, setting) in (
        (1, (; charge_sum = nothing)),
        (3, (;)),
        (4, (; velocity_bath = (; frequency = 1, temperature = 0, seed = 1))),
        (5, (; relativistic_c = 5)),
        (7, (; coulomb = (; gcoeff = 1, u_floor = 1, seed = 1))),
    )
        st = init!(setup(n, T, shape; rows = seed_rows(n, T; counts = (1, 1)), setting...))
        @test snapshot(st).schema == schema
        @test snapshot(step!(st)).step == 1
        @test st.pair_supply === nothing && st.pair_origin == 0
    end
end
@testset "History uses every accepted increment" begin
    for T in (Float32, Float64),
        h in (T(0.1), T(1 / 16), prevfloat(T(1 / 16))),
        rate in (10.0, prevfloat(20.0), nextfloat(20.0), 39.99, 70.0)

        ts = accumulate(+, fill(h, 257))
        for cap in (0, 1, 2, 77, 256)
            issued = [min(cap, floor(Int, Q(t) * Q(rate))) for t in ts]
            peak = maximum(diff([0; issued])[1:end-1])
            cfg = (; rate, capacity = cap, birth_limit = peak)
            p = (; born = issued[end], last_born = issued[end] - issued[end-1])
            @test C._des_check_pair_history(cfg, p, h, length(ts)) === nothing
            if peak > 0
                @test_throws ArgumentError C._des_check_pair_history(
                    (; cfg..., birth_limit = peak - 1),
                    p,
                    h,
                    length(ts),
                )
            end
        end
        depths = sort([
            f(Float64(t) * rate) for t in ts[1:17:end] for f in (prevfloat, identity, nextfloat)
        ])
        expected = Int[]
        for d in depths
            j = findfirst(t -> Q(t) * Q(rate) >= Q(d), ts[1:end-1])
            isnothing(j) || push!(expected, j)
        end
        @test C._des_photo_steps((; hazard = rate), depths, identity, h, length(ts)) == expected
    end
end
flush(stdout)
end
