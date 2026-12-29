include("boot.jl")
using Test
const Q = Rational{BigInt}
function launch(
    T = Float64;
    ballistic = true,
    n = 4,
    index = 0,
    small = 1,
    large = 2.0^65,
    rng = Xoshiro(0, 1, 0, 1),
    weights = [small, large],
    positions = fill(1 / 8, length(weights)),
    q = 2.0^-60,
)
    g = FourierGrid((n,), (one(T),))
    species = map([(-q, 1), (q, 4)]) do (charge, mass)
        ps = ParticleSet{1,T}(length(weights); q = charge, m = mass)
        ps.x[1] .= positions
        ps.id .= (charge < 0 ? 0 : length(weights)) .+ (1:length(weights))
        ps.weight .= weights
        ps
    end
    config = ballistic ? (; neutral_transport = :ballistic) : (;)
    recombination = (; rate = 2.0^20, policy = :unequal_weight, rng, config...)
    st = IonizingElectrostaticPIC(
        g,
        species;
        neutral_inventory = 0,
        cross_section = 0,
        E_iz = 0,
        rng = Xoshiro(3),
        recombination,
    )
    return (init!(st, species), species)
end

function gas(T = Float64; reverse_targets = false, table = false, frac = eps(T) / 8)
    g = FourierGrid((4,), (one(T),))
    species = map([(-1, 1), (1, 4)]) do (charge, mass)
        ps = ParticleSet{1,T}(1; q = charge, m = mass)
        ps.id[1] = charge < 0 ? 1 : 2
        ps.x[1][1] = T(1 / 8)
        ps.weight[1] = T(frac / 2)
        ps
    end
    targets = ((fraction = frac, velocity = (0, 1, 0)), (fraction = 1, velocity = (0, -1, 0)))
    neutral_streams = reverse_targets ? reverse(targets) : targets
    cross_section =
        table ? (energy = (0, 1), cross_section = (1024, 1024), above_table = :hold) : 1024
    st = IonizingElectrostaticPIC(
        g,
        species;
        neutral_inventory = 1,
        cross_section,
        E_iz = 1 / 8,
        rng = Xoshiro(0, 1, 0, 1),
        neutral_streams,
    )
    return (init!(st, species), species)
end

function both_readers(fresh, damage, error)
    mktempdir() do dir
        src = fresh()
        step!(src..., 1 / 16)
        raw = joinpath(dir, "raw")
        arch = joinpath(dir, "archive")
        save_checkpoint(raw, src...)
        archive_run(arch, src...; rng_seed = 123)
        original = deserialize(raw)
        corrupt = damage(deepcopy(original))
        serialize(raw, corrupt)
        H.save_run(arch, corrupt, load_archive(arch).meta)
        for (loader, path) in ((load_checkpoint!, raw), (load_archive!, arch))
            dst = fresh()
            prior = H._checkpoint_state(dst...)
            @test_throws error loader(dst..., path)
            @test isequal(prior, H._checkpoint_state(dst...))
            @test !dst[1].busy[]
            step!(dst..., 1 / 16)
            @test isequal(original, H._checkpoint_state(dst...))
        end
    end
end
@testset "Bad quantiles before public publication" begin
    flip_ions = state -> (reverse!(state.seeds[2]); state)
    partner = "partner has no possible draw"
    for T in (Float64, Float32)
        both_readers(() -> launch(T), flip_ions, partner)
        # Single-cell runs need no stored positions to prove the ordering.
        both_readers(() -> launch(T; ballistic = false, n = 1), flip_ions, partner)
        # In several cells a fully removed pair has no position witness.
        absent = launch(T; ballistic = false, n = 4)
        step!(absent..., T(1 / 16))
        H._restore_checkpoint_state!(absent..., flip_ions(H._checkpoint_state(absent...)))
        @test absent[1].step == 1
        # A surviving parent supplies the missing cell even without transport.
        # Incoming heavy electron + matching heavy ion disappear completely
        # in the first test. Here no second ion is removed.
        for q in (2.0^-60,)
            function left(ion_survives)
                g = FourierGrid((4,), (one(T),))
                e = ParticleSet{1,T}(3; q = -q, m = 1)
                i = ParticleSet{1,T}(3; q = q, m = 4)
                e.id .= [1, 2, 3]
                i.id .= [4, 5, 6]
                e.x[1] .= [1 / 8, 7 / 8, 7 / 8]
                i.x[1] .= [1 / 8, 1 / 8, 5 / 8]
                e.weight .= ion_survives ? [1, 2.0^66, 2] : [2, 2.0^66, 1]
                i.weight .= ion_survives ? [2, 2.0^66, 1] : [1, 2.0^66, 2]
                species = [e, i]
                rec = (rate = 2.0^-65, policy = :unequal_weight, rng = Xoshiro(0, 1, 0, 1))
                # Use a zero first draw and a zero UInt64 by construction,
                # not a fortuitous draw from a random seed.
                st = IonizingElectrostaticPIC(
                    g,
                    species;
                    neutral_inventory = 0,
                    cross_section = 0,
                    E_iz = 0,
                    rng = Xoshiro(3),
                    recombination = rec,
                )
                return (init!(st, species), species)
            end
            for case in (true, false)
                src = left(case)
                step!(src..., T(1 / 16))
                original = H._checkpoint_state(src...)
                @test first(original.events).ids == (1, 4)
                function flip_first(state)
                    reverse!(state.seeds[2], 1, 2)
                    if case
                        ion = state.source.inner.species[2]
                        for a in (ion.x..., ion.v..., ion.id, ion.weight, ion.tag)
                            reverse!(a, 1, 2)
                        end
                    end
                    return state
                end
                @test_throws partner H._restore_checkpoint_state!(
                    src...,
                    flip_first(deepcopy(original)),
                )
                @test isequal(original, H._checkpoint_state(src...))
            end
        end
        src = launch(T)
        step!(src..., T(1 / 16))
        mktempdir() do dir
            raw = joinpath(dir, "good.raw")
            arch = joinpath(dir, "good.arch")
            save_checkpoint(raw, src...)
            archive_run(arch, src...; rng_seed = 2)
            rawbytes, archbytes = read(raw), read(arch)
            reverse!(src[1].recombination.seeds[2])
            @test_throws partner save_checkpoint(raw, src...)
            @test_throws partner archive_run(arch, src...; rng_seed = 2)
            @test rawbytes == read(raw) && archbytes == read(arch)
        end
        for table in (false, true)
            mktempdir() do dir
                src = gas(T; table)
                dst = gas(T; table, reverse_targets = true)
                step!(src..., T(1 / 16))
                raw = joinpath(dir, "raw")
                arch = joinpath(dir, "archive")
                save_checkpoint(raw, src...)
                archive_run(arch, src...; rng_seed = 3)
                prior = H._checkpoint_state(dst...)
                s = deserialize(raw)
                bad = (; s..., neutral_streams = prior.neutral_streams, birth_targets = [2])
                serialize(raw, bad)
                H.save_run(arch, bad, load_archive(arch).meta)
                for (loader, path) in ((load_checkpoint!, raw), (load_archive!, arch))
                    @test_throws "ordered primary" loader(dst..., path)
                    @test isequal(prior, H._checkpoint_state(dst...))
                    @test !dst[1].busy[]
                end
            end
        end
    end
end
@testset "Independent lattice point count" begin
    rng = Xoshiro(123)
    for bits in (24, 53, 64)
        n = big(1) << bits
        for k = 1:5000
            d = big(rand(rng, 1:4096))
            total = (n + rand(rng, -1:1)) * d
            lo = clamp(big(rand(rng, UInt64)) % n * d + rand(rng, -2:2), big(0), total - 1)
            hi = min(total, lo + rand(rng, [1, 2, d - 1, d, d + 1]))
            oracle = fld(hi * n - 1, total) > fld(lo * n - 1, total)
            @test oracle == H._ionizing_es_possible_quantile(Q(lo), Q(hi), Q(total), bits)
        end
    end
end
