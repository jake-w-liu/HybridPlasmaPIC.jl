# Reuse the distance-based periodic spline and dense Fourier references.
@testset "Signed device charge, $n $T $shape" for (n, T, shape) in (
    ((7,), Float32, TSC()),
    ((6,), Float64, CIC()),
    ((6, 5), Float32, NGP()),
    ((6, 5), Float64, TSC()),
    ((4, 3, 2), Float32, PCS()),
    ((4, 3, 2), Float64, CIC()),
)
    st = compare(n, T, shape; charge_sum = :signed_bins)
    s = snapshot(st)
    @test s.schema === 3
    @test s.configuration.charge_sum === :signed_bins_v1
    @test length(st.raw) == prod(n) * (T === Float32 ? 56 : 90)
end

@testset "A neutral cell stays neutral through both kicks, $T" for T in (Float32, Float64)
    n = (3, 3)
    p = precision(T)
    a, b, c = ldexp.(one(T), (p, round(Int, 2p / 3), round(Int, p / 3)))
    function build(;
        empty = false,
        bath = false,
        tracer = true,
        policy = :signed_bins,
        rows = (1, 2, 3, 4, 5),
    )
        weights = (T[a, 1], T[a-b], T[b-c], T[c+1], T[tracer ? 0 : 1])
        ps = map(collect(rows)) do i
            q = i == 5 && !tracer ? 0 : i in (1, 5) ? 1 : -1
            row = ParticleSet{2,T}(empty ? 0 : length(weights[i]); q)
            if !empty
                row.weight .= weights[i]
                row.id .= 10i .+ (1:length(row.weight))
                i == 5 && (row.x[1][1] = 1)
            end
            resident(row)
        end
        velocity_bath =
            bath ? (frequency = (0, 0, 0, 0, 1), temperature = 1 / 8, seed = 49) : nothing
        return cuda_electrostatic_stepper(
            n,
            T.(n),
            ps;
            dt = T(1 / 32),
            shape = NGP(),
            charge_sum = policy,
            velocity_bath,
        )
    end
    @test_throws ArgumentError build(; policy = :unchecked)
    for order in ((1, 2, 3, 4, 5), (2, 3, 4, 1, 5), (4, 3, 2, 1, 5))
        st = init!(build(; rows = order))
        for _ = 1:3
            step!(st)
            s = snapshot(st)
            @test iszero(s.fields.rho)
            @test all(iszero, s.fields.E)
            @test all(ps -> all(iszero, ps.v), s.species)
        end
    end
    for (bath, tracer) in ((false, true), (true, true), (true, false))
        st = init!(build(; bath, tracer))
        step!(st)
        before = snapshot(st)
        @test before.schema == (bath ? 4 : 3)
        tracer || @test !iszero(before.bath_source.last_work)
        accepted = mktempdir() do dir
            raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
            save_checkpoint(raw, st)
            archive_run(archive, st; rng_seed = 71)
            step!(st)
            after = snapshot(st)
            for (read!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                reader = build(; bath, tracer, empty = true)
                read!(reader, path)
                @test isequal(snapshot(reader), before)
                step!(reader)
                @test isequal(snapshot(reader), after)
                @test_throws ArgumentError read!(build(; bath, tracer, policy = nothing), path)
            end
            bad = deepcopy(before)
            bad.fields.rho[1] = floatmin(T)
            serialize(raw, bad)
            @test_throws "signed electrostatic scatter" load_checkpoint!(st, raw)
            @test isequal(snapshot(st), after)
            serialize(raw, merge(before, (; schema = before.schema - 2)))
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(snapshot(st), after)
            return after
        end
        # Trigger an out-of-range grid sum after the first kick and drift.
        weights = first(st.species).weight
        backup = copy(weights)
        fill!(weights, floatmax(T))
        @test_throws "electrostatic scatter" step!(st)
        copyto!(weights, backup)
        @test isequal(snapshot(st), accepted)
    end
end

@testset "One rounding of a signed Float32 charge" begin
    function first_charge(sign, parts)
        row = ParticleSet{1,Float32}(length(parts); q = sign)
        row.weight .= parts
        st = init!(
            cuda_electrostatic_stepper(
                (3,),
                (3.0f0,),
                resident(row);
                dt = 0.25f0,
                charge_sum = :signed_bins,
                shape = NGP(),
            ),
        )
        return first(snapshot(st).fields.rho)
    end
    for sign in (-1, 1)
        for parts in (
            [1, 2.0^-24],
            [1, 2.0^-24, 2.0^-80],
            [1, 3 * 2.0^-24],
            [prevfloat(2.0f0), 2.0^-24],
            [1, 2.0^-24, 2.0^-120],
        )
            exact = sign * sum(Rational{BigInt}, Float32.(parts))
            @test first_charge(sign, parts) == Float32(exact)
        end
        @test first_charge(sign, [1, 2.0^-24, 2.0^-80]) == sign * nextfloat(1.0f0)
    end
end
