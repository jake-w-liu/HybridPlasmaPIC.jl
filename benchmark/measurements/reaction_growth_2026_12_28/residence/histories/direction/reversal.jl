using HybridPlasmaPIC, Random, Test, Serialization, FFTW
FFTW.set_num_threads(1)
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@show VERSION pathof(HybridPlasmaPIC)
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
using .TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const old = ARGS[1] == "old"
const TMP = ARGS[2]
mkpath(TMP)
function beam(T, kind; n = 2, quiet = false)
    g = FourierGrid((4,), (one(T),))
    U = T(kind in (:rest, :equal) ? 0 : 1 // 4)
    shift = (zero(T), U, zero(T))
    v = U + T(5 // 8)
    e, i = ps = [ParticleSet{1,T}(n; q, m = q < 0 ? 1 : 4) for q in (-1, 1)]
    e.x[1] .= i.x[1] .= [T(2k - 1) / (2n) for k = 1:n]
    e.v[2] .= v
    quiet && (e.v[2][end] = U + T(5 // 16))
    i.id .+= n
    streams = ((fraction = 1, velocity = shift), (fraction = 1, velocity = (zero(T), v, zero(T))))
    table = (energy = (0, 1), cross_section = (64, 64), above_table = :hold)
    area = kind === :table ? table : 64
    opts = (; neutral_inventory = 2n, cross_section = area, E_iz = 1 // 8, rng = Xoshiro(3))
    opts =
        kind === :streams ? (; opts..., neutral_streams = streams) :
        (; opts..., neutral_velocity = shift)
    if kind === :equal
        opts = (; opts..., recombination = (rate = 2.0^-32, weight = 1, rng = Xoshiro(9)))
    elseif kind === :unequal
        opts = (;
            opts...,
            recombination = (rate = 2.0^-32, policy = :unequal_weight, rng = Xoshiro(9)),
        )
    elseif kind === :elastic
        opts = (;
            opts...,
            elastic_neutral = (mass = 4, velocity = shift, nσ = 2.0^-32, rng = Xoshiro(9)),
        )
    end
    st = IonizingElectrostaticPIC(g, ps; opts...)
    init!(st, ps)
    return st, ps
end
function balance(run)
    st, ps = run
    e = ps[1]
    n = length(e.weight) - st.last.events
    w = Q.(e.weight[1:n]) .* Q(e.m)
    v = map(a -> Q.(a[1:n]), e.v)
    M = sum(w)
    P = map(+, map(a -> sum(w .* a), v), st.last.recoil)
    W =
        st.stream_history === nothing ? sum(map(*, map(Q, st.neutral_velocity), st.last.recoil)) :
        st.stream_history.last_bath_work
    K = sum(a -> sum(w .* a .^ 2), v) / 2 + st.last.kinetic_loss + W
    return 2M * K - sum(abs2, P)
end
function reverse_case(T, kind, direction, n)
    run = beam(T, kind; n, quiet = n > 2)
    st, ps = run
    step!(run..., 1 // 16)
    @test st.last.events == 2
    @test st.last.recoil == (0, 1 // 2, 0)
    @test st.last.kinetic_loss == 1 // 4
    v = ps[1].v
    for format in (:raw, :archive)
        dump =
            format === :raw ? save_checkpoint :
            (file, r...) -> archive_run(file, r...; rng_seed = 3)
        fetch = format === :raw ? load_checkpoint! : load_archive!
        dest = beam(T, kind; n, quiet = n > 2)
        path = joinpath(TMP, "$(T)-$(kind)-$(format)-$(direction)-$(n)")
        okay = path * ".good"
        dump(okay, run...)
        fetch(dest..., okay)
        before = contents(H._checkpoint_state(dest...))
        blob = read(okay)
        if direction === :flip
            v[2][1:2] .-= T(3 // 4)
        elseif direction === :cross
            v[3][1:2] .= T[1/4, -1/4]
        elseif direction === :overspend
            v[2][1:2] .+= T(1 // 8)
            v[3][1:2] .= T[1/2, -1/2]
        end
        @test balance(run) > 0
        if old
            dump(path, run...)
            fetch(dest..., path)
            @test balance(run) == balance(dest)
            @test !isempty(differences(contents(H._checkpoint_state(dest...)), before))
        else
            @test_throws ArgumentError dump(okay, run...)
            @test blob == read(okay)
            @test_throws ArgumentError fetch(dest..., path)
            @test isempty(differences(contents(H._checkpoint_state(dest...)), before))
            @test !dest[1].busy[] && !st.busy[]
        end
        v[2][1:2] .= T((kind in (:rest, :equal) ? 0 : 1 // 4) + 3 // 8)
        v[3][1:2] .= zero(T)
    end
    println("validated T=$T mode=$kind direction=$direction n=$n")
    flush(stdout)
end
@testset "Incident spread positive" begin
    for T in (Float64, Float32),
        kind in (:rest, :moving, :table, :streams, :equal, :unequal, :elastic),
        direction in (:flip, :cross, :overspend),
        n in (2, 3)

        reverse_case(T, kind, direction, n)
    end
end
