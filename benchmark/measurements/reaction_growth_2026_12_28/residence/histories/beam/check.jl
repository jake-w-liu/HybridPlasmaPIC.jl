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
function control(T, kind)
    st, ps = run = beam(T, kind)
    step!(st, ps, 1 // 16)
    @test st.last.events == 2
    @test balance(run) == 0
    @test st.last.kinetic_loss == 1 // 4
    @test st.last.recoil == (0, 1 // 2, 0)
    for format in (:raw, :archive)
        dump =
            format === :raw ? save_checkpoint :
            (file, r...) -> archive_run(file, r...; rng_seed = 3)
        fetch = format === :raw ? load_checkpoint! : load_archive!
        dest = beam(T, kind)
        path = joinpath(TMP, "$(T)-$(kind)-$(format)")
        dump(path, run...)
        fetch(dest..., path)
        @test isempty(
            differences(
                contents(H._checkpoint_state(dest...)),
                contents(H._checkpoint_state(run...)),
            ),
        )
        original = read(path)
        ps[1].v[2][2] += T(1 // 8)
        @test balance(run) == -7 // 64
        stale = path * ".impossible"
        if old
            dump(stale, run...)
            fetch(dest..., stale)
            @test balance(dest) == -7 // 64
            println("pre accepted ", (T, kind, format, balance(dest)))
        else
            snapshot = contents(H._checkpoint_state(dest...))
            @test_throws "incident primary" dump(path, run...)
            @test read(path) == original
            @test_throws "incident primary" fetch(dest..., stale)
            @test isempty(differences(contents(H._checkpoint_state(dest...)), snapshot))
        end
        ps[1].v[2][2] -= T(1 // 8)
        if !old
            step!(dest..., 1 // 32)
            ref = beam(T, kind)
            step!(ref..., 1 // 16)
            step!(ref..., 1 // 32)
            @test isempty(
                differences(
                    contents(H._checkpoint_state(dest...)),
                    contents(H._checkpoint_state(ref...)),
                ),
            )
        end
    end
    flush(stdout)
end
@testset "Independent public histories" begin
    for T in (Float64, Float32),
        kind in (:rest, :moving, :table, :streams, :equal, :unequal, :elastic)

        control(T, kind)
    end
end
function costs(n, kind)
    run = beam(Float64, kind; n)
    step!(run..., 1 // 16)
    payload = H._checkpoint_state(run...)
    check() = H._validate_checkpoint_state(payload, run[1])
    check()
    samples = map(1:11) do _
        @timed check()
    end
    println((
        n = n,
        kind = kind,
        ms = sort(map(s -> s.time, samples))[6] * 1e3,
        bytes = minimum(s -> s.bytes, samples),
        rss = Sys.maxrss(),
    ))
end
for n in (128, 8192), kind in (:rest, :streams)
    costs(n, kind)
end


function extra(T, kind, damage, n)
    run = beam(T, kind; n, quiet = n > 2)
    step!(run..., 1 // 16)
    @test run[1].last.events == 2
    electrons = run[2][1]
    if damage == :transverse
        electrons.v[3][1:2] .= T(1 // 4)
        @test n > 2 || balance(run) == 0
    else
        electrons.v[2][2] += T(1 // 8)
        @test n > 2 || balance(run) == -7 // 64
    end
    for format in (:raw, :archive)
        dump =
            format === :raw ? save_checkpoint :
            (file, r...) -> archive_run(file, r...; rng_seed = 3)
        fetch = format === :raw ? load_checkpoint! : load_archive!
        dest = beam(T, kind; n, quiet = n > 2)
        path = joinpath(TMP, "$(T)-$(kind)-$(format)-$(damage)-$(n)")
        if old
            dump(path, run...)
            fetch(dest..., path)
            @test balance(dest) == balance(run)
        else
            before = contents(H._checkpoint_state(dest...))
            @test_throws ArgumentError dump(path * ".new", run...)
            @test_throws ArgumentError fetch(dest..., path)
            @test isempty(differences(contents(H._checkpoint_state(dest...)), before))
        end
    end
end
@testset "Common incident beam and absent spectators" begin
    for T in (Float32, Float64),
        kind in (:rest, :moving, :table, :streams),
        damage in (:transverse, :axial),
        n in (2, 3)

        extra(T, kind, damage, n)
    end
end
