include("startup.jl")
using Random, Test, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function ion(T; seed = 8192, high = false)
    g = FourierGrid((8,), (one(T),))
    n = 12
    ps = map(enumerate((-one(T), one(T)))) do (j, q)
        p = ParticleSet{1,T}(n; q = q / 8, m = (j == 1 ? T(1) : T(4)))
        p.v[2] .= j == 1 ? 2 : 0
        p.x[1] .= T.((1:n) ./ 16)
        p.weight .= 1
        p.id .= (1:n) .+ n * (j - 1)
        p
    end
    high && (ps[2].id[end] = typemax(UInt64) - 1)
    gas = (; nσ = 32, mass = 4, velocity = (0, 0, 0), rng = Xoshiro(53 + seed))
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 3,
        cross_section = 64,
        E_iz = T(0.125),
        elastic_neutral = gas,
        rng = Xoshiro(seed),
    )
    init!(st, ps)
    return st, ps
end
function expected(T, h, seed)
    gas = Xoshiro(53 + seed)
    incident = [(BigFloat(0), BigFloat(2), BigFloat(0)) for _ = 1:12]
    collisions = 0
    for p in eachindex(incident)
        ntuple(_ -> randn(gas, T), 3)
        rand(gas, T) < -expm1(-64BigFloat(h)) || continue
        collisions += 1
        c = 2BigFloat(rand(gas, T)) - 1
        s = sqrt(1 - c^2)
        y, x = sincospi(2BigFloat(rand(gas, T)))
        incident[p] = (8s * x / 5, (2 + 8s * y) / 5, 8c / 5)
    end
    r = Xoshiro(seed)
    born = Int[]
    for (j, v) in enumerate(incident)
        speed = sqrt(sum(abs2, v))
        @assert speed > 1
        rand(r, T) < -expm1(-192BigFloat(h) * speed) || continue
        push!(born, j)
        scale = sqrt(1 - inv(4speed^2))
        incident[j] = map(x -> x * scale, v)
    end
    for k = 1:(6length(born))
        randn(r, T)
    end
    (; r, gas, born, incident, collisions)
end
function frozen(run)
    deepcopy(H._checkpoint_state(run...))
end
function compare(a, b)
    sa, sb = frozen(a), frozen(b)
    @test isequal(sa, sb)
    @test isequal(electrostatic_diagnostics(a...), electrostatic_diagnostics(b...))
end
function evaluate(T)
    h = T(1 / 2048)
    k = findfirst(s -> begin
        oracle = expected(T, h, s)
        0 < length(oracle.born) <= 2 && oracle.collisions > 0
    end, 1:1000)
    @assert k !== nothing
    o = expected(T, h, k)
    @show T h k o.born o.collisions
    run = ion(T; seed = k)
    pre = frozen(run)
    @test_throws ArgumentError step!(run..., T(0.5))
    @test isequal(pre, frozen(run))
    step!(run..., zero(T))
    @test isequal(pre, frozen(run))
    step!(run..., h)
    pristine = ion(T; seed = k)
    step!(pristine..., h)
    compare(run, pristine)
    st, ps = run
    @test st.rng == o.r && st.elastic.rng == o.gas
    @test st.step == 1 && st.time === h
    nb = length(o.born)
    @test st.last.events == nb && st.nextid == 25 + 2nb
    @test ps[1].x[1][13:end] == T.(o.born ./ 16) == ps[2].x[1][13:end]
    @test ps[1].id[13:end] == collect(25:2:24+2nb) && ps[2].id[13:end] == collect(26:2:24+2nb)
    err = maximum(abs(BigFloat(ps[1].v[c][j]) - o.incident[j][c]) for c = 1:3, j = 1:12)
    @show err
    @test err <= 64eps(T)
    for p in ps
        @test all(v -> all(iszero, v[13:end]), p.v)
    end
    @test st.last.binding == nb // 8 && st.last.neutral == nb
    @test all(iszero, Iterators.flatten(st.inner.E))
    past = ion(T; seed = k, high = true)
    old = frozen(past)
    @test_throws "id" step!(past..., h)
    @test isequal(frozen(past), old)
    for kind in (:raw, :archive)
        path = joinpath(@__DIR__, "logs", "replay-$(T)-$kind.bin")
        if kind == :raw
            save_checkpoint(path, run...)
        else
            archive_run(path, run...; rng_seed = k)
        end
        other = ion(T; seed = 55113)
        kind == :raw ? load_checkpoint!(other..., path) : load_archive!(other..., path)
        compare(run, other)
        check = ion(T; seed = k)
        step!(check..., h)
        for interval in (zero(T), h / 4, h / 8, h / 2)
            step!(check..., interval)
            step!(other..., interval)
            compare(check, other)
        end
    end
    malformed = frozen(run)
    malformed.ionization.inner.species[1].id[end] = UInt64(1)
    pre = frozen(run)
    @test_throws ArgumentError H._restore_checkpoint_state!(run..., malformed)
    @test isequal(pre, frozen(run))
end
@testset "P36 independent reaction and controlled rejection" begin
    for T in (Float32, Float64)
        evaluate(T)
    end
end
@show Sys.maxrss()
