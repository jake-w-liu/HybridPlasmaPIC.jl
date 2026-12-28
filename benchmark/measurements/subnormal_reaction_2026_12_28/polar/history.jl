using Test, Random, LinearAlgebra, FFTW, HybridPlasmaPIC, Serialization
const H = HybridPlasmaPIC
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(H)
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert startswith(pathof(H), pwd())
include(joinpath(pwd(), "benchmark/source_restart.jl"))
function zero4(T)
    for a = 0:15, b = 0:15, c = 0:15, d = 0:15
        iszero(a | b | c | d) && continue
        rng = Xoshiro(a, b, c, d)
        s = copy(rng)
        ntuple(_ -> randn(s, T), 3)
        iszero(rand(s, T)) || continue
        println((T, (a, b, c, d)))
        return rng
    end
    error("failed")
end
function mk(T, law; elastic = false, old = true)
    z = zero(T)
    q = nextfloat(z)
    v, h, r = if law == :miss
        (z, T(5 / 8), z), T(0.8), q
    elseif law == :norm
        (z, T(0.5), eps(T)), one(T), q
    elseif law == :extra
        T === Float32 ? ((z, one(T), T(9)), T(0.0061350847), 9q) :
        ((z, one(T), T(2)), T(0.014907119849998597), 15q)
    else
        (z, T(0.5), z), one(T), q
    end
    g = FourierGrid((2,), (one(T),))
    ps = [ParticleSet{1,T}(1; q, m = q < 0 ? 1 : 4) for q in (-1, 1)]
    ps[2].id[1] = 2
    ps[1].weight[1] = ps[2].weight[1] = old ? T(0.5) : one(T)
    ps[1].v[1][1], ps[1].v[2][1], ps[1].v[3][1] = v
    opts = if elastic
        gas = (; mass = 1, nσ = r, velocity = (z, z, z), rng = zero4(T))
        (; neutral_inventory = 0, cross_section = 0, rng = Xoshiro(345), elastic_neutral = gas)
    else
        (; neutral_inventory = 1, cross_section = r, rng = Xoshiro(0, 1, 0, 0))
    end
    s = init!(IonizingElectrostaticPIC(g, ps; E_iz = 0, opts...), ps)
    return s, ps, h
end
function writef(T, law; elastic = false, old = true)
    name = old ? "legacy" : "fixed"
    path = joinpath(@__DIR__, "$name-$law-$T-$elastic")
    s, p, h = mk(T, law; elastic, old)
    b = deepcopy(p)
    step!(s, p, h)
    change = elastic ? b[1].v != p[1].v : s.last.events == 1
    rec = H._checkpoint_state(s, p)
    H._validate_checkpoint_state(rec, s)
    println((; T, law, elastic, change, policy = rec.source_policy))
    @test change == (old ? law == :extra : law in (:miss, :norm))
    save_checkpoint(path, s, p)
    archive_run(path * ".archive", s, p; rng_seed = 1)
    step!(s, p, T(1 / 16))
    save_checkpoint(path * ".next", s, p)
    flush(stdout)
end
function readf(T, law; elastic = false, old = true)
    name = old ? "legacy" : "fixed"
    path = joinpath(@__DIR__, "$name-$law-$T-$elastic")
    for (load, suffix) in ((load_checkpoint!, ""), (load_archive!, ".archive"))
        s, p, h = mk(T, law; elastic, old)
        load(s, p, path * suffix)
        before = deserialize(path)
        @test same(before, H._checkpoint_state(s, p))
        step!(s, p, zero(T))
        @test same(before, H._checkpoint_state(s, p))
        step!(s, p, T(1 / 16))
        @test same(deserialize(path * ".next"), H._checkpoint_state(s, p))
    end
    println((; T, law, elastic, replayed = name))
    flush(stdout)
end
@testset "Numerical history" begin
    for T in (Float32, Float64), elastic in (true, false), law in (:miss, :norm, :extra, :tie)
        if first(ARGS) == "new" && !elastic && law in (:miss, :norm)
            s, p, h = mk(T, law)
            step!(s, p, h)
            before = deepcopy(H._checkpoint_state(s, p))
            @test_throws "must remain finite and represented" step!(s, p, T(1 / 16))
            @test same(before, H._checkpoint_state(s, p))
        end
        if first(ARGS) == "old"
            writef(T, law; elastic)
        elseif first(ARGS) == "new"
            writef(T, law; elastic, old = false)
            readf(T, law; elastic)
        else
            readf(T, law; elastic, old = false)
        end
    end
end
