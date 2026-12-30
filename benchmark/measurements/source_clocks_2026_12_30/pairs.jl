# Use julia --project=. --startup-file=no --threads=1 pairs.jl before (or after).
using HybridPlasmaPIC, Serialization, Test, LinearAlgebra, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const BEFORE = only(ARGS) == "before"
only(ARGS) in ("before", "after") || error("use before or after")

function make(T, namespace)
    rate = T(2560 // 63)
    Q(rate) * 63 >= 2560 && (rate = prevfloat(rate))
    ps = [ParticleSet{1,T}(0; q, m = 1) for q in (-1, 1)]
    st = PairedEMPICStepper(
        FourierGrid((4,), (T(2),)),
        ps;
        pair_rate = rate,
        pair_capacity = 8,
        pair_weight = 1,
        birth_limit = 3,
        seed = 17,
        n_sub = 3,
        c = 1,
        velocity = (1 / 32, 1 / 16, 0),
        id_namespace = namespace,
    )
    return init!(st)
end

function snapshot(st)
    s = deepcopy(H._checkpoint_state(st, st.species))
    r = s.last_birth
    return merge(s, (last_birth = ntuple(i -> getfield(r, i), fieldcount(typeof(r))),))
end
function shifted(s)
    r = s.last_birth
    changed = typeof(r)(
        nextfloat(r.opening_time),
        r.born,
        r.carried_energy_change,
        r.carried_momentum_change,
    )
    inner = merge(s.inner, (time = nextfloat(s.inner.time),))
    return merge(s, (last_birth = changed, inner = inner))
end

function clock_trial(dir, T, namespace)
    a, b, c = T(3 / 32), T(3 / 128), T(3 / 512)
    original = make(T, namespace)
    rate = Q(original.pair_rate)
    due(t) = floor(Int, rate * Q(t))
    times = (a, a + b, a + b + c)
    @test map(due, times) == (3, 4, 4)
    @test map(due, nextfloat.(times)) == (3, 4, 5)
    replay(x, h) = foldl(+, fill(h / 3, 3); init = x)
    @test replay(zero(T), a) == a
    @test replay(zero(T), nextfloat(a)) == nextfloat(a, 2)
    @test replay(nextfloat(a), b) == nextfloat(a + b)
    @test replay(nextfloat(a + b), c) == nextfloat(a + b + c)
    step!(original, a)
    @test original.born == 3
    step!(original, b)
    @test original.born == 4
    raw = joinpath(dir, "raw")
    archive = joinpath(dir, "archive")
    save_checkpoint(raw, original)
    archive_run(archive, original; rng_seed = 17)
    s = deserialize(raw)
    meta = H.load_run(archive).meta
    saved = snapshot(original)
    step!(original, c)
    @test original.born == 4
    expected = snapshot(original)
    for schema in (1, 2), (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
        eligible =
            schema == 2 ? s : merge(Base.structdiff(s, (; field_sha256 = nothing)), (schema = 1,))
        write!(state) = path == raw ? serialize(path, state) : H.save_run(path, state, meta)
        target = make(T, namespace)
        step!(target, a)
        previous = snapshot(target)
        write!(shifted(eligible))
        refused = false
        try
            load!(target, path)
        catch err
            err isa ArgumentError || rethrow()
            occursin("opening cannot follow the first macro", sprint(showerror, err)) || rethrow()
            refused = true
        end
        same = isequal(previous, snapshot(target))
        @test refused == same == !BEFORE
        @test !target.busy[]
        refused && step!(target, b)
        step!(target, c)
        @test target.born == (BEFORE ? 5 : 4)
        !BEFORE && @test isequal(snapshot(target), expected)
        println((;
            T,
            namespace,
            schema,
            mode = basename(path),
            refused,
            preserved = same,
            born = target.born,
        ))
        write!(eligible)
        load!(target, path)
        @test isequal(snapshot(target), saved)
        step!(target, c)
        @test isequal(snapshot(target), expected)
    end
end

println((; version = VERSION, mode = only(ARGS), threads = Threads.nthreads()))
@testset "Pair supply and unreachable first clocks" begin
    mktempdir(@__DIR__) do directory
        for T in (Float32, Float64), namespace in (:shared, :per_species)
            @testset "$T $namespace" begin
                clock_trial(directory, T, namespace)
            end
        end
    end
end
