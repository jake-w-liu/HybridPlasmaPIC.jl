using HybridPlasmaPIC, LinearAlgebra, FFTW, Serialization, Random, Test
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
median(v) = sort(v)[6]
@assert VERSION == v"1.13.5" && startswith(pathof(H), pwd())
@assert Threads.nthreads() == 1 == BLAS.get_num_threads() == FFTW.get_num_threads()
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
include(joinpath(pwd(), "benchmark/source_restart.jl"))
function install(name)
    ios = joinpath(ENV["REACTION_PRIOR"], "src", "io")
    targets = [
        :_ionizing_es_check_earlier_exhaust,
        :_ionizing_es_replay_maxwell_bath,
        :_ionizing_es_product_probability,
        :_ionizing_es_forced_birth,
        :_ionizing_es_ordered_births,
        :_ionizing_es_birth_prefixes,
        :_ionizing_es_extend_prefix!,
        :_ionizing_es_cold_survivors,
        :_ionizing_es_validate_legacy_primaries,
        :_ionizing_es_check_survivors,
        :_ionizing_es_product_survivors,
        :_validate_ionizing_es_checkpoint,
        :_validate_ionizing_es_source_checkpoint,
        :_validate_checkpoint_state,
    ]
    names = Dict(n => Symbol("_a205_", name, n) for n in targets)
    function rename!(x)
        x isa Expr || return x === :_validate_checkpoint_state ? x : get(names, x, x)
        map!(rename!, x.args, x.args)
        return x
    end
    for filename in
        ("ionizing_electrostatic_checkpoint.jl", "ionizing_es_maxwellian_target_checkpoint.jl")
        code = Meta.parseall(read(joinpath(ios, filename), String))
        for fn in code.args
            fn isa Expr && fn.head == :function || continue
            sig = fn.args[1]
            while sig isa Expr && sig.head in (:where, :(::))
                sig = sig.args[1]
            end
            sig isa Expr && sig.head == :call && sig.args[1] in targets || continue
            if sig.args[1] === :_validate_checkpoint_state
                sig.args[1] = names[:_validate_checkpoint_state]
            end
            Core.eval(H, rename!(fn))
        end
    end
    return map(x -> names[x], (:_validate_checkpoint_state, :_validate_ionizing_es_checkpoint))
end
const namesold = install("baseline")
const old = map(x -> getfield(H, x), namesold)
const new = (H._validate_checkpoint_state, H._validate_ionizing_es_checkpoint)
function execute(pair, st, rec)
    return first(pair)(rec, st)
end
const repeats = 1
@assert repeats in (1, 4)
@show repeats
const batch = Ref(1)
function measured(pair, n, st, rec)
    t = @timed for q = 1:(repeats*n*batch[])
        execute(pair, st, rec)
    end
    return (ms = t.time * 1e3, bytes = t.bytes, gc_ms = t.gctime * 1e3)
end
function check(name, kind, trial, n, st, rec)
    a, b = Float64[], Float64[]
    allocA, allocB = Int[], Int[]
    for k = 1:11
        before, after = if isodd(k)
            measured(old, 1, st, rec), measured(trial, n, st, rec)
        else
            right = measured(trial, n, st, rec)
            measured(old, 1, st, rec), right
        end
        println((; name, kind, k, before, after, peak = Sys.maxrss()))
        push!(a, before.ms)
        push!(b, after.ms)
        push!(allocA, before.bytes)
        push!(allocB, after.bytes)
    end
    rm, mp = median(b) / median(a), median(b ./ a)
    screen = n == 2 ? min(rm, mp) > 1.5 : max(rm, mp) <= 1.5
    println(
        "SUMMARY ",
        (;
            name,
            kind,
            rm,
            mp,
            first_ms = median(a),
            second_ms = median(b),
            bytesA = minimum(allocA),
            bytesB = minimum(allocB),
            screen,
        ),
    )
    flush(stdout)
    screen
end


function stress(T, kind, n)
    g = FourierGrid((128,), (one(T),))
    e, i = ps = [ParticleSet{1,T}(n; q = sign * 2^-30, m = sign < 0 ? 1 : 4) for sign in (-1, 1)]
    i.id .+= n
    e.weight .= i.weight .= T(1 / n)
    e.x[1] .= i.x[1] .= (T.(1:n) .- T(0.5)) ./ n
    e.v[2] .= T(1)
    wind = (T(0), kind === :fast ? T(2)^24 : T(1 // 4), T(0))
    inlet =
        (rate = 3, velocity = (T(1 // 2), wind[2], T(1 // 8)), thermal_energy_per_neutral = 3 // 16)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 64,
        neutral_velocity = wind,
        neutral_thermal_energy = 5,
        neutral_exhaust = kind === :fast ? (times = (0, 1 / 16), rates = (8, 8)) : T(1 // 8),
        neutral_feed = kind === :mixed ? inlet : nothing,
        cross_section = kind === :fast ? T(0) : T(1 // 256),
        E_iz = T(1 // 8),
        rng = Xoshiro(33),
    )
    init!(st, ps)
    for k = 1:8
        step!(st, ps, T(k) / T(128))
    end
    rec = deepcopy(H._checkpoint_state(st, ps))
    name = Symbol(T, kind, n)
    @show name rec.total.events
    @assert same(execute(old, st, rec), execute(new, st, rec))
    # Ensure the old side actually accepts a corrupted record where the patch should refuse.
    if kind === :fast
        amount = rec.bath_total_exhaust.energy - (1 // 4)
        bad = merge(rec, (bath_total_exhaust = merge(rec.bath_total_exhaust, (energy = amount,)),))
        execute(old, st, bad)
        @test_throws "earlier Maxwellian exhaust energy" execute(new, st, bad)
    end
    batch[] = n > 100 ? 1 : 20
    measured(old, 1, st, rec)
    measured(old, 2, st, rec)
    measured(new, 1, st, rec)
    result = check(name, :same, old, 1, st, rec)
    result &= check(name, :double, old, 2, st, rec)
    result &= check(name, :changed, new, 1, st, rec)
    @assert isequal(rec, H._checkpoint_state(st, ps))
    return result
end
results = Bool[]
for T in (Float32, Float64), kind in (:fast, :decay, :mixed), n in (8, 2048)
    push!(results, stress(T, kind, n))
end
@show results Sys.maxrss()
@assert all(results)
