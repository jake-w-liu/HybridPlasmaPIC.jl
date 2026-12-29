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
    for filename in ("ionizing_electrostatic_checkpoint.jl",)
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
const repeats = length(ARGS) == 1 ? 1 : parse(Int, ARGS[2])
@assert repeats in (1, 4)
@show repeats
function measured(pair, n, st, rec)
    t = @timed for q = 1:(repeats*n)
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


function stress(T, moving, law, n = 65536; binding)
    g = FourierGrid((1024,), (one(T),))
    u = T(moving ? 1 : 0)
    dens = T(2n)
    area = 64 / dens
    cross_section =
        law === :scalar ? area :
        (
            energy = law === :knot ? (0, 1 // 2, 1) : (0, 1, 2),
            cross_section = (area, area, area),
            above_table = :zero,
        )
    ps = [ParticleSet{1,T}(n; q = -1, m = 1), ParticleSet{1,T}(n; q = 1, m = 4)]
    for (s, p) in enumerate(ps)
        p.weight .= 1
        p.id .= n * (s - 1) .+ (1:n)
        p.x[1] .= (T.(1:n) .- T(0.5)) ./ n
    end
    ps[1].v[2] .= u + one(T)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = dens,
        cross_section,
        E_iz = binding,
        neutral_velocity = (zero(T), u, zero(T)),
        rng = Xoshiro(3),
    )
    init!(st, ps)
    step!(st, ps, one(T))
    rec = deepcopy(H._checkpoint_state(st, ps))
    name = Symbol(T, moving ? :moving : :fixed, law, binding == 0 ? :zero : :positive)
    @assert rec.last.events == n
    @assert same(execute(old, st, rec), execute(new, st, rec))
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
for binding in (0, 3 / 8),
    T in (Float32, Float64),
    law in (:scalar, :table, :knot),
    moving in (false, true)

    push!(results, stress(T, moving, law; binding))
end
@show results Sys.maxrss()
@assert all(results)
