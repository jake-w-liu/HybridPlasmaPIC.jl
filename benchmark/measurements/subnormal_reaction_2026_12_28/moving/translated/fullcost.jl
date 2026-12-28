module BranchBefore
using HybridPlasmaPIC:
    ParticleSet,
    nparticles,
    _collision_new_depth,
    _collision_trial,
    _collision_velocity_work,
    _IEEEFloat,
    _neutral_drift_component,
    _neutral_mass_product,
    _neutral_sample,
    _neutral_precise_scatter
const source = read(joinpath(@__DIR__, "initial.jl"), String)
for name in ("_neutral_tiny_scatter", "_neutral_mcc_apply!")
    a = first(findfirst("function $name(", source))
    b = first(findnext("\nend\n", source, a)) + 3
    include_string(@__MODULE__, source[a:b], "before.jl")
end
end
function fullcost(T, mode; n = 8192)
    q = nextfloat(zero(T))
    d = mode in (:standard, :large) ? one(T) : floatmin(T)
    v = T(1.25) * d
    mn = mode === :large ? 32q : T(0.3)
    step = mode === :small ? T(64) / eps(T) : T(1024)
    u = (v - (mode === :small ? 32q : d / 8), v, v)
    rate = inv(d)
    p = ParticleSet{1,T}(n; q = -1, m = 1)
    work = ntuple(_ -> zeros(T, n), 3)
    seed = Xoshiro(79535)
    r = copy(seed)
    function init()
        foreach(x -> fill!(x, v), p.v)
        copy!(r, seed)
    end
    function step!(f)
        f(nothing, p, step, rate, zero(T), mn, one(T), u, r, work)
        nothing
    end
    function measure(f)
        init()
        bytes = @allocated step!(f)
        (bytes, deepcopy(p.v), copy(r))
    end
    function sample(f)
        init()
        return @elapsed step!(f)
    end
    fs = (BranchBefore._neutral_mcc_apply!, H._neutral_mcc_apply!)
    foreach(measure, fs)
    (a, w, nxt), (b, y, more) = map(measure, fs)
    @assert nxt == more
    wrong = count(j -> any(i -> w[i][j] != y[i][j], 1:3), 1:n)
    table = zeros(2, 17)
    for i = 1:17, j in (iseven(i) ? (2, 1) : (1, 2))
        table[j, i] = sample(fs[j])
    end
    ms = map(j -> 1000sort(table[j, :])[9], (1, 2))
    println((; T, mode, n, wrong, bytes = (a, b), ms, ratio = ms[2] / ms[1]))
end
for T in (Float32, Float64), mode in (:standard, :large, :small, :stress)
    fullcost(T, mode)
end
