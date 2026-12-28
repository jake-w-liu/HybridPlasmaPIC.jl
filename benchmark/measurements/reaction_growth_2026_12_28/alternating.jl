using HybridPlasmaPIC, Random, LinearAlgebra
const H = HybridPlasmaPIC
filename = joinpath(only(ARGS), "src", "particles", "collisions.jl")
s = replace(read(filename, String), "\r\n" => "\n")
first_pos = first(findfirst("function _neutral_mcc_apply!(", s))
prior = first(findfirst("@inline function _neutral_drift_component(", s))
stop = first(findnext("\nend\n", s, prior)) + 4
Base.include_string(
    H,
    replace(s[prior:stop], "_neutral_drift_component" => "_old_neutral_drift_component"),
    filename,
)
last_pos = first(findnext("\nend\n", s, first_pos)) + 4
Base.include_string(
    H,
    replace(
        s[first_pos:last_pos],
        "_neutral_mcc_apply!" => "_previous_neutral_mcc_apply!",
        "_neutral_drift_component" => "_old_neutral_drift_component",
    ),
    filename,
)
function measure!(f, ps, original, rng, gas, work)
    foreach(copyto!, ps.v, original)
    copy!(rng, Xoshiro(7))
    return @timed f(nothing, ps, gas..., rng, work)
end
function paired(T)
    n = 65536
    ps = ParticleSet{1,T}(n; q = -1, m = 1)
    original = ntuple(i -> randn(Xoshiro(i), T, n), 3)
    rng = Xoshiro(7)
    work = ntuple(_ -> zeros(T, n), 3)
    gas = (T(1), T(1), T(0.5), T(4), T(1), (T(0.2), T(-0.1), T(0.5)))
    previous = () -> measure!(H._previous_neutral_mcc_apply!, ps, original, rng, gas, work)
    candidate = () -> measure!(H._neutral_mcc_apply!, ps, original, rng, gas, work)
    previous()
    ref = deepcopy((ps.v, rng))
    candidate()
    @assert isequal(ref, (ps.v, rng))
    ratios = Float64[]
    times = Tuple{Float64,Float64}[]
    for k = 1:51
        first, second = isodd(k) ? (previous(), candidate()) : (candidate(), previous())
        a, b = isodd(k) ? (first, second) : (second, first)
        @assert a.bytes == 0 && b.bytes == 0
        push!(times, (a.time, b.time))
        push!(ratios, b.time / a.time)
    end
    println(
        T,
        " median ratio ",
        sort(ratios)[26],
        " quartiles ",
        sort(ratios)[[13, 39]],
        " allocation=0 median ms ",
        1000 .* (sort(getindex.(times, 1))[26], sort(getindex.(times, 2))[26]),
    )
    println(T, " raw ", times)
end
println("Julia ", VERSION, " threads ", Threads.nthreads(), " BLAS ", BLAS.get_num_threads())
paired(Float32)
paired(Float64)
