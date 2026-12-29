using Random, HybridPlasmaPIC, LinearAlgebra, FFTW, Test
const H = HybridPlasmaPIC
FFTW.set_num_threads(1)
@show VERSION Sys.CPU_NAME Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    H,
)
@assert startswith(pathof(H), pwd())
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
let base = replace(
        read(joinpath(ENV["REACTION_PRIOR"], "src", "particles", "collisions.jl"), String),
        "\r\n" => "\n",
    )
    a = findfirst("function collide_neutral_mcc!(", base)
    b = findnext(
        "# ---------------------------------------------------------------- electron-impact ionization",
        base,
        last(a),
    )
    body = replace(
        base[first(a):first(b)-1],
        "_neutral_mcc_apply!" => "_a219_before_apply!",
        "collide_neutral_mcc!" => "_a219_before!",
    )
    Core.eval(H, Meta.parseall(body))
end
function run(f::F, ps, work, rng, v, u, h, rate) where {F}
    for c = 1:3
        fill!(ps.v[c], v[c])
    end
    f(ps, h; nσ = rate, m_n = 2, T_n = 0, u_n = u, rng, work)
    return rng
end
function bench(T, mode; n = 8192)
    tiny = nextfloat(zero(T))
    v, u, h, rate = if mode === :ordinary
        T.((3.0, 4.0, 5.0)), T.((2.5, 1.25, 0.375)), T(0.25), T(0.5)
    elseif mode === :aligned
        T.((8, 0.875, 1)), T.((8, 0.875, -0.5)), one(T), T(100)
    elseif mode === :streaming
        T.((8, 0.875, 1)), T.((8, 0.875, -0.5)), one(T), one(T)
    else
        (4tiny, zero(T), zero(T)), (zero(T), zero(T), zero(T)), T(64) / eps(T), inv(floatmin(T))
    end
    old = ParticleSet{1,T}(n; q = -1, m = 1)
    new = deepcopy(old)
    work = ntuple(_ -> zeros(T, n), 3)
    for f in (H._a219_before!, collide_neutral_mcc!)
        run(f, new, work, Xoshiro(1911), v, u, h, rate)
    end
    times = zeros(2, 13)
    bytes = zeros(Int, 2, 13)
    changed = 0
    for k = 1:13
        before = Xoshiro(8011 + k)
        after = copy(before)
        for phase in (isodd(k) ? (1, 2) : (2, 1))
            sample = if phase == 1
                @timed run(H._a219_before!, old, work, before, v, u, h, rate)
            else
                @timed run(collide_neutral_mcc!, new, work, after, v, u, h, rate)
            end
            times[phase, k] = 1e6sample.time
            bytes[phase, k] = sample.bytes
        end
        @test before == after
        same = isequal(old.v, new.v)
        if !same
            rng = Xoshiro(8011 + k)
            for p = 1:n
                ntuple(_ -> randn(rng, T), 3)
                b = rand(rng, T)
                if mode === :tiny || b < -expm1(-rate * h * hypot((v .- u)...))
                    z = 2rand(rng, T) - 1
                    turn = rand(rng, T)
                    v0 = map(x -> x[p], old.v)
                    v1 = map(x -> x[p], new.v)
                    isequal(v0, v1) && continue
                    changed += 1
                    y, x = sincospi(2big(turn))
                    r = sqrt(1 - big(z)^2)
                    ref =
                        (
                            big.(v) .+ 2 .* big.(u) .+
                            2sqrt(sum(abs2, big.(v) .- big.(u))) .* (x * r, y * r, big(z))
                        ) ./ 3
                    @test T.(ref) == v1
                end
            end
            @test before == rng
        end
    end
    med = x -> ntuple(i -> sort(x[i, :])[7], 2)
    μs = med(times)
    allocations = med(bytes)
    ratio = μs[2] / μs[1]
    println((; T, mode, n, changed, μs, allocations, ratio, peak = Int(Sys.maxrss())))
    println((; times, bytes))
    @test ratio <= 1.5
    if mode != :tiny
        @test allocations == (0, 0)
    else
        @test allocations[2] <= 1.5 * allocations[1]
    end
    flush(stdout)
end
@testset "Warm alternating cost and independent changes" begin
    for T in (Float32, Float64), mode in (:ordinary, :streaming, :aligned, :tiny)
        bench(T, mode)
    end
end
