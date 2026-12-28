using LinearAlgebra, FFTW, Random, Test, HybridPlasmaPIC
FFTW.set_num_threads(1)
const Q = Rational{BigInt}
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    HybridPlasmaPIC,
)
@assert VERSION >= v"1.13" &&
        Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert startswith(abspath(pathof(HybridPlasmaPIC)), abspath(pwd()))
function moments(T, n = 16384; tiny = false)
    p = ParticleSet{1,T}(n; q = -1, m = 1)
    h = tiny ? T(64) / eps(T) : T(0.5)
    rate = tiny ? inv(floatmin(T)) : T(5 / 16)
    speed = tiny ? 4nextfloat(zero(T)) : T(4)
    work = ntuple(_ -> zeros(T, n), 3)
    function batch(seed)
        p.v[1] .= speed
        p.v[2] .= p.v[3] .= 0
        rng = Xoshiro(seed)
        collide_neutral_mcc!(p, h; nσ = rate, m_n = T(4), T_n = 0, rng, work)
        return rng
    end
    batch(32)
    times = [(@timed batch(222 + k)) for k = 1:5]
    println((;
        T,
        tiny,
        n,
        bytes = minimum(t.bytes for t in times),
        median_ms = 1e3 * sort([t.time for t in times])[3],
        checksum = map(v -> sum(Float64, v), p.v),
    ))
    tiny && return
    rows = findall(!=(speed), p.v[1])
    b = length(rows)
    eventp = 1 - exp(-5 / 8)
    zrate = (b - n * eventp) / sqrt(n * eventp * (1 - eventp))
    dirs = [[(Float64(p.v[c][j]) - (c == 1 ? 0.8 : 0.0)) / 3.2 for j in rows] for c = 1:3]
    zmean = map(a -> sum(a) / sqrt(b / 3), dirs)
    zvar = map(a -> (sum(abs2, a) - b / 3) / sqrt(b * (1 / 5 - 1 / 9)), dirs)
    error = maximum(j -> abs(sum(c -> dirs[c][j]^2, 1:3) - 1), 1:b)
    # The removed partners take the opposite momentum. Their mass is 4.
    energy = maximum(rows) do j
        abs(sum(c -> Float64(p.v[c][j])^2 + ((c == 1 ? 4.0 : 0.0) - p.v[c][j])^2 / 4, 1:3) - 16) / 16
    end
    println((; T, b, zrate, zmean, zvar, error, energy))
    @test maximum(abs, [zrate; zmean; zvar]) < 4.5
    @test max(error, energy) < 32eps(T)
    replay = Xoshiro(227)
    count = 0
    for j = 1:n
        ntuple(_ -> randn(replay, T), 3)
        if rand(replay, T) < eventp
            count += 1
            rand(replay, T)
            rand(replay, T)
        end
    end
    @test count == b && replay == last(times).value
end
function threshold(T, n = 8192)
    e = ParticleSet{1,T}(n; q = -1, m = 1)
    i = ParticleSet{1,T}(n; q = 1, m = 4)
    i.id .+= n
    e.v[3][1:n÷2] .= 1
    e.v[3][n÷2+1:end] .= 2
    rng = Xoshiro(333)
    shared = Ref(UInt64(2n + 1))
    measured = @timed ionize_mcc!(
        e,
        i,
        T(1 / 2);
        nσ_iz = T(1 / 2),
        E_iz = T(1 / 2),
        rng,
        e_nextid = shared,
        i_nextid = shared,
    )
    nb = measured.value
    @test all(==(one(T)), e.v[3][1:n÷2])
    @test length(unique([e.id; i.id])) == 2n + 2nb && shared[] == 2n + 2nb + 1
    @test sum(e.weight) == sum(i.weight) == n + nb
    p = 1 - exp(-0.5)
    zrate = (nb - n / 2 * p) / sqrt(n / 2 * p * (1 - p))
    @test abs(zrate) < 4.5
    loss = (5 * n / 2 - sum(x -> Float64(x)^2, e.v[3])) / 2
    @test abs(loss - nb / 2) < 16eps(T) * nb
    println((; T, nb, loss, zrate))
end
@testset "independent physics" begin
    for T in (Float32, Float64)
        moments(T)
        moments(T; tiny = true)
        threshold(T)
    end
end
