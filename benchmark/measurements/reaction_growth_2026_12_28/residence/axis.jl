using HybridPlasmaPIC, Test, Random, FFTW, LinearAlgebra
FFTW.set_num_threads(1)
const H = HybridPlasmaPIC
@show VERSION Sys.CPU_NAME Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    H,
)
@assert startswith(pathof(H), pwd())
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
Q = Rational{BigInt}
function brute(x, v, w, h, n)
    p = x / w
    g = v * h / w
    counts = map(0:n-1) do i
        a = p + i * g
        b = a + g
        max(0, ceil(Int, max(a, b)) - floor(Int, min(a, b)) - 1)
    end
    return (maximum(counts), argmax(counts) - 1)
end
function check()
    rng = Xoshiro(189)
    for k = 1:40000
        x = rand(rng, 0:19) // rand(rng, 1:19)
        v = rand(rng, -19:19) // rand(rng, 1:19)
        w = rand(rng, 1:19) // rand(rng, 1:19)
        h = rand(rng, 1:19) // rand(rng, 1:19)
        n = rand(rng, 1:24)
        ref = brute(x, v, w, h, n)
        result = H._ionizing_es_axis_crossings(Q(x), Q(v), Q(w), Q(h), n)
        ref == result || error((; x, v, w, h, n, ref, result))
    end
    for (x, v, expect) in (
        (1 // 4, 1 // 4, 0),
        (1 // 8, 1 // 4, 1),
        (1 // 4, -1 // 4, 0),
        (0, -1, 0),
        (1 // 4, 2, 2),
        (1 // 3, 3 // 4, 1),
    )
        @test first(H._ionizing_es_axis_crossings(Q(x), Q(v), Q(1), Q(1), typemax(Int))) == expect
    end
end
@testset "40,000 independent counts plus extreme repetition" begin
    check()
end
