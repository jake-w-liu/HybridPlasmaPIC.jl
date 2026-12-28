using HybridPlasmaPIC, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
include("reference.jl")
@show VERSION pathof(H) Threads.nthreads()
function read_result(f, T, args)
    try
        return f(T, args..., "velocity")
    catch err
        (err isa ArgumentError && err.msg == "velocity is outside its materialized range") ||
            rethrow()
        return nothing
    end
end
function verify(T, xyz)
    a, b, c = xyz
    actual = read_result(H._round_inverse_root_sum, T, xyz)
    expected = read_result(Reference._round_inverse_root_sum, T, xyz)
    @test isequal(actual, expected)
    y = BigFloat(a) + BigFloat(b) / sqrt(BigFloat(c))
    z = T(y)
    if isfinite(z)
        @test isequal(actual, z)
    else
        @test actual === nothing
    end
end
function data()
    g = Xoshiro(56863)
    q() = big(rand(g, 1:2^49)) // big(rand(g, 1:2^47))
    f() = rand(g, Bool) ? q() : -q()
    scale(k) = big(2)^max(0, k) // big(2)^max(-k, 0)
    @testset "One-round affine square roots" begin
        setprecision(4096) do
            for T in (Float16, Float32, Float64)
                for i = 1:4000
                    k = rand(g, -1200:1200)
                    a, b, c = f(), f(), q()
                    verify(T, (a * scale(k), b * scale(k), c))
                    if i <= 1000
                        z = Q(round(sqrt(BigFloat(c)) * big(2)^i)) * scale(-i)
                        verify(T, (-a / z, a, c))
                    end
                end
            end
        end
    end
    return [(f(), f(), q()) for i = 1:4096]
end
function count_time(F, T, items)
    dest = zeros(T, length(items))
    for i in eachindex(items)
        dest[i] = F(T, items[i]..., "velocity")
    end
    return dest
end
function paired(items)
    for T in (Float32, Float64)
        old, new = Reference._round_inverse_root_sum, H._round_inverse_root_sum
        @test isequal(count_time(old, T, items), count_time(new, T, items))
        for i = 1:6, tag in (isodd(i) ? (:old, :new) : (:new, :old))
            GC.gc()
            m = @timed count_time(tag === :old ? old : new, T, items)
            println((; T, i, tag, ms = 1e3 * m.time, m.bytes, m.gctime))
            flush(stdout)
        end
    end
end
paired(data())
