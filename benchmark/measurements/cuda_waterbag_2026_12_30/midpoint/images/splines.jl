using HybridPlasmaPIC, LinearAlgebra, Random, Test
BLAS.set_num_threads(1)
@assert VERSION >= v"1.13" && Threads.nthreads() == 1
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(HybridPlasmaPIC)
const patched = only(ARGS) == "after"
@assert isdefined(HybridPlasmaPIC, :_periodic_spline_stencil) == patched
function audit(T)
    p = ParticleSet{1,T}(1)
    g = FourierGrid((5,), (T(5),))
    gap = eps(T) / 8
    half = -T(0.5)
    for (shape, x, scale, node) in (
        (CIC(), -gap, inv(gap), 5),
        (TSC(), prevfloat(half), T(2) / (half - prevfloat(half))^2, 4),
        (PCS(), -gap, T(6) / gap^3, 4),
    )
        p.x[1][1] = x
        p.weight[1] = scale
        field = zeros(T, 5)
        field[node] = scale
        gathered = only(gather_scalar!(zeros(T, 1), field, p, g, shape))
        deposited = deposit_scalar!(similar(field), p, p.weight, g, shape)[node]
        @test gathered == deposited
        @test gathered ≈ (patched ? one(T) : zero(T)) atol = 2eps(T)
        println((; T, shape, x, node, gathered, deposited))
    end
end
function costs(T)
    rng = Xoshiro(266)
    n = 257
    count = 65536
    g = FourierGrid((n,), (T(4),))
    field = rand(rng, T, n)
    p = ParticleSet{1,T}(count)
    p.x[1] .= rand(rng, T, count) .* T(4)
    p.weight .= T(1 / 2)
    out, cloud = zeros(T, count), similar(field)
    for shape in (NGP(), CIC(), TSC(), PCS())
        pair() = begin
            gather_scalar!(out, field, p, g, shape)
            deposit_scalar!(cloud, p, p.weight, g, shape)
        end
        pair()
        @test abs(sum(Float64, cloud) - count / 2) <= count * eps(T)
        # Compare work at higher precision so rounding in the two
        # long reductions cannot dominate the tested stencil error.
        plain = abs(sum(Float64, out) / 2 - dot(Float64.(field), Float64.(cloud)))
        work = setprecision(BigFloat, 256) do
            abs(sum(BigFloat, out) / 2 - dot(BigFloat.(field), BigFloat.(cloud)))
        end
        println((; T, shape, plain, work = Float64(work), limit = count * eps(T)))
        @test work <= count * eps(T)
        costs = [@timed pair() for _ = 1:25]
        med(f) = sort(map(f, costs))[13]
        println((;
            T,
            shape,
            count,
            total = sum(Float64, out),
            micros = med(v -> v.time) * 1e6,
            bytes = med(v -> v.bytes),
        ))
    end
end
@testset "Gather and deposit at translated splines and ordinary points" begin
    for T in (Float32, Float64)
        audit(T)
        costs(T)
    end
end
