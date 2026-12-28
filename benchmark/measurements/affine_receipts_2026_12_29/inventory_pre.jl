using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(H)
function ftz(f)
    old = get_zero_subnormals()
    set_zero_subnormals(true)
    try
        return f()
    finally
        set_zero_subnormals(old)
    end
end
function admission(g, ps, background)
    try
        ElectrostaticPIC(g, [ps]; background_charge = background)
        :accepted
    catch e
        occursin("periodic Poisson", sprint(showerror, e)) || rethrow()
        :rejected
    end
end
@testset "Exact inventories and neutrality in a flushing mode" begin
    for T in (Float32, Float64)
        u = nextfloat(zero(T))
        w = floatmin(T) / 2
        for v in (
            [u],
            [zero(T), u],
            [u, u, -u],
            [one(T), -one(T), u],
            [w, w, w, w, w, w],
            [floatmax(T), w, -floatmax(T), -u],
        )
            expected = sum(Q, v)
            actual = ftz(() -> H._exact_float_sum(v))
            println(T, " ", v, " sum / expected = ", actual / expected)
            @test actual == expected
        end
        ps = ParticleSet{1,T}(1; q = inv(floatmin(T)), m = 1)
        ps.x[1][1] = T(1) / 4
        ps.weight[1] = w
        g = FourierGrid((4,), (one(T),))
        expected_charge = Q(ps.q) * Q(w)
        @test expected_charge == 1 // 2
        for (background, status) in ((zero(T), :rejected), (-T(1) / 2, :accepted))
            normal = admission(g, ps, background)
            flushed = ftz(() -> admission(g, ps, background))
            println(
                "T=",
                T,
                " q=",
                ps.q,
                " w=",
                w,
                " expected charge=",
                expected_charge,
                " background=",
                background,
                " normal=",
                normal,
                " flushed=",
                flushed,
            )
            @test normal == status
            @test flushed == status
        end
    end
end
