function verify_chart(T, n::NTuple{D}, charge_sum) where {D}
    dx, x, w =
        T === Float64 ? (0x1p100, 0x1p-1000, 0x1p970) :
        (Float32(2)^40, Float32(2)^(-120), Float32(2)^100)
    L = ntuple(d -> T(n[d] * (d == 1 ? dx : one(T))), D)
    target = T(Rational{BigInt}(w) * Rational{BigInt}(x) / Rational{BigInt}(dx)^2)
    @test iszero(x / dx) && isfinite(target) && target > floatmin(T)
    function es_at(z)
        rows = map((-1, 1)) do q
            p = ParticleSet{D,T}(1; q = T(q), m = one(T))
            p.x[1][1] = q > 0 ? z : zero(T)
            p.weight[1] = w
            p.id[1] = q > 0 ? 2 : 1
            to_device(p)
        end
        cuda_electrostatic_stepper(n, L, collect(rows); dt = T(1 / 8), charge_sum, shape = CIC())
    end
    es = es_at(x)
    @test_throws ArgumentError init!(es)
    @test !es.initialized
    es = init!(es_at(zero(T)))
    snap = cuda_electrostatic_host_snapshot(es)
    @test all(iszero, snap.fields.rho)
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        save_checkpoint(raw, es)
        load_checkpoint!(es, raw)
        @test isequal(snap, cuda_electrostatic_host_snapshot(es))
    end
    if T === Float32
        sub = dx * nextfloat(zero(T))
        legal = init!(es_at(sub))
        @test cuda_electrostatic_host_snapshot(legal).fields.rho[2] ==
              T(Float64(w) * Float64(nextfloat(zero(T))) / Float64(dx))
    end
    function hy_at(z, policy = nothing)
        p = ParticleSet{D,T}(prod(n))
        for (i, I) in enumerate(CartesianIndices(n))
            for d = 1:D
                p.x[d][i] = (I[d] - 1) * (d == 1 ? dx : one(T))
            end
            p.weight[i] = dx
            p.id[i] = i
        end
        p.x[1][1] = z
        p.weight[1] = w
        p.weight[2] = dx * target
        model = HybridModel(IsothermalElectrons(zero(T)); nfloor = target / 2)
        cuda_hybrid_stepper(
            n,
            L,
            model,
            to_device(p);
            dt = T(1 / 16),
            shape = CIC(),
            particle_coordinates = policy,
        )
    end
    hy = hy_at(x)
    @test_throws ArgumentError init!(hy)
    @test !hy.initialized
    hy = init!(hy_at(zero(T)))
    @test cuda_hybrid_host_snapshot(hy).fields.n[2] == target
    if T === Float32
        legal = init!(hy_at(x, :compensated))
        @test cuda_hybrid_host_snapshot(legal).fields.n[2] == 2target
    end
    println("range probe ", (; T, n, charge_sum, x, dx, target))
    flush(stdout)
end
@testset "CIC chart multidimensional direct" begin
    for (T, n, sum) in (
        (Float64, (8, 3), nothing),
        (Float32, (8, 2, 2), :signed_bins),
        (Float32, (8,), nothing),
        (Float64, (8,), nothing),
    )
        verify_chart(T, n, sum)
    end
end
