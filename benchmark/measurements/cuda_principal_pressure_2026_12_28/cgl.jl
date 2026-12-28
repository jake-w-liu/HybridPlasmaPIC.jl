include("setup.jl")
function cgl(T, D, d, pp, pa; verify = false)
    n = ntuple(i -> i == d ? 4 : 2, D)
    L = T.(n)
    B = ntuple(i -> fill(T(i == d), n), 3)
    ps = ParticleSet{D,T}(prod(n))
    for (i, I) in enumerate(CartesianIndices(n))
        for j = 1:D
            ps.x[j][i] = I[j] - 1
        end
        ps.weight[i] = T(I[d] == 2 ? 2 : 1)
    end
    law = CGLElectrons{T}(T(pp), T(pa))
    function make(h)
        init!(
            cuda_hybrid_stepper(
                n,
                L,
                HybridModel(law),
                resident(ps);
                dt = T(h),
                B = map(resident, B),
                shape = NGP(),
            ),
        )
    end
    st = make(1 / 64)
    piv = cuda_hybrid_host_snapshot(st)
    val = T(7pi / 4) * T(pa)
    function inspect(h)
        st = make(h)
        s = cuda_hybrid_host_snapshot(step!(st))
        z = only(s.species).v[d][1]
        target = -T(h / 2) * val
        println((
            T = T,
            D = D,
            d = d,
            pp = pp,
            pa = pa,
            pressure = piv.gyrotropic.fields.parallel[1],
            expected = val,
            actual = piv.fields.gradp[d][1],
            v = z,
            vref = target,
            n0 = piv.fields.n[1],
            n1 = s.fields.n[1],
            ep = maximum(abs, s.fields.E[d]),
            policy = s.policy,
        ))
        flush(stdout)
        if verify
            @test piv.fields.gradp[d][1] ≈ val rtol = 8eps(T) atol = 0
            @test z ≈ target rtol = 16eps(T) atol = 0
            @test all(iszero, piv.fields.gradp[mod1(d + 1, 3)])
            @test all(iszero, piv.fields.gradp[mod1(d + 2, 3)])
            @test all(iszero, s.fields.J[1])
        end
    end
    inspect(1 / 64)
end
for T in (Float32, Float64), d in (1, 2)
    cgl(T, 2, d, 2.0^60, 1)
end
for T in (Float32, Float64)
    cgl(T, 3, 3, 2.0^60, 1)
end
