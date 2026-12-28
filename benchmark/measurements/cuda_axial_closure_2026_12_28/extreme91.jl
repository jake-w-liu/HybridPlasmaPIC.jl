function extreme91(T, D, axis, e, tilt)
    n = ntuple(d -> d == axis ? 4 : 2, D)
    g = FourierGrid(n, T.(n))
    rho = Array{T}(undef, n)
    for I in CartesianIndices(n)
        rho[I] = I[axis] == 2 ? 2 : 1
    end
    B = ntuple(d -> fill(d == axis ? one(T) : T(tilt), n), 3)
    law = CGLElectrons{T}(ldexp(one(T), e), one(T))
    f = HybridFields{D,T}(n; anisotropic = true)
    f.n .= rho
    foreach(copyto!, f.B, B)
    out = ntuple(_ -> zeros(T, n), 3)
    original = (copy(rho), map(copy, B))
    anisotropic_pressure_force!(out, rho, B, law, g)
    @test isequal((rho, B), original)
    r = 2 * BigFloat(tilt)^2
    expect = T(big(π) / 4 * (7 / (1 + r)^2 + BigFloat(law.Cperp) * r / sqrt(1 + r)))
    @test out[axis][1] ≈ expect rtol = 24eps(T) atol = 0
    @test all(a -> all(isfinite, a), out)
    ohms_law!(f, HybridModel(law), g)
    @test isequal((f.n, f.B), original)
    @test all(a -> all(isfinite, a), f.E)
    @test f.E[axis][1] ≈ -expect rtol = 24eps(T) atol = 0
    raw = copy(rho)
    raw .*= law.Cperp
    old = copy(raw)
    result = zeros(T, n)
    deriv!(result, raw, g, axis)
    @test isequal(raw, old)
    @test result[1] ≈ T(big(π) / 4 * BigFloat(law.Cperp)) rtol = 24eps(T) atol = 0
    raw[1] = nextfloat(zero(T))
    old = copy(raw)
    @test_throws "dynamic range" deriv!(result, raw, g, axis)
    @test isequal(raw, old)
    println(
        "extreme ",
        T,
        " D",
        D,
        " axis ",
        axis,
        " tilt ",
        tilt,
        " expected ",
        expect,
        " actual ",
        out[axis][1],
    )
end
@testset "extreme serial pressure and scale restoration" begin
    for (T, e) in ((Float32, 124), (Float64, 1020)),
        D = 1:3,
        axis = 1:D,
        tilt in (zero(T), ldexp(one(T), -(e ÷ 2)))

        extreme91(T, D, axis, e, tilt)
    end
end
flush(stdout)
