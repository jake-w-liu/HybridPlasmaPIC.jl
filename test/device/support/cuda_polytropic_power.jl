@testset "Polytropic pressure $n $T $shape $gamma" for (n, T, shape, gamma, mode) in (
    ((8,), Float32, TSC(), 5 / 3, :ideal),
    ((9,), Float64, CIC(), 4 / 3, :ideal),
    ((5, 4), Float32, PCS(), 1.5, :damping),
    ((6, 5), Float64, TSC(), 5 / 3, :damping),
    ((4, 3, 2), Float32, CIC(), 3, :mixture),
    ((5, 4, 3), Float64, NGP(), 1.625, :mixture),
)
    closure = PolytropicElectrons(T(3 / 32), T(5 / 4), T(gamma))
    options = mode === :ideal ? (;) : (; η = 1 / 64, ηH = 1 / 1024, mixture = mode === :mixture)
    cartesian_case(n, T, shape; NB = 2, closure, polytropic_power = :scaled, options...)
end

@testset "Pressure with a large binary exponent $T" for T in (Float32, Float64)
    p = ParticleSet{1,T}(8)
    p.x[1] .= 0:7
    p.weight .= one(T)
    make(c, policy = :scaled) = cuda_hybrid_stepper(
        (8,),
        (T(8),),
        HybridModel(c),
        resident(p);
        dt = T(1 / 64),
        polytropic_power = policy,
    )
    power(a, b, gamma) = PolytropicElectrons(T(a), T(b), T(gamma))
    @test_throws ArgumentError make(IsothermalElectrons(one(T)))
    @test_throws ArgumentError make(power(1, 1, 1))
    @test_throws ArgumentError make(power(1, 1, nextfloat(T(3))))
    @test_throws ArgumentError make(power(1, 1, 1.5), :plain)
    for gamma in T.((4 / 3, 5 / 3, 3))
        st = init!(make(power(0, one(T), gamma)))
        @test all(iszero, cuda_hybrid_host_snapshot(st).fields.pe)
    end
    for shift in (T === Float32 ? (99, -99) : (777, -777))
        # The ratio raised to gamma is outside T, but p0 compensates.
        scale = ldexp(one(T), shift)
        gamma = T(5 / 3)
        c = power(scale, scale, gamma)
        st = init!(make(c))
        saved = cuda_hybrid_host_snapshot(st)
        expected = T(BigFloat(scale)^(1 - BigFloat(gamma)))
        @test all(x -> abs(x - expected) <= eps(expected), saved.fields.pe)
        @test all(iszero, saved.fields.gradp[1])
        @test_throws ArgumentError init!(make(power(1, scale, gamma)))
    end
    # A normal pressure becomes subnormal after a change of density.
    st = init!(make(power(floatmin(T), 1, 1.5)))
    before = cuda_hybrid_host_snapshot(st)
    fill!(st.species[1].weight, T(1 / 2))
    @test_throws ArgumentError step!(st)
    fill!(st.species[1].weight, one(T))
    @test isequal(before, cuda_hybrid_host_snapshot(st))
end
