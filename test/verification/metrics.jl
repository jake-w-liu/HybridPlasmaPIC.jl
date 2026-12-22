# Checks of the coupling between particles and fields and of the shock operators.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

@testset "The work of the field on every particle is added up, $T" for T in (Float32, Float64)
    g = FourierGrid((4, 3), (T(2), T(3)))
    ps = ParticleSet{2,T}(2; q = 2, m = 3)
    foreach(d -> ps.x[d] .= (0.3, 1.1), 1:2)
    foreach(c -> ps.v[c] .= (c, -2), 1:3)
    E = map(e -> fill(T(e), 4, 3), (0.25, -0.5, 1.5))
    for shape in (NGP(), CIC(), TSC())
        work = T[1, 2]
        @test particle_work!(work, ps, E, g, shape, 0.5) === work
        # The products of velocity and field are 0.25 - 1 + 4.5 and -2*1.25.
        @test work ≈ [1 + 3.75, 2 - 2.5] rtol = 16eps(T)
    end
    work = T[1, 2]
    check_inputs(
        "work length 1 ≠ particle count 2" => () -> particle_work!(T[0], ps, E, g, CIC(), 1),
        "dt must be finite" => () -> particle_work!(work, ps, E, g, CIC(), NaN),
    )
    @test work == [1, 2]
end

@testset "The divergence on the shock grid converges as its operator" begin
    # One-sided differences at the walls reduce the second order by one half.
    residual(nx) = mixed_divcurl_residual(SBP1D(5, 2.0), nx, 16, 2pi)
    coarse, fine = residual(65), residual(129)
    @test 1.4 < log2(coarse / fine) < 1.6
    @test 1e-5 < fine < 1e-2
    s = SBP1D(5, 1.0)
    check_inputs(
        "need nx ≥ 3" => () -> mixed_divcurl_residual(s, 2, 8, 1),
        "need ny ≥ 2" => () -> mixed_divcurl_residual(s, 3, 1, 1),
        "Ly must be finite and positive" => () -> mixed_divcurl_residual(s, 3, 8, 0),
    )
end
