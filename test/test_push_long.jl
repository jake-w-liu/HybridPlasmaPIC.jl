# PUSH-001 extras: oblique initial velocity (v∥ preserved, |v⊥| conserved) and
# a long-time (1000-gyroperiod) speed-stability test. q = m = B0 = 1, so Ωc = 1.

using HybridPlasmaPIC, Test

# Push one particle with velocity (vperp, 0, vpar) in B = ẑ for nsteps; return
# the particle and the min/max of |v⊥| over the run.
function pushlong_gyrate(vperp, vpar, dt, nsteps)
    ps = ParticleSet{2,Float64}(1)
    ps.x[1][1] = ps.x[2][1] = 0
    ps.v[1][1], ps.v[2][1], ps.v[3][1] = vperp, 0, vpar
    smin, smax = Inf, 0.0
    for _ = 1:nsteps
        push_uniform!(ps, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), dt)
        s = sqrt(ps.v[1][1]^2 + ps.v[2][1]^2)
        smin, smax = min(smin, s), max(smax, s)
    end
    return ps, smin, smax
end

@testset "Boris: oblique initial velocity" begin
    ps, _, _ = pushlong_gyrate(1.3, 0.7, 0.05, 5000)
    @test isapprox(ps.v[3][1], 0.7; atol = 1e-12)  # v∥ unchanged
    @test isapprox(sqrt(ps.v[1][1]^2 + ps.v[2][1]^2), 1.3; atol = 1e-10)  # |v⊥| conserved
end

@testset "Boris: 1000-gyroperiod stability" begin
    dt = 0.02
    ps, smin, smax = pushlong_gyrate(1.0, 0.0, dt, round(Int, 1000 * 2π / dt))
    @test smax - smin < 1e-10                           # speed conserved to roundoff
    @test isfinite(ps.x[1][1]) && isfinite(ps.x[2][1])  # bounded, no blow-up
end
