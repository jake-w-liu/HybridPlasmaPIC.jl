using HybridPlasmaPIC: TPSOpenModes as M
using LinearAlgebra
using Random
using Test

@testset "tps_return_only_joint_ports" begin
    rng = MersenneTwister(87491)
    u = Matrix(qr(randn(rng, ComplexF64, 2, 2)).Q)
    physical = randn(rng, ComplexF64, 7, 7)
    physical ./= 2opnorm(physical)
    state = randn(rng, ComplexF64, 7)
    direct = M.XReturn(u, -0.9, 0)
    delayed = M.XReturn(u, -0.9, 1.78)
    ucopy = copy(u)
    u[:, :] .= 0 # the experiment must not alias its basis input
    for λ in (0.87im, 0.024 + 0.89im)
        bare = M.reflection(M.XReturn(ucopy, 0, 0), physical, λ)
        @test bare ≈ physical
        r0 = M.reflection(direct, physical, λ)
        r1 = M.reflection(delayed, physical, λ)
        @test r1[3:end, :] ≈ r0[3:end, :]
        @test ucopy[:, 1]' * r1[1:2, :] ≈ ucopy[:, 1]' * r0[1:2, :]
        @test ucopy[:, 2]' * r1[1:2, :] ≈ exp(-1.78λ) * ucopy[:, 2]' * r0[1:2, :]
        if iszero(real(λ))
            @test r0' * r0 ≈ r1' * r1
            @test norm(r0 - r1) > 0.5 # same loss, not the same boundary condition
        end
        budget = M.network_power(delayed, physical, λ, state)
        @test budget.source_in ≈ r1 * state
        @test budget.medium_out[3:end] ≈ state[3:end]
        @test budget.medium_in[3:end] ≈ budget.source_in[3:end]
        @test budget.stored > 0
        @test abs(budget.defect) < 1e-13 * norm(state)^2
    end
    @test_throws ArgumentError M.XReturn(u, 0, 0)
    @test_throws ArgumentError M.XReturn(ucopy, NaN, 1)
    @test_throws ArgumentError M.XReturn(ucopy, 0, -1)
    @test_throws ArgumentError M.reflection(direct, physical, NaN)
    @test_throws DimensionMismatch M.network_power(direct, physical, 0.02im, [1, 2])
end

@testset "tps_current_parity" begin
    p, q = (M.current_projection(4, 2, parity) for parity in (-1, 1))
    @test p' * p ≈ I
    @test q' * q ≈ I
    @test norm(p' * q) < 1e-15
    @test p * p' + q * q' ≈ I
    @test M.current_projection(3, 2, 0) == I
    current = reshape(p * collect(1:18), 3, 4, 3)
    for c in 1:3, k in 1:2, ell in 0:2
        @test current[ell+1, 5-k, c] == (c == 1 ? 1 : -1) * (-1)^ell * current[ell+1, k, c]
    end
    @test_throws ArgumentError M.current_projection(3, 2, -1)
end
